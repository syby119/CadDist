#pragma once

// Candidate generation for Mix. These scores drive pruning and initial guesses.
#include "LocalDistanceQuery.cuh"
#include "ModelBvh.cuh"
#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>
#include <cuda/atomic>
#include <GGM/Algorithm/Distance/AlignedBoxAlignedBoxDistance.h>
#include <GGM/Algorithm/Distance/OrientedBoxOrientedBoxDistance.h>
#include <cmath>
#include <limits>

static constexpr int localDistanceBlockSize = 128;
static constexpr int localFwIterationLimit = 100;

static __device__ Scalar
evaluateLocalDistanceSquared(NurbsSurface const* srfa, Scalar2 a, NurbsSurface const* srfb, Scalar2 b) {
    Scalar3 pa = srfa->getPoint(a.x, a.y);
    Scalar3 pb = srfb->getPoint(b.x, b.y);
    return ggm::norm2(ggm::minus(pa, pb));
}

static __device__ Scalar4 evaluateLocalDistanceGradient(
    NurbsSurface const* srfa,
    Scalar2 a,
    NurbsSurface const* srfb,
    Scalar2 b,
    Scalar* distance2 = nullptr) {
    Scalar3 dersA[3];
    Scalar3 dersB[3];
    srfa->getDerivativesLessEqualOne(a.x, a.y, dersA);
    srfb->getDerivativesLessEqualOne(b.x, b.y, dersB);
    Scalar3 diff = ggm::minus(dersA[0], dersB[0]);
    if (distance2) {
        *distance2 = ggm::norm2(diff);
    }

    return {
        2 * ggm::dot(diff, dersA[1]),
        2 * ggm::dot(diff, dersA[2]),
        -2 * ggm::dot(diff, dersB[1]),
        -2 * ggm::dot(diff, dersB[2])
    };
}

// Local FW preserves feasibility in the two convex UV triangles. Its stopping
// test produces a useful candidate; only Global can certify the distance error.
static __device__ Scalar4 refineLocalPatchPair(
    NurbsSurface const* srfa,
    Scalar2 const& a0,
    Scalar2 const& a1,
    Scalar2 const& a2,
    NurbsSurface const* srfb,
    Scalar2 const& b0,
    Scalar2 const& b1,
    Scalar2 const& b2,
    Scalar eps = Scalar(1e-6),
    int maxIters = localFwIterationLimit) {
    Scalar2 ca = {(a0.x + a1.x + a2.x) / 3, (a0.y + a1.y + a2.y) / 3};
    Scalar2 cb = {(b0.x + b1.x + b2.x) / 3, (b0.y + b1.y + b2.y) / 3};

    Scalar2 vas[4] = {a0, a1, a2, ca};
    Scalar2 vbs[4] = {b0, b1, b2, cb};

    Scalar minDist2 = Scalar(1e20);
    Scalar2 xa = a0;
    Scalar2 xb = b0;

    for (int ia = 0; ia < 4; ++ia) {
        for (int ib = 0; ib < 4; ++ib) {
            Scalar3 pa = srfa->getPoint(vas[ia].x, vas[ia].y);
            Scalar3 pb = srfb->getPoint(vbs[ib].x, vbs[ib].y);
            Scalar d2 = ggm::norm2(ggm::minus(pa, pb));
            if (d2 < minDist2) {
                minDist2 = d2;
                xa = vas[ia];
                xb = vbs[ib];
            }
        }
    }

    Scalar2 bestA = xa;
    Scalar2 bestB = xb;
    for (int iter = 0; iter < maxIters; ++iter) {
        Scalar value;
        Scalar4 grad = evaluateLocalDistanceGradient(srfa, xa, srfb, xb, &value);
        // Diminishing FW steps need not decrease the objective every iteration.
        // Reuse the gradient's point evaluations to retain the best feasible pair.
        if (value < minDist2) {
            minDist2 = value;
            bestA = xa;
            bestB = xb;
        }
        Scalar2 ga = {grad.x, grad.y};
        Scalar2 gb = {grad.z, grad.w};

        Scalar dotA0 = ga.x * a0.x + ga.y * a0.y;
        Scalar dotA1 = ga.x * a1.x + ga.y * a1.y;
        Scalar dotA2 = ga.x * a2.x + ga.y * a2.y;
        Scalar2 ya = a0;
        if (dotA1 < dotA0) {
            ya = a1;
            dotA0 = dotA1;
        }
        if (dotA2 < dotA0) {
            ya = a2;
        }

        Scalar dotB0 = gb.x * b0.x + gb.y * b0.y;
        Scalar dotB1 = gb.x * b1.x + gb.y * b1.y;
        Scalar dotB2 = gb.x * b2.x + gb.y * b2.y;
        Scalar2 yb = b0;
        if (dotB1 < dotB0) {
            yb = b1;
            dotB0 = dotB1;
        }
        if (dotB2 < dotB0) {
            yb = b2;
        }

        Scalar ea = ga.x * (xa.x - ya.x) + ga.y * (xa.y - ya.y);
        Scalar eb = gb.x * (xb.x - yb.x) + gb.y * (xb.y - yb.y);
        if (ea + eb <= eps) {
            break;
        }

        Scalar gamma = Scalar(2.0) / (Scalar(iter) + Scalar(2.0));

        xa.x = (Scalar(1.0) - gamma) * xa.x + gamma * ya.x;
        xa.y = (Scalar(1.0) - gamma) * xa.y + gamma * ya.y;
        xb.x = (Scalar(1.0) - gamma) * xb.x + gamma * yb.x;
        xb.y = (Scalar(1.0) - gamma) * xb.y + gamma * yb.y;
    }

    // The last update has no following gradient evaluation when the budget ends.
    if (evaluateLocalDistanceSquared(srfa, xa, srfb, xb) < minDist2) {
        return {xa.x, xa.y, xb.x, xb.y};
    }
    return {bestA.x, bestA.y, bestB.x, bestB.y};
}

struct MinimumLocalWitness {
    __device__ LocalDistanceWitness operator()(LocalDistanceWitness a, LocalDistanceWitness b) const {
        return a.distance2 <= b.distance2 ? a : b;
    }
};

static __device__ void reduceLocalWitness(LocalDistanceWitness candidate, LocalDistanceWitnessState* state) {
    using Reduce = cub::BlockReduce<LocalDistanceWitness, localDistanceBlockSize>;
    __shared__ typename Reduce::TempStorage storage;
    auto best = Reduce(storage).Reduce(candidate, MinimumLocalWitness{});
    if (threadIdx.x != 0 || !isfinite(best.distance2) || best.triangleA < 0) {
        return;
    }
    // The same block minimum tightens the pruning threshold and proposes
    // coordinates. Only the coordinate update needs a lock.
    cuda::atomic_ref<Scalar, cuda::thread_scope_device> upper(state->upper2);
    Scalar previous = upper.load(cuda::memory_order_relaxed);
    while (best.distance2 < previous &&
           !upper.compare_exchange_weak(previous, best.distance2, cuda::memory_order_relaxed)) {
    }

    cuda::atomic_ref<Scalar, cuda::thread_scope_device> distance(state->best.distance2);
    if (best.distance2 >= distance.load(cuda::memory_order_relaxed)) {
        return;
    }
    cuda::atomic_ref<int, cuda::thread_scope_device> lock(state->lock);
    int expected = 0;
    while (!lock.compare_exchange_weak(expected, 1, cuda::memory_order_acquire)) {
        expected = 0;
    }
    if (best.distance2 < distance.load(cuda::memory_order_relaxed)) {
        state->best.triangleA = best.triangleA;
        state->best.triangleB = best.triangleB;
        state->best.baryA = best.baryA;
        state->best.baryB = best.baryB;
        distance.store(best.distance2, cuda::memory_order_relaxed);
    }
    lock.store(0, cuda::memory_order_release);
}

static __device__ void
considerLocalVertices(float distance2, int a, int b, int va, int vb, LocalDistanceWitness& best) {
    if (Scalar(distance2) < best.distance2) {
        best = {
            Scalar(distance2),
            a,
            b,
            {va == 1 ? Scalar(1) : Scalar(0), va == 2 ? Scalar(1) : Scalar(0)},
            {vb == 1 ? Scalar(1) : Scalar(0), vb == 2 ? Scalar(1) : Scalar(0)}
        };
    }
}

static __device__ Scalar2 localWitnessBary(Scalar2 p, Scalar2 a, Scalar2 b, Scalar2 c) {
    double x = double(b.x) - a.x, y = double(b.y) - a.y;
    double u = double(c.x) - a.x, v = double(c.y) - a.y;
    double px = double(p.x) - a.x, py = double(p.y) - a.y;
    double det = x * v - y * u;
    double r = (px * v - py * u) / det;
    double s = (x * py - y * px) / det;
    if (!isfinite(r) || !isfinite(s)) {
        return {0, 0};
    }
    r = fmax(0.0, r);
    s = fmax(0.0, s);
    if (r + s > 1) {
        r /= r + s;
        s = 1 - r;
    }
    Scalar first = Scalar(r);
    return {first, fmin(Scalar(s), Scalar(1) - first)};
}

static __device__ bool validLocalUv(NurbsSurface const* surface, Scalar2 uv) {
    return isfinite(uv.x) && isfinite(uv.y) && uv.x >= surface->uKnots[surface->getUDegree()] &&
           uv.x <= surface->uKnots[surface->uCtrlptCnt] && uv.y >= surface->vKnots[surface->getVDegree()] &&
           uv.y <= surface->vKnots[surface->vCtrlptCnt];
}

static __global__ void
initializeBvttRootKernel(ModelData modelA, ModelData modelB, Bvtt root, LocalDistanceWitnessState* state) {
    root.nodeIndicesA[0] = 1;
    root.nodeIndicesB[0] = 1;
    root.lowerDistanceSquared[0] = ggm::getAlignedBoxAlignedBoxDistance2(modelA.bvh[1], modelB.bvh[1]);

    *state = LocalDistanceWitnessState{};
    state->upper2 = ggm::norm2(ggm::minus(modelA.vertices[0], modelB.vertices[0]));
    auto const* a = modelA.surfaces[modelA.triangleToSurface[0]];
    auto const* b = modelB.surfaces[modelB.triangleToSurface[0]];
    if (validLocalUv(a, modelA.uvs[0]) && validLocalUv(b, modelB.uvs[0])) {
        Scalar value = evaluateLocalDistanceSquared(a, modelA.uvs[0], b, modelB.uvs[0]);
        if (isfinite(value) && value >= 0) {
            state->best = {value, 0, 0};
        }
    }
}

static __global__ void traverseBvttKernel(
    ModelData modelA,
    ModelData modelB,
    int depth,
    int levelsA,
    int levelsB,
    Bvtt input,
    int inputCount,
    Bvtt output,
    int* outputCount,
    LocalDistanceWitnessState* state) {
    // Each parent owns a consecutive range of lanes. Low bits enumerate B
    // descendants, then A descendants. Zero levels keep a leaf unchanged.
    int tid = threadIdx.x + blockDim.x * blockIdx.x;
    int group = tid >> (levelsA + levelsB);
    int rankA = (tid >> levelsB) & ((1 << levelsA) - 1);
    int rankB = tid & ((1 << levelsB) - 1);
    cuda::atomic_ref<Scalar, cuda::thread_scope_device> upper(state->upper2);
    Scalar upper2 = upper.load(cuda::memory_order_relaxed);
    LocalDistanceWitness candidate;
    int nodeA = 0, nodeB = 0;
    float lower2 = 0;
    int keep = 0;
    if (group < inputCount && input.lowerDistanceSquared[group] <= upper2) {
        nodeA = (input.nodeIndicesA[group] << levelsA) + rankA;
        nodeB = (input.nodeIndicesB[group] << levelsB) + rankB;
        lower2 = ggm::getAlignedBoxAlignedBoxDistance2(modelA.bvh[nodeA], modelB.bvh[nodeB]);
        keep = lower2 <= upper2;

        // Sample the first triangle of each subtree for a cheaper incumbent.
        int depthA = min(depth, modelA.bvhDepth);
        int startA, endA, startB, endB;
        getBvhLeafTriangleRange(nodeA - (1 << (depthA - 1)), depthA, modelA.triangleCount, startA, endA);
        getBvhLeafTriangleRange(nodeB - (1 << (depth - 1)), depth, modelB.triangleCount, startB, endB);
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                float value = ggm::norm2(ggm::minus(modelA.vertices[startA * 3 + i], modelB.vertices[startB * 3 + j]));
                considerLocalVertices(value, startA, startB, i, j, candidate);
            }
        }
    }

    // All lanes participate, including the inactive tail of the last block.
    reduceLocalWitness(candidate, state);
    using Scan = cub::BlockScan<int, localDistanceBlockSize>;
    __shared__ Scan::TempStorage storage;
    __shared__ int start;
    int offset;
    Scan(storage).InclusiveSum(keep, offset);
    if (threadIdx.x == localDistanceBlockSize - 1) {
        start = atomicAdd(outputCount, offset);
    }
    __syncthreads();
    if (keep) {
        int index = start + offset - 1;
        output.nodeIndicesA[index] = nodeA;
        output.nodeIndicesB[index] = nodeB;
        output.lowerDistanceSquared[index] = lower2;
    }
}

static __device__ LocalDistanceWitness solveLocalCandidate(
    int slot,
    Bvtt leaves,
    ModelData const& modelA,
    ModelData const& modelB,
    Scalar upper2,
    float* bounds) {
    int pair = slot / 4;
    int2 ar, br;
    getBvhLeafTriangleRange(
        leaves.nodeIndicesA[pair] - (1 << (modelA.bvhDepth - 1)), modelA.bvhDepth, modelA.triangleCount, ar.x, ar.y);
    getBvhLeafTriangleRange(
        leaves.nodeIndicesB[pair] - (1 << (modelB.bvhDepth - 1)), modelB.bvhDepth, modelB.triangleCount, br.x, br.y);
    int a = ar.x + (slot & 1);
    int b = br.x + ((slot >> 1) & 1);
    if (a >= ar.y || b >= br.y) {
        bounds[slot] = -1;
        return {};
    }

    // Cache the full OBB bound before any early return. A skipped local
    // solve still belongs to the domain examined by refinement.
    float lower2 = fmaxf(0, ggm::getOrientedBoxOrientedBoxDistance2(modelA.bvs[a], modelB.bvs[b]));
    bounds[slot] = lower2;
    if (Scalar(lower2) > upper2) {
        return {};
    }

    auto const* srfa = modelA.surfaces[modelA.triangleToSurface[a]];
    auto const* srfb = modelB.surfaces[modelB.triangleToSurface[b]];
    Scalar2 const a0 = modelA.uvs[a * 3];
    Scalar2 const a1 = modelA.uvs[a * 3 + 1];
    Scalar2 const a2 = modelA.uvs[a * 3 + 2];
    Scalar2 const b0 = modelB.uvs[b * 3];
    Scalar2 const b1 = modelB.uvs[b * 3 + 1];
    Scalar2 const b2 = modelB.uvs[b * 3 + 2];

    // Model validation runs later. Keep invalid UVs out of the surface evaluator.
    if (!validLocalUv(srfa, a0) || !validLocalUv(srfa, a1) || !validLocalUv(srfa, a2) || !validLocalUv(srfb, b0) ||
        !validLocalUv(srfb, b1) || !validLocalUv(srfb, b2)) {
        return {};
    }

    if (((a1.x - a0.x) * (a2.y - a0.y) - (a1.y - a0.y) * (a2.x - a0.x)) <= Scalar(1e-10) ||
        ((b1.x - b0.x) * (b2.y - b0.y) - (b1.y - b0.y) * (b2.x - b0.x)) <= Scalar(1e-10)) {
        return {};
    }

    Scalar4 const x = refineLocalPatchPair(srfa, a0, a1, a2, srfb, b0, b1, b2);

    Scalar distance2 = evaluateLocalDistanceSquared(srfa, {x.x, x.y}, srfb, {x.z, x.w});
    if (!isfinite(distance2) || distance2 < 0) {
        return {};
    }
    return {distance2, a, b, localWitnessBary({x.x, x.y}, a0, a1, a2), localWitnessBary({x.z, x.w}, b0, b1, b2)};
}

static __global__ void refineLocalCandidatesKernel(
    ModelData modelA,
    ModelData modelB,
    Bvtt leaves,
    int slots,
    float* lower2,
    LocalDistanceWitnessState* state) {
    __shared__ Scalar upper2;
    if (threadIdx.x == 0) {
        cuda::atomic_ref<Scalar, cuda::thread_scope_device> upper(state->upper2);
        upper2 = upper.load(cuda::memory_order_relaxed);
    }
    __syncthreads();

    int slot = threadIdx.x + blockDim.x * blockIdx.x;
    LocalDistanceWitness candidate;
    if (slot < slots) {
        candidate = solveLocalCandidate(slot, leaves, modelA, modelB, upper2, lower2);
    }
    reduceLocalWitness(candidate, state);
}
