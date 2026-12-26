#pragma once

// Private device implementation for Local: feasible witnesses, BVH traversal,
// per-patch rejection and FW refinement. Kernels retain file-local linkage.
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

// cub::Min was removed in CCCL 3; keep the broad-phase reduction compatible
// with both bundled CUDA CUB and the newer queue API's CUB headers.
struct MinimumFloat {
    __device__ float operator()(float a, float b) const {
        return a < b ? a : b;
    }
};

static __device__ float atomicMinDistanceSquared(float* address, float val) {
    int* address_as_i = (int*)address;
    int old = *address_as_i, assumed;
    do {
        assumed = old;
        old = ::atomicCAS(address_as_i, assumed, __float_as_int(::fminf(val, __int_as_float(assumed))));
    } while (assumed != old);
    return __int_as_float(old);
}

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
    if (!state) {
        return; // Uniform for the whole block.
    }
    using Reduce = cub::BlockReduce<LocalDistanceWitness, localDistanceBlockSize>;
    __shared__ typename Reduce::TempStorage storage;
    auto best = Reduce(storage).Reduce(candidate, MinimumLocalWitness{});
    if (threadIdx.x != 0 || !isfinite(best.distance2) || best.triangleA < 0) {
        return;
    }
    cuda::atomic_ref<Scalar, cuda::thread_scope_device> distance(state->best.distance2);
    if (best.distance2 >= distance.load(cuda::memory_order_relaxed)) {
        return;
    }
    // Only one thread per block enters; the associated coordinates are updated
    // under the same lock, independently of Local's optimistic pruning threshold.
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

static __global__ void initLocalWitness(
    int a,
    int b,
    Scalar2 const* uvsA,
    Scalar2 const* uvsB,
    int const* surfacesA,
    int const* surfacesB,
    NurbsSurface* const* nurbsA,
    NurbsSurface* const* nurbsB,
    LocalDistanceWitnessState* state) {
    *state = LocalDistanceWitnessState{};
    state->best.triangleA = a;
    state->best.triangleB = b;
    if (!validLocalUv(nurbsA[surfacesA[a]], uvsA[3 * a]) || !validLocalUv(nurbsB[surfacesB[b]], uvsB[3 * b])) {
        return;
    }
    Scalar value = evaluateLocalDistanceSquared(nurbsA[surfacesA[a]], uvsA[3 * a], nurbsB[surfacesB[b]], uvsB[3 * b]);
    if (isfinite(value) && value >= 0) {
        state->best.distance2 = value;
    }
}

static __global__ void initializeBvttRootKernel(
    AlignedBox const* bvhA,
    AlignedBox const* bvhB,
    float3 const* vtxsA,
    float3 const* vtxsB,
    Bvtt buffer,
    int id1,
    int id2,
    float* minDist2) {
    float newMin = ggm::getAlignedBoxAlignedBoxDistance2(bvhA[1], bvhB[1]);
    minDist2[0] = ggm::norm2(ggm::minus(vtxsA[id1 * 3], vtxsB[id2 * 3]));
    buffer.nodeIndicesA[0] = 1;
    buffer.nodeIndicesB[0] = 1;
    buffer.lowerDistanceSquared[0] = newMin;
}

static __global__ void traverseBvttTwoTreesKernel(
    AlignedBox const* bvhA,
    AlignedBox const* bvhB,
    float3 const* vtxsA,
    float3 const* vtxsB,
    int numTriA,
    int numTriB,
    int deepNow,
    int deep,
    Bvtt inputFrontier,
    int inputCount,
    Bvtt outputFrontier,
    int* outputCount,
    float* minDist2,
    LocalDistanceWitnessState* witnessState) {
    using BlockReduce = cub::BlockReduce<float, localDistanceBlockSize>;
    using BlockScan = cub::BlockScan<int, localDistanceBlockSize>;

    __shared__ int start;
    __shared__ BlockReduce::TempStorage reduce_temp_storage;
    __shared__ BlockScan::TempStorage scan_temp_storage;

    int const groupLen = (1 << (deep << 1));
    int const tid = threadIdx.x + blockDim.x * blockIdx.x;
    int const gid = tid / groupLen;
    int const grank = tid % groupLen;

    int a, b;
    float min;
    int cnt = 0;

    int newA, newB;
    float myMinDist2 = *minDist2;
    float newMin, newMax = myMinDist2;
    LocalDistanceWitness witnessCandidate;
    if (tid < groupLen * inputCount) {
        a = inputFrontier.nodeIndicesA[gid];
        b = inputFrontier.nodeIndicesB[gid];
        min = inputFrontier.lowerDistanceSquared[gid];
    }

    if (tid >= groupLen * inputCount || min > myMinDist2) {
        // do nothing
    }
    else {
        int sonsA = (a << deep);
        int sonsB = (b << deep);
        newA = (grank >> deep) + sonsA;
        newB = (grank % (1 << deep)) + sonsB;
        newMin = ggm::getAlignedBoxAlignedBoxDistance2(bvhA[newA], bvhB[newB]);

        int startA, endA, startB, endB;
        getBvhLeafTriangleRange(newA - (1 << (deepNow + deep - 1)), deepNow + deep, numTriA, startA, endA);
        getBvhLeafTriangleRange(newB - (1 << (deepNow + deep - 1)), deepNow + deep, numTriB, startB, endB);
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                float value = ggm::norm2(ggm::minus(vtxsA[startA * 3 + i], vtxsB[startB * 3 + j]));
                newMax = fmin(newMax, value);
                if (witnessState) {
                    considerLocalVertices(value, startA, startB, i, j, witnessCandidate);
                }
            }
        }

        if (newMin <= myMinDist2) {
            cnt = 1;
        }
    }

    float aggregate = BlockReduce(reduce_temp_storage).Reduce(newMax, MinimumFloat{});
    reduceLocalWitness(witnessCandidate, witnessState);

    int offset;
    BlockScan(scan_temp_storage).InclusiveSum(cnt, offset);

    if (threadIdx.x == (localDistanceBlockSize - 1)) {
        start = atomicAdd(outputCount, offset);
    }
    __syncthreads();

    if (cnt != 0) {
        int bias = start + offset - 1;
        outputFrontier.nodeIndicesA[bias] = newA;
        outputFrontier.nodeIndicesB[bias] = newB;
        outputFrontier.lowerDistanceSquared[bias] = newMin;
    }

    if (threadIdx.x == 0) {
        atomicMinDistanceSquared(minDist2, aggregate);
    }
}

static __global__ void traverseBvttOneTreeKernel(
    AlignedBox const* bvhA,
    AlignedBox const* bvhB,
    float3 const* vtxsA,
    float3 const* vtxsB,
    int numTriA,
    int numTriB,
    int depthA,
    int deepNow,
    int deep,
    Bvtt inputFrontier,
    int inputCount,
    Bvtt outputFrontier,
    int* outputCount,
    float* minDist2,
    LocalDistanceWitnessState* witnessState) {
    using BlockReduce = cub::BlockReduce<float, localDistanceBlockSize>;
    using BlockScan = cub::BlockScan<int, localDistanceBlockSize>;

    __shared__ int start;
    __shared__ BlockReduce::TempStorage reduce_temp_storage;
    __shared__ BlockScan::TempStorage scan_temp_storage;

    int const groupLen = (1 << deep);
    int const tid = threadIdx.x + blockDim.x * blockIdx.x;
    int const gid = tid / groupLen;
    int const grank = tid % groupLen;

    int a, b;
    float min;
    int cnt = 0;

    int newA, newB;
    float myMinDist2 = *minDist2;
    float newMin, newMax = myMinDist2;
    LocalDistanceWitness witnessCandidate;
    if (tid < groupLen * inputCount) {
        a = inputFrontier.nodeIndicesA[gid];
        b = inputFrontier.nodeIndicesB[gid];
        min = inputFrontier.lowerDistanceSquared[gid];
    }

    if (tid >= groupLen * inputCount || min > myMinDist2) {
        // do nothing
    }
    else {
        int sonsB = (b << deep);
        newA = a;
        newB = grank + sonsB;
        newMin = ggm::getAlignedBoxAlignedBoxDistance2(bvhA[newA], bvhB[newB]);

        int startA, endA, startB, endB;
        getBvhLeafTriangleRange(newA - (1 << (depthA - 1)), depthA, numTriA, startA, endA);
        getBvhLeafTriangleRange(newB - (1 << (deepNow + deep - 1)), deepNow + deep, numTriB, startB, endB);
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                float value = ggm::norm2(ggm::minus(vtxsA[startA * 3 + i], vtxsB[startB * 3 + j]));
                newMax = fmin(newMax, value);
                if (witnessState) {
                    considerLocalVertices(value, startA, startB, i, j, witnessCandidate);
                }
            }
        }

        if (newMin <= myMinDist2) {
            cnt = 1;
        }
    }

    float aggregate = BlockReduce(reduce_temp_storage).Reduce(newMax, MinimumFloat{});
    reduceLocalWitness(witnessCandidate, witnessState);

    int offset;
    BlockScan(scan_temp_storage).InclusiveSum(cnt, offset);

    if (threadIdx.x == (localDistanceBlockSize - 1)) {
        start = atomicAdd(outputCount, offset);
    }
    __syncthreads();

    if (cnt != 0) {
        int bias = start + offset - 1;
        outputFrontier.nodeIndicesA[bias] = newA;
        outputFrontier.nodeIndicesB[bias] = newB;
        outputFrontier.lowerDistanceSquared[bias] = newMin;
    }

    if (threadIdx.x == 0) {
        atomicMinDistanceSquared(minDist2, aggregate);
    }
}

// Keep the narrow-phase incumbent in Scalar precision even though the legacy
// broad-phase boxes and threshold use float. All concurrent accesses to min2
// use device-scope atomics; the other fields are only block-aggregated counters.
static __global__ void initLocalNarrowPhase(float const* broadMin2, LocalDistanceRefinementState* state) {
    *state = {Scalar(*broadMin2), 0, 0};
}

struct LocalNarrowPhaseContribution {
    Scalar min2 = std::numeric_limits<Scalar>::infinity();
    int solvedCount = 0;
    int prunedCount = 0;
    float seedLower2 = std::numeric_limits<float>::infinity();
    int2 seedPair{-1, -1};
};

struct ReduceLocalNarrowPhase {
    __device__ LocalNarrowPhaseContribution
    operator()(LocalNarrowPhaseContribution a, LocalNarrowPhaseContribution b) const {
        auto seed = a.seedLower2 <= b.seedLower2 ? a : b;
        return {
            fmin(a.min2, b.min2),
            a.solvedCount + b.solvedCount,
            a.prunedCount + b.prunedCount,
            seed.seedLower2,
            seed.seedPair
        };
    }
};

static __device__ LocalNarrowPhaseContribution solveLocalCandidate(
    int tid,
    Bvtt leafPairs,
    int leafPairCount,
    BV const* bvsA,
    BV const* bvsB,
    AlignedBox const* bvhA,
    AlignedBox const* bvhB,
    int depthA,
    int depthB,
    int numTriA,
    int numTriB,
    int const* triangleToSurfaceA,
    int const* triangleToSurfaceB,
    NurbsSurface* const* nurbsA,
    NurbsSurface* const* nurbsB,
    Scalar2 const* uvsA,
    Scalar2 const* uvsB,
    Scalar upper2,
    LocalDistanceWitness* witness) {
    LocalNarrowPhaseContribution result;
    float lower2 = 0;
    if (tid >= leafPairCount * 4) {
        return result;
    }

    int a = leafPairs.nodeIndicesA[tid / 4];
    int b = leafPairs.nodeIndicesB[tid / 4];

    int2 aLeaf, bLeaf;
    getBvhLeafTriangleRange(a - (1 << (depthA - 1)), depthA, numTriA, aLeaf.x, aLeaf.y);
    getBvhLeafTriangleRange(b - (1 << (depthB - 1)), depthB, numTriB, bLeaf.x, bLeaf.y);

    int as = tid & 1;
    int bs = (tid & 2) >> 1;

    if (aLeaf.x + as >= aLeaf.y || bLeaf.x + bs >= bLeaf.y) {
        return result;
    }

    if (!bvsA || !bvsB) {
        lower2 = ggm::getAlignedBoxAlignedBoxDistance2(bvhA[a], bvhB[b]);
    }

    a = aLeaf.x + as;
    b = bLeaf.x + bs;

    if (bvsA && bvsB) {
        // The default GGM query computes the full squared OBB distance. Keeping
        // its default infinite threshold preserves the strict comparison below.
        lower2 = fmaxf(lower2, ggm::getOrientedBoxOrientedBoxDistance2(bvsA[a], bvsB[b]));
    }
    // The shortlist ranks all real narrow-phase input pairs, including those
    // rejected by Local's approximate bound. Global will screen the selected
    // pairs again using its own conservative geometry and verified incumbent.
    result.seedLower2 = lower2;
    result.seedPair = {a, b};
    if (Scalar(lower2) > upper2) {
        result.prunedCount = 1;
        return result;
    }

    NurbsSurface const* srfa = nurbsA[triangleToSurfaceA[a]];
    NurbsSurface const* srfb = nurbsB[triangleToSurfaceB[b]];
    Scalar2 const a0 = uvsA[a * 3];
    Scalar2 const a1 = uvsA[a * 3 + 1];
    Scalar2 const a2 = uvsA[a * 3 + 2];
    Scalar2 const b0 = uvsB[b * 3];
    Scalar2 const b1 = uvsB[b * 3 + 1];
    Scalar2 const b2 = uvsB[b * 3 + 2];

    // Mixed initialization precedes Global's model validation. Do not let an
    // invalid input UV reach the cache evaluator before Global can reject it.
    if (!validLocalUv(srfa, a0) || !validLocalUv(srfa, a1) || !validLocalUv(srfa, a2) || !validLocalUv(srfb, b0) ||
        !validLocalUv(srfb, b1) || !validLocalUv(srfb, b2)) {
        return result;
    }

    if (((a1.x - a0.x) * (a2.y - a0.y) - (a1.y - a0.y) * (a2.x - a0.x)) <= Scalar(1e-10) ||
        ((b1.x - b0.x) * (b2.y - b0.y) - (b1.y - b0.y) * (b2.x - b0.x)) <= Scalar(1e-10)) {
        return result;
    }

    Scalar4 const x = refineLocalPatchPair(srfa, a0, a1, a2, srfb, b0, b1, b2);

    Scalar3 const pa = srfa->getPoint(x.x, x.y);
    Scalar3 const pb = srfb->getPoint(x.z, x.w);
    Scalar3 const diff = ggm::minus(pa, pb);
    Scalar distance2 = ggm::norm2(diff);
    result.solvedCount = 1;
    // Failed evaluations cannot shrink the incumbent or poison its reduction.
    if (isfinite(distance2) && distance2 >= 0) {
        result.min2 = distance2;
        if (witness) {
            *witness = {
                distance2, a, b, localWitnessBary({x.x, x.y}, a0, a1, a2), localWitnessBary({x.z, x.w}, b0, b1, b2)
            };
        }
    }
    return result;
}

static __global__ void refineLocalCandidatesKernel(
    Bvtt leafPairs,
    int leafPairCount,
    AlignedBox const* bvhA,
    AlignedBox const* bvhB,
    BV const* bvsA,
    BV const* bvsB,
    int depthA,
    int depthB,
    int numTriA,
    int numTriB,
    int const* triangleToSurfaceA,
    int const* triangleToSurfaceB,
    NurbsSurface* const* nurbsA,
    NurbsSurface* const* nurbsB,
    Scalar2 const* uvsA,
    Scalar2 const* uvsB,
    LocalDistanceRefinementState* state,
    LocalDistanceWitnessState* witnessState,
    int2* seedPairs,
    float* candidateLower2) {
    using BlockReduce = cub::BlockReduce<LocalNarrowPhaseContribution, localDistanceBlockSize>;
    __shared__ typename BlockReduce::TempStorage storage;
    __shared__ Scalar upper2;
    cuda::atomic_ref<Scalar, cuda::thread_scope_device> incumbent(state->min2);
    if (threadIdx.x == 0) {
        upper2 = incumbent.load(cuda::memory_order_relaxed);
    }
    __syncthreads();

    int tid = threadIdx.x + blockDim.x * blockIdx.x;
    LocalDistanceWitness proposal;
    auto contribution = solveLocalCandidate(
        tid,
        leafPairs,
        leafPairCount,
        bvsA,
        bvsB,
        bvhA,
        bvhB,
        depthA,
        depthB,
        numTriA,
        numTriB,
        triangleToSurfaceA,
        triangleToSurfaceB,
        nurbsA,
        nurbsB,
        uvsA,
        uvsB,
        upper2,
        witnessState ? &proposal : nullptr);
    if (candidateLower2 && tid < leafPairCount * 4) {
        candidateLower2[tid] = contribution.seedPair.x >= 0 ? contribution.seedLower2 : -1;
    }
    // Returns inside the per-candidate helper only skip that candidate. Every
    // lane, including tail padding, still participates in this block reduction.
    auto best = BlockReduce(storage).Reduce(contribution, ReduceLocalNarrowPhase{});
    if (threadIdx.x == 0) {
        if (seedPairs) {
            seedPairs[blockIdx.x] = best.seedPair;
        }
        Scalar previous = incumbent.load(cuda::memory_order_relaxed);
        while (best.min2 < previous &&
               !incumbent.compare_exchange_weak(previous, best.min2, cuda::memory_order_relaxed)) {
        }
        if (best.solvedCount) {
            atomicAdd(&state->solvedCount, best.solvedCount);
        }
        if (best.prunedCount) {
            atomicAdd(&state->prunedCount, best.prunedCount);
        }
    }
    reduceLocalWitness(proposal, witnessState);
}

static __global__ void packLocalCandidateKeys(int count, Bvtt candidates, uint64_t* keys) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < size_t(count)) {
        keys[i] = (uint64_t(uint32_t(candidates.nodeIndicesA[i])) << 32) | uint32_t(candidates.nodeIndicesB[i]);
    }
}
