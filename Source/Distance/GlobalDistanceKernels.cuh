#pragma once

// Private kernels for model validation, hierarchy construction, candidate
// enumeration and queue transfers. Included by the host query implementation.
#include "GlobalDistanceSearch.cuh"
#include "DirectedRounding.cuh"
#include <cub/device/device_reduce.cuh>
#include <cub/device/device_scan.cuh>
#include <algorithm>
#include <cmath>

static __global__ void packQueueKernel(
    int count,
    SurfacePatchPair const* pairs,
    PatchPairDistanceBounds const* bounds,
    GlobalDistanceTask* records) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        records[i] = {pairs[i], bounds[i]};
    }
}

static __global__ void unpackQueueKernel(
    int count,
    GlobalDistanceTask const* records,
    SurfacePatchPair* pairs,
    PatchPairDistanceBounds* bounds) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        pairs[i] = records[i].pair;
        bounds[i] = records[i].bounds;
    }
}

static __global__ void
splitMetricsKernel(PatchPairDistanceBounds const* bounds, Scalar upper, PatchPairRefinementMetrics* metrics) {
    auto b = bounds[0];
    *metrics = {b.lowerBound, upper, b.deviationA, b.deviationB, b.chordDiameterA, b.chordDiameterB};
}

static __device__ SurfacePatchBox unite(SurfacePatchBox a, SurfacePatchBox b) {
    return {
        {::fmin(a.min.x, b.min.x), ::fmin(a.min.y, b.min.y), ::fmin(a.min.z, b.min.z)},
        {::fmax(a.max.x, b.max.x), ::fmax(a.max.y, b.max.y), ::fmax(a.max.z, b.max.z)},
        PatchPairBoundsStatus::Valid
    };
}

struct MergeSurfacePatchBoxes {
    __device__ SurfacePatchBox operator()(SurfacePatchBox a, SurfacePatchBox b) const {
        return unite(a, b);
    }
};

static SurfacePatchBox emptyBox() {
    Scalar infinity = std::numeric_limits<Scalar>::infinity();
    return {{infinity, infinity, infinity}, {-infinity, -infinity, -infinity}, PatchPairBoundsStatus::Valid};
}

static __device__ Scalar diagonalUp(SurfacePatchBox const& box) {
    Scalar x = subtractRoundedUp(box.max.x, box.min.x);
    Scalar y = subtractRoundedUp(box.max.y, box.min.y);
    Scalar z = subtractRoundedUp(box.max.z, box.min.z);
    Scalar size = ::fmax(x, ::fmax(y, z));
    if (size == 0 || !::isfinite(size)) {
        return size;
    }
    // Scaling avoids overflow/underflow when squaring very large/small extents.
    x = divideRoundedUp(x, size);
    y = divideRoundedUp(y, size);
    z = divideRoundedUp(z, size);
    Scalar unitLength = sqrtRoundedUp(
        addRoundedUp(addRoundedUp(multiplyRoundedUp(x, x), multiplyRoundedUp(y, y)), multiplyRoundedUp(z, z)));
    return multiplyRoundedUp(size, unitLength);
}

template <typename Box>
static __global__ void modelScaleKernel(Box const* rootA, Box const* rootB, Scalar relativeTolerance, Scalar* output) {
    SurfacePatchBox a{
        {Scalar(rootA->min.x), Scalar(rootA->min.y), Scalar(rootA->min.z)},
        {Scalar(rootA->max.x), Scalar(rootA->max.y), Scalar(rootA->max.z)},
        PatchPairBoundsStatus::Valid
    };
    SurfacePatchBox b{
        {Scalar(rootB->min.x), Scalar(rootB->min.y), Scalar(rootB->min.z)},
        {Scalar(rootB->max.x), Scalar(rootB->max.y), Scalar(rootB->max.z)},
        PatchPairBoundsStatus::Valid
    };
    SurfacePatchBox roots[]{a, b};
    for (auto const& box : roots) {
        if (!::isfinite(box.min.x) || !::isfinite(box.min.y) || !::isfinite(box.min.z) || !::isfinite(box.max.x) ||
            !::isfinite(box.max.y) || !::isfinite(box.max.z) || box.min.x > box.max.x || box.min.y > box.max.y ||
            box.min.z > box.max.z) {
            output[0] = output[1] = std::numeric_limits<Scalar>::quiet_NaN();
            return;
        }
    }
    Scalar size = ::fmax(diagonalUp(a), diagonalUp(b));
    // Two point-sized models have no intrinsic size. Their joint box supplies
    // a translation-invariant fallback; coincident points keep scale zero.
    if (size == 0) {
        size = diagonalUp(unite(a, b));
    }
    output[0] = size;
    output[1] = multiplyRoundedDown(relativeTolerance, size);
}

static __device__ Scalar boxDistanceLower(SurfacePatchBox const& a, SurfacePatchBox const& b) {
    Scalar x =
        ::fmax(Scalar(0.0), ::fmax(subtractRoundedDown(a.min.x, b.max.x), subtractRoundedDown(b.min.x, a.max.x)));
    Scalar y =
        ::fmax(Scalar(0.0), ::fmax(subtractRoundedDown(a.min.y, b.max.y), subtractRoundedDown(b.min.y, a.max.y)));
    Scalar z =
        ::fmax(Scalar(0.0), ::fmax(subtractRoundedDown(a.min.z, b.max.z), subtractRoundedDown(b.min.z, a.max.z)));
    return sqrtRoundedDown(addRoundedDown(
        addRoundedDown(multiplyRoundedDown(x, x), multiplyRoundedDown(y, y)), multiplyRoundedDown(z, z)));
}

static __device__ int2 leafRange(int leaf, int firstLeaf, int count) {
    int start = 0;
    for (int bit = firstLeaf >> 1; bit; bit >>= 1) {
        int leftCount = count - count / 2;
        if (leaf & bit) {
            start += leftCount;
            count /= 2;
        }
        else {
            count = leftCount;
        }
    }
    return {start, start + count};
}

static __device__ SurfacePatchDomain rootDomain(int triangle) {
    return {triangle, 0, {0, 0}, {1, 0}, {0, 1}};
}

static __global__ void
boxCodesKernel(int countA, int countB, SurfacePatchBox const* a, SurfacePatchBox const* b, int* codes, int* invalid) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(countA) + countB) {
        return;
    }
    int code = static_cast<int>(i < size_t(countA) ? a[i].status : b[i - countA].status);
    codes[i] = code;
    invalid[i] = code != 0;
}

static __global__ void bvhLeavesKernel(int count, int firstLeaf, SurfacePatchBox const* boxes, SurfacePatchBox* nodes) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(firstLeaf)) {
        return;
    }
    auto range = leafRange(static_cast<int>(i), firstLeaf, count);
    auto box = boxes[range.x];
    if (range.x + 1 < range.y) {
        box = unite(box, boxes[range.x + 1]);
    }
    nodes[firstLeaf + i] = box;
}

static __global__ void bvhLevelKernel(int firstNode, SurfacePatchBox* nodes) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(firstNode)) {
        return;
    }
    size_t node = firstNode + i;
    nodes[node] = unite(nodes[2 * node], nodes[2 * node + 1]);
}

static __global__ void seedPairsKernel(
    int count,
    int countA,
    int countB,
    int firstLeaf,
    SurfacePatchBox const* a,
    SurfacePatchBox const* b,
    SurfacePatchBox const* nodes,
    SurfacePatchPair* pairs) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(count)) {
        return;
    }
    int triangleA = static_cast<int>(uint64_t(i) * countA / count);
    auto box = a[triangleA];
    int node = 1;
    while (node < firstLeaf) {
        Scalar left = boxDistanceLower(box, nodes[2 * node]);
        Scalar right = boxDistanceLower(box, nodes[2 * node + 1]);
        node = 2 * node + (right < left);
    }
    auto range = leafRange(node - firstLeaf, firstLeaf, countB);
    int triangleB = range.x;
    if (range.x + 1 < range.y && boxDistanceLower(box, b[range.x + 1]) < boxDistanceLower(box, b[range.x])) {
        triangleB = range.x + 1;
    }
    pairs[i] = {rootDomain(triangleA), rootDomain(triangleB)};
}

// Stackless DFS over the complete heap. Moving to a sibling or climbing until
// a right sibling exists visits every unpruned subtree without a fixed stack.
static __device__ int nextSubtree(int node) {
    while (node > 1 && (node & 1)) {
        node >>= 1;
    }
    return node == 1 ? 0 : node + 1;
}

// First count and bound each group, then replay only groups intersecting a
// requested page. Each group owns [offsets[i], offsets[i+1]) in both traversals.
struct InitialPairOutput {
    uint64_t* counts = nullptr;
    Scalar* lowerValues = nullptr;
    uint64_t* rawCount = nullptr;

    uint64_t const* offsets = nullptr;
    SurfacePatchPair* pairs = nullptr;
    PatchPairDistanceBounds* bounds = nullptr;
    uint64_t begin = 0;
    uint64_t end = 0;
    Scalar inheritedLower = 0;

    __device__ bool intersects(size_t i) const {
        return !offsets || (offsets[i + 1] > begin && offsets[i] < end);
    }

    __device__ void emit(size_t i, uint64_t rank, int a, int b, Scalar lower) const {
        if (!offsets) {
            return;
        }
        uint64_t index = offsets[i] + rank;
        if (index < begin || index >= end) {
            return;
        }
        size_t write = size_t(index - begin);
        pairs[write] = {rootDomain(a), rootDomain(b)};
        PatchPairDistanceBounds pending{};
        pending.lowerBound = ::fmax(lower, inheritedLower);
        pending.upperBound = std::numeric_limits<Scalar>::infinity();
        pending.status = PatchPairBoundsStatus::NeedsEvaluation;
        bounds[write] = pending;
    }

    __device__ void finish(size_t i, uint64_t count, Scalar lower) const {
        if (counts) {
            counts[i] = count;
            lowerValues[i] = lower;
        }
    }
};

static __global__ void localCandidatePairsKernel(
    int countA,
    int countB,
    int firstLeafA,
    int firstLeafB,
    SurfacePatchBox const* boxesA,
    SurfacePatchBox const* boxesB,
    LocalCandidateView local,
    Scalar upper,
    InitialPairOutput output) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(local.leafPairCount) || !output.intersects(i)) {
        return;
    }

    // BVTT visits each leaf pair once. Keep frontier order so each OBB bound
    // remains paired with its patch even when a leaf holds only one triangle.
    uint64_t key = local.leafPairKeys[i];
    int2 ar = leafRange(int(key >> 32) - firstLeafA, firstLeafA, countA);
    int2 br = leafRange(int(uint32_t(key)) - firstLeafB, firstLeafB, countB);
    if (output.rawCount) {
        atomicAdd(
            reinterpret_cast<unsigned long long*>(output.rawCount),
            static_cast<unsigned long long>((ar.y - ar.x) * (br.y - br.x)));
    }

    uint64_t count = 0;
    Scalar lower = upper;
    Scalar upper2 = multiplyRoundedUp(upper, upper);
    for (int ta = ar.x; ta < ar.y; ++ta) {
        for (int tb = br.x; tb < br.y; ++tb) {
            Scalar distance = boxDistanceLower(boxesA[ta], boxesB[tb]);
            size_t slot = 4 * i + (ta - ar.x) + 2 * (tb - br.x);
            float cached = local.patchLowerBoundsSquared[slot];
            // Compare in squared units, rounding U^2 up. For retained pairs
            // round the OBB floor down when converting back to distance.
            if (::isfinite(cached) && cached >= 0) {
                if (Scalar(cached) >= upper2) {
                    continue;
                }
                distance = ::fmax(distance, sqrtRoundedDown(Scalar(cached)));
            }
            if (distance >= upper) {
                continue;
            }
            lower = ::fmin(lower, distance);
            output.emit(i, count, ta, tb, distance);
            ++count;
        }
    }
    output.finish(i, count, lower);
}

// With no usable frontier, traverse all of B once per triangle in A.
static __global__ void initialPairsKernel(
    int countA,
    int countB,
    int firstLeaf,
    SurfacePatchBox const* a,
    SurfacePatchBox const* b,
    SurfacePatchBox const* nodes,
    Scalar upper,
    InitialPairOutput output) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(countA) || !output.intersects(i)) {
        return;
    }
    auto box = a[i];
    uint64_t count = 0;
    Scalar lower = upper;
    int node = 1;
    while (node != 0) {
        if (boxDistanceLower(box, nodes[node]) >= upper) {
            node = nextSubtree(node);
            continue;
        }
        if (node < firstLeaf) {
            node *= 2;
            continue;
        }
        auto range = leafRange(node - firstLeaf, firstLeaf, countB);
        for (int j = range.x; j < range.y; ++j) {
            Scalar distance = boxDistanceLower(box, b[j]);
            if (distance >= upper) {
                continue;
            }
            lower = ::fmin(lower, distance);
            output.emit(i, count, int(i), j, distance);
            ++count;
        }
        node = nextSubtree(node);
    }
    output.finish(i, count, lower);
}

static size_t initializationStorageBytes(int countA, int countB, int localCount = 0) {
    int* codes = nullptr;
    uint64_t* counts = nullptr;
    Scalar* lower = nullptr;
    size_t maxBytes = 0;
    size_t sumBytes = 0;
    size_t scanBytes = 0;
    size_t minBytes = 0;
    size_t boxBytes = 0;
    CHECK_CUDA(cub::DeviceReduce::Max(nullptr, maxBytes, codes, codes, countA + countB));
    CHECK_CUDA(cub::DeviceReduce::Sum(nullptr, sumBytes, codes, codes, countA + countB));
    CHECK_CUDA(cub::DeviceScan::ExclusiveSum(nullptr, scanBytes, counts, counts, std::max(countA, localCount) + 1));
    CHECK_CUDA(cub::DeviceReduce::Min(nullptr, minBytes, lower, lower, std::max(countA, localCount)));
    SurfacePatchBox* boxes = nullptr;
    CHECK_CUDA(
        cub::DeviceReduce::Reduce(nullptr, boxBytes, boxes, boxes, countA, MergeSurfacePatchBoxes{}, emptyBox()));
    return std::max({maxBytes, sumBytes, scanBytes, minBytes, boxBytes});
}
