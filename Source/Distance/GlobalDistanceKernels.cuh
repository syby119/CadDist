#pragma once

// Private kernels for model validation, hierarchy construction, candidate
// enumeration and queue transfers. Included by the host query implementation.
#include "GlobalDistanceSearch.cuh"
#include "DirectedRounding.cuh"
#include <cub/device/device_reduce.cuh>
#include <cub/device/device_scan.cuh>
#include <cub/device/device_radix_sort.cuh>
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

static __global__ void selectLocalSeedPairsKernel(
    int count,
    int2 const* candidates,
    int countA,
    int countB,
    SurfacePatchBox const* boxesA,
    SurfacePatchBox const* boxesB,
    Scalar upper,
    SurfacePatchPair* pairs,
    int* counts) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(count)) {
        return;
    }
    auto pair = candidates[i];
    if (pair.x < 0 || pair.x >= countA || pair.y < 0 || pair.y >= countB) {
        return;
    }
    atomicAdd(counts, 1);
    if (boxDistanceLower(boxesA[pair.x], boxesB[pair.y]) >= upper) {
        atomicAdd(counts + 1, 1);
        return;
    }
    int index = atomicAdd(counts + 2, 1);
    pairs[index] = {rootDomain(pair.x), rootDomain(pair.y)};
}

// Stackless DFS over the complete heap. Moving to a sibling or climbing until
// a right sibling exists visits every unpruned subtree without a fixed stack.
static __device__ int nextSubtree(int node) {
    while (node > 1 && (node & 1)) {
        node >>= 1;
    }
    return node == 1 ? 0 : node + 1;
}

static __device__ int triangleLeaf(int triangle, int count, int firstLeaf) {
    int node = 1;
    while (node < firstLeaf) {
        int left = count - count / 2;
        if (triangle < left) {
            node *= 2;
            count = left;
        }
        else {
            node = 2 * node + 1;
            triangle -= left;
            count /= 2;
        }
    }
    return node;
}

static __device__ bool localContains(LocalCandidateCoverage const& local, int a, int b) {
    uint64_t key = (uint64_t(uint32_t(a)) << 32) | uint32_t(b);
    int begin = 0, end = local.count;
    while (begin < end) {
        int middle = begin + (end - begin) / 2;
        if (local.keys[middle] < key) {
            begin = middle + 1;
        }
        else {
            end = middle;
        }
    }
    return begin < local.count && local.keys[begin] == key;
}

static __device__ Scalar certifiedPairLower(
    int a,
    int b,
    SurfacePatchBox const* boxesA,
    SurfacePatchBox const* boxesB,
    LocalCandidateCoverage const& local) {
    return boxDistanceLower(boxesA[a], boxesB[b]);
}

static __device__ void emitInitialPair(
    int a,
    int b,
    Scalar lower,
    Scalar inheritedLower,
    size_t write,
    SurfacePatchPair* pairs,
    PatchPairDistanceBounds* bounds) {
    pairs[write] = {rootDomain(a), rootDomain(b)};
    PatchPairDistanceBounds pending{};
    pending.lowerBound = ::fmax(lower, inheritedLower);
    pending.upperBound = std::numeric_limits<Scalar>::infinity();
    pending.status = PatchPairBoundsStatus::NeedsEvaluation;
    bounds[write] = pending;
}

static __global__ void localCandidatePairsKernel(
    int countA,
    int countB,
    int firstLeafB,
    SurfacePatchBox const* boxesA,
    SurfacePatchBox const* boxesB,
    LocalCandidateCoverage local,
    Scalar upper,
    uint64_t* counts,
    Scalar* lowerValues,
    uint64_t const* offsets,
    SurfacePatchPair* pairs,
    PatchPairDistanceBounds* bounds,
    uint64_t pageBegin,
    uint64_t pageEnd,
    size_t outputBegin,
    Scalar inheritedLower,
    uint64_t* rawCount) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(local.count)) {
        return;
    }
    if (pairs && (offsets[i + 1] <= pageBegin || offsets[i] >= pageEnd)) {
        return;
    }
    uint64_t count = 0;
    Scalar lower = upper;
    // Duplicate keys do not duplicate regions in the coverage partition.
    auto key = local.keys[i];
    int a = int(key >> 32), b = int(uint32_t(key));
    bool valid = local.triangles
                     ? (a >= 0 && a < countA && b >= 0 && b < countB)
                     : (a >= local.firstLeafA && a < 2 * local.firstLeafA && b >= firstLeafB && b < 2 * firstLeafB);
    if (valid && (i == 0 || local.keys[i - 1] != key)) {
        int2 ar = local.triangles ? int2{a, a + 1} : leafRange(a - local.firstLeafA, local.firstLeafA, countA);
        int2 br = local.triangles ? int2{b, b + 1} : leafRange(b - firstLeafB, firstLeafB, countB);
        if (rawCount) {
            atomicAdd(
                reinterpret_cast<unsigned long long*>(rawCount),
                static_cast<unsigned long long>((ar.y - ar.x) * (br.y - br.x)));
        }
        for (int ta = ar.x; ta < ar.y; ++ta) {
            for (int tb = br.x; tb < br.y; ++tb) {
                Scalar distance = certifiedPairLower(ta, tb, boxesA, boxesB, local);
                if (local.lower2) {
                    size_t slot = local.triangles ? i : 4 * i + (ta - ar.x) + 2 * (tb - br.x);
                    float cached = local.lower2[slot];
                    // Compare squared quantities first; retain unknown/nonfinite
                    // bounds. Padding never appears in these actual leaf ranges.
                    if (::isfinite(cached) && cached >= 0) {
                        if (Scalar(cached) >= multiplyRoundedUp(upper, upper)) {
                            continue;
                        }
                        // The same trusted cache already supports exclusion.
                        // Keep its distance floor for retained regions too;
                        // queued evaluations and descendants preserve this floor.
                        distance = ::fmax(distance, sqrtRoundedDown(Scalar(cached)));
                    }
                }
                if (distance >= upper) {
                    continue;
                }
                lower = ::fmin(lower, distance);
                uint64_t candidate = pairs ? offsets[i] + count : 0;
                if (pairs && candidate >= pageBegin && candidate < pageEnd) {
                    emitInitialPair(
                        ta, tb, distance, inheritedLower, outputBegin + size_t(candidate - pageBegin), pairs, bounds);
                }
                ++count;
            }
        }
    }
    if (counts) {
        counts[i] = count;
    }
    if (lowerValues) {
        lowerValues[i] = lower;
    }
}

// The same traversal counts and emits candidates, using one fixed feasible U.
// A CUB 64-bit exclusive scan separates the two passes, and the host checks the
// total before the emitting pass. No truncated candidate list can be accepted.
static __global__ void initialPairsKernel(
    int countA,
    int countB,
    int firstLeaf,
    SurfacePatchBox const* a,
    SurfacePatchBox const* b,
    SurfacePatchBox const* nodes,
    Scalar upper,
    uint64_t* counts,
    Scalar* lowerValues,
    uint64_t const* offsets,
    SurfacePatchPair* pairs,
    PatchPairDistanceBounds* bounds,
    uint64_t pageBegin,
    uint64_t pageEnd,
    Scalar inheritedLower,
    LocalCandidateCoverage local = {},
    size_t outputBegin = 0) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(countA)) {
        return;
    }
    // Prefix offsets also define an implicit candidate list. Only triangles
    // intersecting this page traverse B; no full candidate array is allocated.
    if (pairs && (offsets[i + 1] <= pageBegin || offsets[i] >= pageEnd)) {
        return;
    }
    auto box = a[i];
    int localA = local.count == 0 ? 0 : (local.triangles ? int(i) : triangleLeaf(int(i), countA, local.firstLeafA));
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
        if (!local.triangles && localContains(local, localA, node)) {
            node = nextSubtree(node);
            continue;
        }
        for (int j = range.x; j < range.y; ++j) {
            if (local.triangles && localContains(local, localA, j)) {
                continue;
            }
            Scalar distance = certifiedPairLower(int(i), j, a, b, local);
            if (distance >= upper) {
                continue;
            }
            lower = ::fmin(lower, distance);
            uint64_t candidate = pairs ? offsets[i] + count : 0;
            if (pairs && candidate >= pageBegin && candidate < pageEnd) {
                size_t write = outputBegin + static_cast<size_t>(candidate - pageBegin);
                emitInitialPair(int(i), j, distance, inheritedLower, write, pairs, bounds);
            }
            ++count;
        }
        node = nextSubtree(node);
    }
    if (counts) {
        counts[i] = count;
    }
    if (lowerValues) {
        lowerValues[i] = lower;
    }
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
