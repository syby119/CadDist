// Queue and initialization kernels instantiate identical CUB reductions in
// separate CUDA translation units. Give the queue its own registration names.
#define THRUST_CUB_WRAPPED_NAMESPACE caddist_queue

#include "DirectedRounding.cuh"
#include "PatchPairRefinement.cuh"
#include "PatchPairQueue.cuh"
#include "Gpu/Utility.h"

#include <cub/block/block_reduce.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_reduce.cuh>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace cub = caddist_queue::cub;

static constexpr int queueBlockSize = 128;

static __device__ bool samePoint(Scalar2 a, Scalar2 b) {
    return a.x == b.x && a.y == b.y;
}

static __device__ bool canSplit(SurfacePatchDomain const& domain) {
    return domain.depth < maxSurfacePatchSubdivisionDepth &&
           !(samePoint(domain.bary0, domain.bary1) && samePoint(domain.bary1, domain.bary2));
}

static __device__ PatchPairSplitSide
chooseSide(SurfacePatchPair const& pair, PatchPairRefinementMetrics const& metrics) {
    Scalar gap = metrics.globalUpperBound - metrics.lowerBound;
    if (gap <= 0) {
        return PatchPairSplitSide::None;
    }

    // Midpoint subdivision reduces the selected side's deviation bound by at
    // least a factor of four when it inherits the original derivative bounds.
    // Choosing the larger deviation gives the largest guaranteed reduction in
    // deviationA + deviationB. FW convergence is not part of this decision.
    if (metrics.deviationA > metrics.deviationB) {
        return PatchPairSplitSide::A;
    }
    if (metrics.deviationB > metrics.deviationA) {
        return PatchPairSplitSide::B;
    }

    // Break ties by physical size, then depth. This also lets affine domains
    // shrink if their feasible upper bound has not closed the gap yet.
    // The curved patch diameter is bounded by chordDiameter + 2*deviation.
    Scalar sizeA = metrics.chordDiameterA + 2 * metrics.deviationA;
    Scalar sizeB = metrics.chordDiameterB + 2 * metrics.deviationB;
    if (sizeA > sizeB) {
        return PatchPairSplitSide::A;
    }
    if (sizeB > sizeA) {
        return PatchPairSplitSide::B;
    }
    return pair.a.depth <= pair.b.depth ? PatchPairSplitSide::A : PatchPairSplitSide::B;
}

static __device__ PatchPairSplitSide
chooseSplittableSide(SurfacePatchPair const& pair, PatchPairRefinementMetrics const& metrics) {
    PatchPairSplitSide side = chooseSide(pair, metrics);
    if (side == PatchPairSplitSide::A && !canSplit(pair.a)) {
        return canSplit(pair.b) ? PatchPairSplitSide::B : PatchPairSplitSide::None;
    }
    if (side == PatchPairSplitSide::B && !canSplit(pair.b)) {
        return canSplit(pair.a) ? PatchPairSplitSide::A : PatchPairSplitSide::None;
    }
    return side;
}

static __device__ Scalar2 midpoint(Scalar2 a, Scalar2 b) {
    // Valid barycentric components are in [0,1], so addition cannot overflow.
    return {(a.x + b.x) * Scalar(0.5), (a.y + b.y) * Scalar(0.5)};
}

static __device__ void writeChildren(
    SurfacePatchPair const& pair,
    PatchPairSplitSide side,
    SurfacePatchPair* children,
    PatchPairDistanceBounds* bounds = nullptr,
    Scalar inheritedLower = 0) {
    auto const& parent = side == PatchPairSplitSide::A ? pair.a : pair.b;
    Scalar2 m01 = midpoint(parent.bary0, parent.bary1);
    Scalar2 m12 = midpoint(parent.bary1, parent.bary2);
    Scalar2 m20 = midpoint(parent.bary2, parent.bary0);
    int depth = parent.depth + 1;
    int base = parent.baseTriangleIndex;
    SurfacePatchDomain parts[] = {
        {base, depth, parent.bary0, m01, m20},
        {base, depth, parent.bary1, m12, m01},
        {base, depth, parent.bary2, m20, m12},
        {base, depth, m01, m12, m20}
    };

    // Only queue expansion requests pending bounds. The parent lower bound
    // remains valid for all four children until they are evaluated.
    PatchPairDistanceBounds pending{};
    pending.lowerBound = inheritedLower;
    pending.upperBound = std::numeric_limits<Scalar>::infinity();
    pending.status = PatchPairBoundsStatus::NeedsEvaluation;
    for (int i = 0; i < 4; ++i) {
        auto child = pair;
        if (side == PatchPairSplitSide::A) {
            child.a = parts[i];
        }
        else {
            child.b = parts[i];
        }
        children[i] = child;
        if (bounds) {
            bounds[i] = pending;
        }
    }
}

static __global__ void subdivideKernel(
    int count,
    SurfacePatchPair const* parents,
    PatchPairRefinementMetrics const* metrics,
    SurfacePatchPair* children,
    PatchPairSplitDecision* decisions) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) {
        return;
    }

    SurfacePatchPair parent = parents[i];
    PatchPairSplitSide side = chooseSplittableSide(parent, metrics[i]);

    if (side == PatchPairSplitSide::None) {
        children[4 * i] = parent;
        decisions[i] = {side, 1};
        return;
    }

    writeChildren(parent, side, children + 4 * i);
    decisions[i] = {side, 4};
}

enum class QueueRecordStatus : uint8_t { Invalid, Valid, PrecisionLimit };

// A non-owning view of caller-allocated scratch space. Geometry and bounds
// remain in separate Scalar-buffered arrays; only keys and indices are sorted.
struct PatchPairQueueScratch {
    Scalar* values;
    ScalarBits* keys0;
    ScalarBits* keys1;
    int* indices0;
    int* indices1;
    QueueRecordStatus* status;
    Scalar* minUpper;
    int64_t* minIndex;
    void* cub;
    size_t arrayBytes;
};

template <typename T>
static T* takeBuffer(std::byte* base, size_t& offset, size_t count) {
    offset = (offset + alignof(T) - 1) / alignof(T) * alignof(T);
    T* pointer = base ? reinterpret_cast<T*>(base + offset) : nullptr;
    offset += count * sizeof(T);
    return pointer;
}

static PatchPairQueueScratch bindScratch(void* storage, int count) {
    auto* base = static_cast<std::byte*>(storage);
    size_t offset = 0;
    PatchPairQueueScratch result;
    result.values = takeBuffer<Scalar>(base, offset, count);
    result.keys0 = takeBuffer<ScalarBits>(base, offset, count);
    result.keys1 = takeBuffer<ScalarBits>(base, offset, count);
    result.indices0 = takeBuffer<int>(base, offset, count);
    result.indices1 = takeBuffer<int>(base, offset, count);
    result.status = takeBuffer<QueueRecordStatus>(base, offset, count);
    result.minUpper = takeBuffer<Scalar>(base, offset, 1);
    result.minIndex = takeBuffer<int64_t>(base, offset, 1);
    result.arrayBytes = (offset + 255) / 256 * 256;
    result.cub = base ? base + result.arrayBytes : nullptr;
    return result;
}

static size_t cubStorageBytes(int count) {
    Scalar* values = nullptr;
    int64_t* index = nullptr;
    size_t argminBytes = 0;
    size_t minBytes = 0;
    size_t sortBytes = 0;
    CHECK_CUDA(cub::DeviceReduce::ArgMin(nullptr, argminBytes, values, values, index, count));
    CHECK_CUDA(cub::DeviceReduce::Min(nullptr, minBytes, values, values, count));
    cub::DoubleBuffer<ScalarBits> keys(nullptr, nullptr);
    cub::DoubleBuffer<int> indices(nullptr, nullptr);
    CHECK_CUDA(
        cub::DeviceRadixSort::SortPairs(
            nullptr, sortBytes, keys, indices, count, 0, std::numeric_limits<ScalarBits>::digits));
    return std::max({argminBytes, minBytes, sortBytes});
}

static __device__ bool validBarycentric(Scalar2 p) {
    return ::isfinite(p.x) && ::isfinite(p.y) && p.x >= 0 && p.y >= 0 && p.x + p.y <= 1;
}

static __device__ bool validDomain(SurfacePatchDomain const& domain) {
    return domain.baseTriangleIndex >= 0 && domain.depth >= 0 && domain.depth <= maxSurfacePatchSubdivisionDepth &&
           validBarycentric(domain.bary0) && validBarycentric(domain.bary1) && validBarycentric(domain.bary2);
}

static __device__ bool nonnegativeFinite(Scalar value) {
    return ::isfinite(value) && value >= 0;
}

static __device__ bool validRecord(SurfacePatchPair const& pair, PatchPairDistanceBounds const& bounds) {
    return (bounds.status == PatchPairBoundsStatus::Valid || bounds.status == PatchPairBoundsStatus::PrecisionLimit) &&
           validDomain(pair.a) && validDomain(pair.b) && nonnegativeFinite(bounds.lowerBound) &&
           nonnegativeFinite(bounds.upperBound) && bounds.lowerBound <= bounds.upperBound &&
           nonnegativeFinite(bounds.deviationA) && nonnegativeFinite(bounds.deviationB) &&
           nonnegativeFinite(bounds.chordDiameterA) && nonnegativeFinite(bounds.chordDiameterB) &&
           validBarycentric(bounds.witnessA) && validBarycentric(bounds.witnessB);
}

static __global__ void upperKeysKernel(
    int count,
    SurfacePatchPair const* pairs,
    PatchPairDistanceBounds const* bounds,
    Scalar* values,
    QueueRecordStatus* status) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(count)) {
        return;
    }
    if (!validRecord(pairs[i], bounds[i])) {
        status[i] = QueueRecordStatus::Invalid;
        values[i] = std::numeric_limits<Scalar>::infinity();
        return;
    }
    status[i] = bounds[i].status == PatchPairBoundsStatus::PrecisionLimit ? QueueRecordStatus::PrecisionLimit
                                                                          : QueueRecordStatus::Valid;
    values[i] = bounds[i].upperBound;
}

static __global__ void beginQueueKernel(
    int count,
    int capacity,
    SurfacePatchPair const* pairs,
    PatchPairDistanceBounds const* bounds,
    Scalar const* minUpper,
    int64_t const* minIndex,
    QueueRecordStatus const* status,
    PatchPairQueueState* state) {
    auto best = state->best;
    bool noIncumbent = best.distance == std::numeric_limits<Scalar>::infinity();
    bool validIncumbent = nonnegativeFinite(best.distance) && best.triangleA >= 0 && best.triangleB >= 0 &&
                          validBarycentric(best.baryA) && validBarycentric(best.baryB);
    *state = PatchPairQueueState{};
    state->inputCount = count;
    state->capacity = capacity;
    if (validIncumbent) {
        state->best = best;
    }
    if (!noIncumbent && !validIncumbent) {
        state->status = PatchPairQueueStatus::InvalidIncumbent;
    }
    // When all keys are infinite, CUB may return its largest-finite sentinel.
    // Require a matching record before accepting a new incumbent.
    if (count > 0 && *minIndex >= 0 && *minIndex < count && status[*minIndex] != QueueRecordStatus::Invalid &&
        *minUpper == bounds[*minIndex].upperBound && *minUpper < state->best.distance) {
        int i = static_cast<int>(*minIndex);
        state->best.distance = *minUpper > 0 ? *minUpper : Scalar(0.0);
        state->best.triangleA = pairs[i].a.baseTriangleIndex;
        state->best.triangleB = pairs[i].b.baseTriangleIndex;
        state->best.baryA = bounds[i].witnessA;
        state->best.baryB = bounds[i].witnessB;
    }
}

struct PatchPairQueueCounts {
    int active;
    int refinable;
    int stalled;
    int invalid;
    int precision;
    int toleranceRetired = 0;
    Scalar retiredLower = std::numeric_limits<Scalar>::infinity();
};

struct AddPatchPairQueueCounts {
    __device__ PatchPairQueueCounts operator()(PatchPairQueueCounts a, PatchPairQueueCounts b) const {
        return {
            a.active + b.active,
            a.refinable + b.refinable,
            a.stalled + b.stalled,
            a.invalid + b.invalid,
            a.precision + b.precision,
            a.toleranceRetired + b.toleranceRetired,
            ::fmin(a.retiredLower, b.retiredLower)
        };
    }
};

static __global__ void classifyQueueKernel(
    int count,
    SurfacePatchPair const* pairs,
    PatchPairDistanceBounds const* bounds,
    QueueRecordStatus const* status,
    ScalarBits* keys,
    int* indices,
    Scalar* lowerValues,
    PatchPairQueueState* state,
    Scalar distanceTolerance) {
    using Reduce = cub::BlockReduce<PatchPairQueueCounts, queueBlockSize>;
    __shared__ typename Reduce::TempStorage reduction;
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    PatchPairQueueCounts counts{};
    if (i < size_t(count)) {
        bool good = status[i] == QueueRecordStatus::Valid;
        bool precision = status[i] == QueueRecordStatus::PrecisionLimit;
        bool exactPruned = good && bounds[i].lowerBound >= state->best.distance;
#if CADDIST_USE_DOUBLE
        Scalar toleranceGap = ::nextafter(
            subtractRoundedUp(state->best.distance, bounds[i].lowerBound), std::numeric_limits<Scalar>::infinity());
#else
        Scalar toleranceGap = ::nextafterf(
            subtractRoundedUp(state->best.distance, bounds[i].lowerBound), std::numeric_limits<Scalar>::infinity());
#endif
        bool toleranceRetired = good && !exactPruned && distanceTolerance > 0 && toleranceGap <= distanceTolerance;
        bool active = !exactPruned && !toleranceRetired;
        bool refinable = active && good && (canSplit(pairs[i].a) || canSplit(pairs[i].b));
        counts = {
            active,
            refinable,
            active && good && !refinable,
            active && !good && !precision,
            precision,
            toleranceRetired,
            active ? std::numeric_limits<Scalar>::infinity()
                   : (bounds[i].lowerBound > 0 ? bounds[i].lowerBound : Scalar(0))
        };
        // Canonicalize -0 before packing the nonnegative value below the sign bit.
        Scalar lower = good && bounds[i].lowerBound > 0 ? bounds[i].lowerBound : Scalar(0.0);
        constexpr ScalarBits blockedBit = ScalarBits{1} << (std::numeric_limits<ScalarBits>::digits - 1);
        keys[i] =
            active ? (scalarToBits(lower) | (refinable ? 0 : blockedBit)) : std::numeric_limits<ScalarBits>::max();
        indices[i] = static_cast<int>(i);
        lowerValues[i] = active ? lower : std::numeric_limits<Scalar>::infinity();
    }
    auto total = Reduce(reduction).Reduce(counts, AddPatchPairQueueCounts{});
    if (threadIdx.x == 0) {
        atomicAdd(&state->activeCount, total.active);
        atomicAdd(&state->refinableCount, total.refinable);
        atomicAdd(&state->stalledCount, total.stalled);
        atomicAdd(&state->invalidCount, total.invalid);
        atomicAdd(&state->precisionCount, total.precision);
        atomicAdd(&state->toleranceRetiredCount, total.toleranceRetired);
        if (::isfinite(total.retiredLower)) {
#if CADDIST_USE_DOUBLE
            atomicMin(
                reinterpret_cast<unsigned long long*>(&state->retiredLowerBound),
                static_cast<unsigned long long>(scalarToBits(total.retiredLower)));
#else
            atomicMin(reinterpret_cast<unsigned int*>(&state->retiredLowerBound), scalarToBits(total.retiredLower));
#endif
        }
    }
}

static __global__ void finishQueueKernel(int maxSplits, PatchPairQueueState* state) {
    state->nextCount = state->activeCount;
    if (state->activeCount == 0) {
        state->lowerBound = state->best.distance;
    }
    state->lowerBound = ::fmin(state->lowerBound, state->retiredLowerBound);
    if (state->status == PatchPairQueueStatus::InvalidIncumbent) {
        return;
    }
    if (state->invalidCount > 0) {
        state->status = PatchPairQueueStatus::InvalidBounds;
        return;
    }
    if (state->precisionCount > 0) {
        state->status = PatchPairQueueStatus::PrecisionLimit;
        return;
    }
    if (state->activeCount == 0) {
        state->status = PatchPairQueueStatus::Empty;
        return;
    }
    if (state->refinableCount == 0) {
        state->status = PatchPairQueueStatus::PrecisionLimit;
        return;
    }
    int quota = (state->capacity - state->activeCount) / 3;
    state->splitCount = min(state->refinableCount, min(quota, maxSplits));
    state->nextCount += 3 * state->splitCount;
    state->status = state->splitCount > 0
                        ? PatchPairQueueStatus::Ready
                        : (quota == 0 ? PatchPairQueueStatus::CapacityLimit : PatchPairQueueStatus::SplitBudgetLimit);
}

static __global__ void permuteQueueKernel(
    int count,
    SurfacePatchPair const* pairs,
    PatchPairDistanceBounds const* bounds,
    int const* indices,
    SurfacePatchPair* sortedPairs,
    PatchPairDistanceBounds* sortedBounds,
    PatchPairQueueState const* state) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(count) || i >= size_t(state->activeCount)) {
        return;
    }
    int old = indices[i];
    sortedPairs[i] = pairs[old];
    sortedBounds[i] = bounds[old];
}

static __global__ void expandQueueKernel(
    int count,
    SurfacePatchPair const* sortedPairs,
    PatchPairDistanceBounds const* sortedBounds,
    SurfacePatchPair* nextPairs,
    PatchPairDistanceBounds* nextBounds,
    PatchPairQueueState const* state) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(count) || i >= size_t(state->activeCount)) {
        return;
    }
    auto parent = sortedPairs[i];
    auto bounds = sortedBounds[i];
    int splitCount = state->splitCount;
    if (i >= size_t(splitCount)) {
        size_t write = i + 3 * size_t(splitCount);
        nextPairs[write] = parent;
        nextBounds[write] = bounds;
        return;
    }
    PatchPairRefinementMetrics metrics{
        bounds.lowerBound,
        state->best.distance,
        bounds.deviationA,
        bounds.deviationB,
        bounds.chordDiameterA,
        bounds.chordDiameterB
    };
    auto side = chooseSplittableSide(parent, metrics);
    writeChildren(parent, side, nextPairs + 4 * i, nextBounds + 4 * i, bounds.lowerBound);
}

void subdivideSurfacePatchPairs(
    int count,
    SurfacePatchPair const* parents,
    PatchPairRefinementMetrics const* metrics,
    SurfacePatchPair* children,
    PatchPairSplitDecision* decisions,
    cudaStream_t stream) {
    if (count < 0 || count > std::numeric_limits<int>::max() / 4) {
        throw std::invalid_argument("Invalid triangle pair subdivision count");
    }
    if (count == 0) {
        return;
    }
    subdivideKernel<<<divUp(count, queueBlockSize), queueBlockSize, 0, stream>>>(
        count, parents, metrics, children, decisions);
}

size_t patchPairQueueStorageBytes(int count) {
    if (count < 0) {
        throw std::invalid_argument("Invalid triangle pair queue count");
    }
    if (count == 0) {
        return 0;
    }
    return bindScratch(nullptr, count).arrayBytes + cubStorageBytes(count);
}

void preparePatchPairQueue(
    int count,
    int capacity,
    SurfacePatchPair const* pairs,
    PatchPairDistanceBounds const* bounds,
    SurfacePatchPair* sortedPairs,
    PatchPairDistanceBounds* sortedBounds,
    PatchPairQueueState* state,
    void* storage,
    size_t storageBytes,
    int maxSplits,
    cudaStream_t stream,
    Scalar distanceTolerance) {
    if (count < 0 || capacity < count || maxSplits < 0 || !state || !std::isfinite(distanceTolerance) ||
        distanceTolerance < 0) {
        throw std::invalid_argument("Invalid triangle pair queue count, capacity, budget or state");
    }
    if (count == 0) {
        beginQueueKernel<<<1, 1, 0, stream>>>(0, capacity, nullptr, nullptr, nullptr, nullptr, nullptr, state);
        finishQueueKernel<<<1, 1, 0, stream>>>(maxSplits, state);
        return;
    }
    if (!pairs || !bounds || !sortedPairs || !sortedBounds || !storage || pairs == sortedPairs ||
        bounds == sortedBounds || reinterpret_cast<uintptr_t>(storage) % 256 != 0) {
        throw std::invalid_argument("Missing or overlapping triangle pair queue arrays, or unaligned storage");
    }
    size_t required = patchPairQueueStorageBytes(count);
    if (storageBytes < required) {
        throw std::invalid_argument("Insufficient triangle pair queue temporary storage");
    }
    auto scratch = bindScratch(storage, count);
    size_t tempBytes = storageBytes - scratch.arrayBytes;
    int blocks = divUp(count, queueBlockSize);
    upperKeysKernel<<<blocks, queueBlockSize, 0, stream>>>(count, pairs, bounds, scratch.values, scratch.status);
    CHECK_CUDA(
        cub::DeviceReduce::ArgMin(
            scratch.cub, tempBytes, scratch.values, scratch.minUpper, scratch.minIndex, count, stream));
    beginQueueKernel<<<1, 1, 0, stream>>>(
        count, capacity, pairs, bounds, scratch.minUpper, scratch.minIndex, scratch.status, state);
    classifyQueueKernel<<<blocks, queueBlockSize, 0, stream>>>(
        count,
        pairs,
        bounds,
        scratch.status,
        scratch.keys0,
        scratch.indices0,
        scratch.values,
        state,
        distanceTolerance);
    tempBytes = storageBytes - scratch.arrayBytes;
    CHECK_CUDA(cub::DeviceReduce::Min(scratch.cub, tempBytes, scratch.values, &state->lowerBound, count, stream));
    cub::DoubleBuffer<ScalarBits> keys(scratch.keys0, scratch.keys1);
    cub::DoubleBuffer<int> indices(scratch.indices0, scratch.indices1);
    tempBytes = storageBytes - scratch.arrayBytes;
    CHECK_CUDA(
        cub::DeviceRadixSort::SortPairs(
            scratch.cub, tempBytes, keys, indices, count, 0, std::numeric_limits<ScalarBits>::digits, stream));
    finishQueueKernel<<<1, 1, 0, stream>>>(maxSplits, state);
    permuteQueueKernel<<<blocks, queueBlockSize, 0, stream>>>(
        count, pairs, bounds, indices.Current(), sortedPairs, sortedBounds, state);
}

void expandPatchPairQueue(
    int count,
    SurfacePatchPair const* sortedPairs,
    PatchPairDistanceBounds const* sortedBounds,
    SurfacePatchPair* nextPairs,
    PatchPairDistanceBounds* nextBounds,
    PatchPairQueueState const* state,
    cudaStream_t stream) {
    if (count < 0) {
        throw std::invalid_argument("Invalid triangle pair expansion count");
    }
    if (count == 0) {
        return;
    }
    if (!sortedPairs || !sortedBounds || !nextPairs || !nextBounds || !state || sortedPairs == nextPairs ||
        sortedBounds == nextBounds) {
        throw std::invalid_argument("Missing or overlapping triangle pair expansion arrays");
    }
    expandQueueKernel<<<divUp(count, queueBlockSize), queueBlockSize, 0, stream>>>(
        count, sortedPairs, sortedBounds, nextPairs, nextBounds, state);
}
