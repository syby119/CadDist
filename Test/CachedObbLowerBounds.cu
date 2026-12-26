#include "Distance/GlobalDistanceKernels.cuh"
#include "Gpu/Buffer/Buffer.h"
#include "Gpu/Utility.h"
#include "PrecisionSupport.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

static void require(bool condition, char const* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

struct Output {
    uint64_t count, raw;
    Scalar lower;
    std::vector<SurfacePatchPair> pairs;
    std::vector<PatchPairDistanceBounds> bounds;
    std::vector<Scalar> squares;
};

static __global__ void upperSquares(int count, PatchPairDistanceBounds const* bounds, Scalar* output) {
    int const i = threadIdx.x;
    if (i < count) {
        output[i] = multiplyRoundedUp(bounds[i].lowerBound, bounds[i].lowerBound);
    }
}

// Run both enumeration passes, including a page that can omit some candidates.
// The boxes may be loose: point patches inside them can have larger valid OBB floors.
static Output enumerate(
    std::array<float, 4> cache,
    Scalar boxLower = 0,
    Scalar upper = 10,
    bool leafKeys = false,
    int leafB = 2,
    bool useCache = true,
    uint64_t pageBegin = 0,
    uint64_t pageEnd = 4,
    Scalar inherited = 0) {
    int const count = leafKeys ? 3 : 1;
    std::vector<SurfacePatchBox> a(count, {{0, 0, 0}, {1, 1, 1}, PatchPairBoundsStatus::Valid});
    std::vector<SurfacePatchBox> b(count, {{1 + boxLower, 0, 0}, {2 + boxLower, 1, 1}, PatchPairBoundsStatus::Valid});
    if (boxLower == 0) {
        b = a;
    }
    uint64_t const key = leafKeys ? (uint64_t(2) << 32) | uint32_t(leafB) : 0;
    gpu::Buffer<SurfacePatchBox> boxesA(count), boxesB(count);
    gpu::Buffer<uint64_t> keys(1), counts(1), offsets(2), raw(1);
    gpu::Buffer<float> squared(cache.size());
    gpu::Buffer<Scalar> lower(1), squareOutput(4);
    gpu::Buffer<SurfacePatchPair> pairs(4);
    gpu::Buffer<PatchPairDistanceBounds> bounds(4);
    CHECK_CUDA(cudaMemcpy(boxesA.data(), a.data(), a.size() * sizeof(a[0]), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(boxesB.data(), b.data(), b.size() * sizeof(b[0]), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(keys.data(), &key, sizeof(key), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(squared.data(), cache.data(), sizeof(cache), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemset(raw.data(), 0, sizeof(uint64_t)));
    LocalCandidateCoverage local{keys.data(), 1, leafKeys ? 2 : 1, !leafKeys, useCache ? squared.data() : nullptr};
    localCandidatePairsKernel<<<1, 32>>>(
        count,
        count,
        leafKeys ? 2 : 1,
        boxesA.data(),
        boxesB.data(),
        local,
        upper,
        counts.data(),
        lower.data(),
        nullptr,
        nullptr,
        nullptr,
        0,
        0,
        0,
        0,
        raw.data());
    CHECK_CUDA(cudaGetLastError());
    Output result{};
    counts.copyToHost(&result.count);
    raw.copyToHost(&result.raw);
    lower.copyToHost(&result.lower);
    std::array<uint64_t, 2> prefix{0, result.count};
    CHECK_CUDA(cudaMemcpy(offsets.data(), prefix.data(), sizeof(prefix), cudaMemcpyHostToDevice));
    pageEnd = std::min(pageEnd, result.count);
    if (pageBegin >= pageEnd) {
        return result;
    }
    localCandidatePairsKernel<<<1, 32>>>(
        count,
        count,
        leafKeys ? 2 : 1,
        boxesA.data(),
        boxesB.data(),
        local,
        upper,
        counts.data(),
        lower.data(),
        offsets.data(),
        pairs.data(),
        bounds.data(),
        pageBegin,
        pageEnd,
        0,
        inherited,
        nullptr);
    CHECK_CUDA(cudaGetLastError());
    uint64_t emittedCount = 0;
    counts.copyToHost(&emittedCount);
    require(emittedCount == result.count, "Counting and emitting disagree on retained candidates");
    result.pairs.resize(pageEnd - pageBegin);
    result.bounds.resize(result.pairs.size());
    result.squares.resize(result.pairs.size());
    pairs.copyToHost(std::span(result.pairs));
    bounds.copyToHost(std::span(result.bounds));
    upperSquares<<<1, 32>>>(int(result.bounds.size()), bounds.data(), squareOutput.data());
    CHECK_CUDA(cudaGetLastError());
    squareOutput.copyToHost(std::span(result.squares));
    return result;
}

static void strongerRetainedBounds() {
    auto result = enumerate({36, 0, 0, 0}, 5);
    require(
        result.count == 1 && result.lower == 6 && result.bounds[0].lowerBound == 6,
        "Retained OBB bound did not strengthen both the reduction and queued record");
    require(
        result.bounds[0].status == PatchPairBoundsStatus::NeedsEvaluation,
        "An inherited floor was mistaken for an evaluated region");
    result = enumerate({36, 0, 0, 0}, 5, 10, false, 2, true, 0, 4, 7);
    require(result.lower == 6 && result.bounds[0].lowerBound == 7, "Page inheritance weakened the initial floor");
    result = enumerate({4, 0, 0, 0}, 5);
    require(result.lower == 5 && result.bounds[0].lowerBound == 5, "A weaker OBB replaced the Global lower bound");
    result = enumerate({64, 0, 0, 0}, 5, 8);
    require(result.count == 0 && result.lower == 8 && result.bounds.empty(), "Cached exclusion changed");
    result = enumerate({36, 0, 0, 0}, 5, 10, false, 2, false);
    require(result.lower == 5, "A query without a trusted cache reused OBB bounds");
    for (float value : {-1.f, std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()}) {
        result = enumerate({value, 0, 0, 0}, 5);
        require(
            result.count == 1 && result.lower == 5 && result.bounds[0].lowerBound == 5,
            "An unavailable cache value changed the covering lower bound");
    }
}

static void leafSlotsAndPaging() {
    auto result = enumerate({4, 9, 16, 25}, 0, 10, true);
    std::array<Scalar, 4> expected{2, 4, 3, 5};
    require(result.count == 4 && result.raw == 4 && result.lower == 2, "Leaf-pair reduction lost coverage");
    for (int i = 0; i < 4; ++i) {
        require(
            result.bounds[i].lowerBound == expected[i] && result.pairs[i].a.baseTriangleIndex == i / 2 &&
                result.pairs[i].b.baseTriangleIndex == i % 2,
            "Four-slot Local cache was mapped to the wrong patch pair");
    }
    result = enumerate({4, 9, 16, 25}, 0, 10, true, 2, true, 1, 3);
    require(
        result.count == 4 && result.lower == 2 && result.bounds.size() == 2 && result.bounds[0].lowerBound == 4 &&
            result.bounds[1].lowerBound == 3,
        "A resumed initial page lost its cache floors or changed numbering");
    result = enumerate({4, 9, 10000, 10000}, 0, 10, true, 3);
    require(
        result.count == 2 && result.raw == 2 && result.bounds[0].lowerBound == 2 && result.bounds[1].lowerBound == 3,
        "Padding slots were treated as actual triangle-pair bounds");
}

static void directedSquareRoots() {
    for (float value : {std::numeric_limits<float>::denorm_min(), 2.f, std::numeric_limits<float>::max()}) {
        auto result = enumerate({value, 0, 0, 0}, 0, Scalar(3e19));
        require(
            result.count == 1 && result.bounds[0].lowerBound > 0 && std::isfinite(result.lower),
            "A positive finite squared distance was lost or overflowed");
        // Upward squaring of a valid downward square root cannot exceed the
        // exactly represented input. This catches unsafe nearest rounding too.
        require(result.squares[0] <= Scalar(value), "Cached squared distance was converted to an excessive floor");
        require(result.lower >= Scalar(.99) * Scalar(std::sqrt(double(value))), "Square root became needlessly weak");
    }
}

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        return 77;
    }
    try {
        strongerRetainedBounds();
        leafSlotsAndPaging();
        directedSquareRoots();
        std::cout << "Cached OBB lower bounds: retention, paging and directed rounding passed\n";
    }
    catch (std::exception const& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
