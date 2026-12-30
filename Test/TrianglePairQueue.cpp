#include "Distance/PatchPairQueue.cuh"
#include "Query/GlobalDistanceTaskBacklog.h"
#include "Gpu/Utility.h"
#include "Gpu/Stream.h"
#include "Gpu/Buffer/Buffer.h"
#include "PrecisionSupport.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

static void require(bool condition, char const* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

static SurfacePatchDomain domain(int index, int depth = 0) {
    Scalar scale = std::ldexp(Scalar(1.0), -depth);
    return {index, depth, {0, 0}, {scale, 0}, {0, scale}};
}

static SurfacePatchPair pair(int index) {
    return {domain(2 * index), domain(2 * index + 1)};
}

static PatchPairDistanceBounds bounds(int index, Scalar lower = 1, Scalar upper = 10) {
    PatchPairDistanceBounds result{};
    result.lowerBound = lower;
    result.upperBound = upper;
    result.chordLowerBound = lower;
    result.chordUpperBound = upper;
    result.deviationA = index % 2 ? 1 : 2;
    result.deviationB = index % 2 ? 2 : 1;
    result.chordDiameterA = 10 + index * Scalar(0.125);
    result.chordDiameterB = 20 + index * Scalar(0.25);
    result.fwIterations = index;
    result.status = PatchPairBoundsStatus::Valid;
    return result;
}

static bool equal(Scalar2 a, Scalar2 b) {
    return a.x == b.x && a.y == b.y;
}

static bool equal(SurfacePatchDomain const& a, SurfacePatchDomain const& b) {
    return a.baseTriangleIndex == b.baseTriangleIndex && a.depth == b.depth && equal(a.bary0, b.bary0) &&
           equal(a.bary1, b.bary1) && equal(a.bary2, b.bary2);
}

static bool equal(SurfacePatchPair const& a, SurfacePatchPair const& b) {
    return equal(a.a, b.a) && equal(a.b, b.b);
}

static bool equal(PatchPairDistanceBounds const& a, PatchPairDistanceBounds const& b) {
    return a.lowerBound == b.lowerBound && a.upperBound == b.upperBound && a.chordLowerBound == b.chordLowerBound &&
           a.chordUpperBound == b.chordUpperBound && a.deviationA == b.deviationA && a.deviationB == b.deviationB &&
           a.chordDiameterA == b.chordDiameterA && a.chordDiameterB == b.chordDiameterB &&
           equal(a.witnessA, b.witnessA) && equal(a.witnessB, b.witnessB) && a.fwIterations == b.fwIterations &&
           a.status == b.status;
}

struct Output {
    PatchPairQueueState state;
    std::vector<SurfacePatchPair> sortedPairs;
    std::vector<PatchPairDistanceBounds> sortedBounds;
    std::vector<SurfacePatchPair> expandedPairs;
    std::vector<PatchPairDistanceBounds> expandedBounds;
};

static Output
run(std::vector<SurfacePatchPair> const& pairs,
    std::vector<PatchPairDistanceBounds> const& records,
    int capacity,
    int maxSplits = std::numeric_limits<int>::max(),
    PatchPairQueueState state = {},
    Scalar tolerance = 0) {
    int count = static_cast<int>(pairs.size());
    require(count == int(records.size()) && capacity >= count, "Invalid queue test input");
    auto sentinelPair = pair(-100);
    auto sentinelBounds = bounds(-100, -99, -98);
    std::vector<SurfacePatchPair> first(capacity + 2, sentinelPair);
    std::vector<SurfacePatchPair> second = first;
    std::vector<PatchPairDistanceBounds> firstBounds(capacity + 2, sentinelBounds);
    std::vector<PatchPairDistanceBounds> secondBounds = firstBounds;
    std::copy(pairs.begin(), pairs.end(), first.begin() + 1);
    std::copy(records.begin(), records.end(), firstBounds.begin() + 1);
    auto original = first;
    gpu::Stream stream(gpu::Stream::Flags::NonBlocking);
    gpu::Buffer<SurfacePatchPair> input(first.size());
    gpu::Buffer<SurfacePatchPair> sorted(second.size());
    gpu::Buffer<PatchPairDistanceBounds> inputBounds(firstBounds.size());
    gpu::Buffer<PatchPairDistanceBounds> sortedBounds(secondBounds.size());
    gpu::Buffer<PatchPairQueueState> deviceState(1);
    size_t bytes = patchPairQueueStorageBytes(count);
    gpu::Buffer<std::byte> scratch(std::max(size_t{1}, bytes));
    CHECK_CUDA(cudaMemcpyAsync(
        input.data(), first.data(), first.size() * sizeof(SurfacePatchPair), cudaMemcpyHostToDevice, stream.get()));
    CHECK_CUDA(cudaMemcpyAsync(
        sorted.data(), second.data(), second.size() * sizeof(SurfacePatchPair), cudaMemcpyHostToDevice, stream.get()));
    CHECK_CUDA(cudaMemcpyAsync(
        inputBounds.data(),
        firstBounds.data(),
        firstBounds.size() * sizeof(PatchPairDistanceBounds),
        cudaMemcpyHostToDevice,
        stream.get()));
    CHECK_CUDA(cudaMemcpyAsync(
        sortedBounds.data(),
        secondBounds.data(),
        secondBounds.size() * sizeof(PatchPairDistanceBounds),
        cudaMemcpyHostToDevice,
        stream.get()));
    CHECK_CUDA(cudaMemcpyAsync(deviceState.data(), &state, sizeof(state), cudaMemcpyHostToDevice, stream.get()));
    preparePatchPairQueue(
        count,
        capacity,
        input.data() + 1,
        inputBounds.data() + 1,
        sorted.data() + 1,
        sortedBounds.data() + 1,
        deviceState.data(),
        scratch.data(),
        bytes,
        maxSplits,
        stream.get(),
        tolerance);
    expandPatchPairQueue(
        count,
        sorted.data() + 1,
        sortedBounds.data() + 1,
        input.data() + 1,
        inputBounds.data() + 1,
        deviceState.data(),
        stream.get());
    CHECK_CUDA(cudaMemcpyAsync(&state, deviceState.data(), sizeof(state), cudaMemcpyDeviceToHost, stream.get()));
    CHECK_CUDA(cudaMemcpyAsync(
        first.data(), input.data(), first.size() * sizeof(SurfacePatchPair), cudaMemcpyDeviceToHost, stream.get()));
    CHECK_CUDA(cudaMemcpyAsync(
        second.data(), sorted.data(), second.size() * sizeof(SurfacePatchPair), cudaMemcpyDeviceToHost, stream.get()));
    CHECK_CUDA(cudaMemcpyAsync(
        firstBounds.data(),
        inputBounds.data(),
        firstBounds.size() * sizeof(PatchPairDistanceBounds),
        cudaMemcpyDeviceToHost,
        stream.get()));
    CHECK_CUDA(cudaMemcpyAsync(
        secondBounds.data(),
        sortedBounds.data(),
        secondBounds.size() * sizeof(PatchPairDistanceBounds),
        cudaMemcpyDeviceToHost,
        stream.get()));
    CHECK_CUDA(cudaStreamSynchronize(stream.get()));
    require(
        equal(first.front(), sentinelPair) && equal(first.back(), sentinelPair) &&
            equal(second.front(), sentinelPair) && equal(second.back(), sentinelPair),
        "Queue pair output guard overwritten");
    require(
        equal(firstBounds.front(), sentinelBounds) && equal(firstBounds.back(), sentinelBounds) &&
            equal(secondBounds.front(), sentinelBounds) && equal(secondBounds.back(), sentinelBounds),
        "Queue bounds output guard overwritten");
    for (int i = state.activeCount; i < capacity; ++i) {
        require(
            equal(second[i + 1], sentinelPair) && equal(secondBounds[i + 1], sentinelBounds),
            "Compaction wrote an unused output slot");
    }
    for (int i = state.nextCount; i < capacity; ++i) {
        require(equal(first[i + 1], original[i + 1]), "Expansion wrote past the valid output prefix");
    }
    return {
        state,
        {second.begin() + 1, second.begin() + 1 + state.activeCount},
        {secondBounds.begin() + 1, secondBounds.begin() + 1 + state.activeCount},
        {first.begin() + 1, first.begin() + 1 + state.nextCount},
        {firstBounds.begin() + 1, firstBounds.begin() + 1 + state.nextCount}
    };
}

static Scalar area(SurfacePatchDomain const& d) {
    return (d.bary1.x - d.bary0.x) * (d.bary2.y - d.bary0.y) - (d.bary1.y - d.bary0.y) * (d.bary2.x - d.bary0.x);
}

static bool refinable(SurfacePatchPair const& p) {
    return p.a.depth < maxSurfacePatchSubdivisionDepth || p.b.depth < maxSurfacePatchSubdivisionDepth;
}

static void schedulingTest(int count, int capacity, int budget, bool prune, bool stalled = false) {
    std::vector<SurfacePatchPair> pairs;
    std::vector<PatchPairDistanceBounds> records;
    for (int i = 0; i < count; ++i) {
        pairs.push_back(pair(i));
        Scalar lower = prune ? (i * 37) % 17 : 1;
        records.push_back(bounds(i, lower, std::max(Scalar(10.0) + i % 7, lower + 1)));
        if (stalled && i % 9 == 0) {
            pairs.back() = {
                domain(2 * i, maxSurfacePatchSubdivisionDepth), domain(2 * i + 1, maxSurfacePatchSubdivisionDepth)
            };
        }
    }
    if (count > 0) {
        records[0].lowerBound = -Scalar(0.0);
    }
    auto output = run(pairs, records, capacity, budget);
    auto const& state = output.state;
    std::vector<int> expected;
    for (int i = 0; i < count; ++i) {
        if (records[i].lowerBound < 10) {
            expected.push_back(i);
        }
    }
    std::stable_sort(expected.begin(), expected.end(), [&](int a, int b) {
        if (refinable(pairs[a]) != refinable(pairs[b])) {
            return refinable(pairs[a]);
        }
        return records[a].lowerBound < records[b].lowerBound;
    });
    int active = static_cast<int>(expected.size());
    int splittable = 0;
    Scalar lower = 10;
    for (int index : expected) {
        splittable += refinable(pairs[index]);
        lower = std::min(lower, records[index].lowerBound);
    }
    int selected = std::min({splittable, (capacity - active) / 3, budget});
    if (state.activeCount != active || state.refinableCount != splittable ||
        state.stalledCount != active - splittable || state.invalidCount != 0) {
        std::cerr << "count=" << count << " capacity=" << capacity << " budget=" << budget << " actual=("
                  << state.activeCount << ',' << state.refinableCount << ',' << state.stalledCount << ','
                  << state.invalidCount << ") expected=(" << active << ',' << splittable << ',' << active - splittable
                  << ",0) upper=" << state.best.distance << '\n';
    }
    require(
        state.activeCount == active && state.refinableCount == splittable &&
            state.stalledCount == active - splittable && state.invalidCount == 0,
        "Incorrect queue counters");
    require(
        state.best.distance == 10 && state.best.triangleA == 0 && state.lowerBound == lower,
        "Incorrect CUB bound reduction");
    require(
        state.splitCount == selected && state.nextCount == active + 3 * selected && state.nextCount <= capacity,
        "Subdivision quota exceeded capacity or lost a task");
    require(
        state.status == (selected > 0 ? PatchPairQueueStatus::Ready
                                      : ((capacity - active) / 3 == 0 ? PatchPairQueueStatus::CapacityLimit
                                                                      : PatchPairQueueStatus::SplitBudgetLimit)),
        "Incorrect queue budget status");
    for (int i = 0; i < active; ++i) {
        int old = expected[i];
        require(
            equal(output.sortedPairs[i], pairs[old]) && equal(output.sortedBounds[i], records[old]),
            "CUB sort detached metadata or changed equal-key order");
        if (i < selected) {
            bool splitA = records[old].deviationA > records[old].deviationB;
            if (pairs[old].a.depth == maxSurfacePatchSubdivisionDepth) {
                splitA = false;
            }
            if (pairs[old].b.depth == maxSurfacePatchSubdivisionDepth) {
                splitA = true;
            }
            auto const& parent = splitA ? pairs[old].a : pairs[old].b;
            for (int child = 0; child < 4; ++child) {
                auto const& p = output.expandedPairs[4 * i + child];
                auto const& b = output.expandedBounds[4 * i + child];
                auto const& d = splitA ? p.a : p.b;
                require(
                    equal(splitA ? p.b : p.a, splitA ? pairs[old].b : pairs[old].a),
                    "Expansion changed the opposite side");
                require(
                    d.depth == parent.depth + 1 && d.baseTriangleIndex == parent.baseTriangleIndex &&
                        area(d) == area(parent) / 4,
                    "Expansion lost a selected region");
                require(
                    b.status == PatchPairBoundsStatus::NeedsEvaluation && b.lowerBound == records[old].lowerBound &&
                        std::isinf(b.upperBound),
                    "Child did not retain its parent's lower bound or inherited an infeasible upper witness");
            }
        }
        else {
            int destination = i + 3 * selected;
            require(
                equal(output.expandedPairs[destination], pairs[old]) &&
                    equal(output.expandedBounds[destination], records[old]),
                "Deferred task or its bounds were lost");
        }
    }
}

static void limitAndIncumbentTest() {
    auto stalled = pair(0);
    stalled.a.depth = maxSurfacePatchSubdivisionDepth;
    stalled.b.depth = maxSurfacePatchSubdivisionDepth;
    auto output = run({stalled, pair(1)}, {bounds(0, Scalar(0.25)), bounds(1, 1)}, 5);
    require(
        output.state.lowerBound == Scalar(0.25) && output.sortedBounds.front().lowerBound == 1,
        "Stalled region was omitted from the global lower bound");
    auto precision = run({stalled}, {bounds(0)}, 10);
    require(
        precision.state.status == PatchPairQueueStatus::PrecisionLimit && precision.state.nextCount == 1,
        "Precision-limited region was discarded or reported as converged");
    auto collapsed = pair(0);
    collapsed.a.bary1 = collapsed.a.bary2 = {0, 0};
    collapsed.b.bary1 = collapsed.b.bary2 = {0, 0};
    require(
        run({collapsed}, {bounds(0)}, 10).state.status == PatchPairQueueStatus::PrecisionLimit,
        "Collapsed domains were refined");
    auto winner = run({pair(0), pair(1)}, {bounds(0, 2, 2), bounds(1, 0, 3)}, 2);
    require(
        winner.state.best.triangleA == 0 && winner.state.best.distance == 2 && winner.state.activeCount == 1 &&
            winner.sortedPairs[0].a.baseTriangleIndex == 2,
        "Pruning discarded the best feasible point");
    auto empty = run({pair(1)}, {bounds(1, 2, 3)}, 1, 100, winner.state);
    require(
        empty.state.status == PatchPairQueueStatus::Empty && empty.state.best.distance == 2 &&
            empty.state.lowerBound == 2 && empty.state.best.triangleA == 0 && empty.expandedPairs.empty(),
        "Empty queue lost the incumbent solution");
    auto zero = run({}, {}, 0, 0, empty.state);
    require(
        zero.state.status == PatchPairQueueStatus::Empty && zero.state.lowerBound == 2 && zero.state.activeCount == 0,
        "Zero-input queue failed to preserve the previous solution");
}

static void backlogTest() {
    GlobalDistanceTaskBacklog backlog;
    GlobalDistanceTask tasks[] = {{pair(0), bounds(0, 5)}, {pair(1), bounds(1, 2)}};
    constexpr uint64_t offset = uint64_t{1} << 34;
    backlog.savePage(offset, offset + 7, 3);
    backlog.save(tasks);
    require(
        backlog.pairCount() == 9 && !backlog.front().isPage() && backlog.front().lowerBound == 2,
        "Saved tasks did not retain their minimum lower bound");
    backlog.pop();
    require(backlog.pairCount() == 7 && backlog.front().pageBegin == offset, "Page lost its 64-bit offset");

    // Reuse the same slots for both forms of pending work.
    backlog.savePage(0, 4, 1);
    require(backlog.front().records.empty() && backlog.pairCount() == 11, "Reused page retained old tasks");
    backlog.clear();
    require(backlog.empty() && backlog.pairCount() == 0, "Backlog leaked coverage across queries");
    backlog.save(tasks);
    require(
        !backlog.front().isPage() && backlog.front().size() == 2 && equal(backlog.front().records[1].pair, pair(1)),
        "Spill inherited an obsolete page range");
    backlog.pop();
    require(backlog.empty() && backlog.pairCount() == 0, "Popping the final batch left pending tasks");
}

static void invalidTest() {
    auto bad = bounds(0);
    bad.status = PatchPairBoundsStatus::InvalidInput;
    auto allInvalid = run({pair(0)}, {bad}, 10);
    require(
        allInvalid.state.status == PatchPairQueueStatus::InvalidBounds && std::isinf(allInvalid.state.best.distance) &&
            allInvalid.state.lowerBound == 0 && allInvalid.state.activeCount == 1,
        "CUB's reduction sentinel became a false feasible solution");
    std::vector<SurfacePatchPair> pairs;
    std::vector<PatchPairDistanceBounds> records;
    for (int i = 0; i < 5; ++i) {
        pairs.push_back(pair(i));
        records.push_back(bounds(i));
    }
    records[0].status = PatchPairBoundsStatus::NeedsEvaluation;
    records[1].status = PatchPairBoundsStatus::NumericalFailure;
    records[2].lowerBound = std::numeric_limits<Scalar>::quiet_NaN();
    records[3].deviationA = -1;
    records[4] = bounds(4, 0, 0);
    auto invalid = run(pairs, records, 20);
    require(
        invalid.state.status == PatchPairQueueStatus::InvalidBounds && invalid.state.best.distance == 0 &&
            invalid.state.invalidCount == 4 && invalid.state.activeCount == 4 && invalid.state.splitCount == 0 &&
            invalid.state.lowerBound == 0,
        "Invalid records were pruned or a zero gap hid an error");
    PatchPairQueueState invalidIncumbent;
    invalidIncumbent.best.distance = std::numeric_limits<Scalar>::quiet_NaN();
    auto incumbent = run({pair(0)}, {bounds(0)}, 10, 10, invalidIncumbent);
    require(
        incumbent.state.status == PatchPairQueueStatus::InvalidIncumbent && incumbent.state.splitCount == 0,
        "Invalid prior incumbent was accepted");
}

static void toleranceRetirementTest() {
    Scalar tolerance = std::nextafter(Scalar(.75), std::numeric_limits<Scalar>::infinity());
    auto all = run({pair(0), pair(1)}, {bounds(0, Scalar(9.25), 10), bounds(1, Scalar(9.5), 10)}, 2, 0, {}, tolerance);
    require(
        all.state.activeCount == 0 && all.state.toleranceRetiredCount == 2 &&
            all.state.retiredLowerBound == Scalar(9.25) && all.state.lowerBound == Scalar(9.25) &&
            all.state.best.distance == 10,
        "All-retired queue lost its true lower envelope");
    auto partial =
        run({pair(0), pair(1)}, {bounds(0, Scalar(8.5), 10), bounds(1, Scalar(9.5), 10)}, 5, 1, {}, Scalar(.75));
    require(
        partial.state.activeCount == 1 && partial.state.toleranceRetiredCount == 1 &&
            partial.state.lowerBound == Scalar(8.5) && partial.state.retiredLowerBound == Scalar(9.5),
        "Partially retired queue lost an envelope");
    auto later = run({pair(2)}, {bounds(2, Scalar(9.4), Scalar(9.5))}, 1, 0, all.state, Scalar(.75));
    Scalar finished = std::min(all.state.retiredLowerBound, later.state.retiredLowerBound);
    require(
        later.state.activeCount == 0 && later.state.best.distance == Scalar(9.5) && finished == Scalar(9.25) &&
            later.state.best.distance - finished <= Scalar(.75),
        "A later incumbent invalidated retired coverage");
    auto boundary = run({pair(0)}, {bounds(0, Scalar(9.25), 10)}, 1, 0, {}, Scalar(.75));
    require(
        boundary.state.activeCount == 1 && boundary.state.toleranceRetiredCount == 0,
        "Exact-tau retirement disagreed with the host nextafter gap check");
    auto oneUlpInside =
        run({pair(0)}, {bounds(0, std::nextafter(Scalar(9.25), Scalar(10)), 10)}, 1, 0, {}, Scalar(.75));
    auto oneUlpOutside =
        run({pair(0)}, {bounds(0, std::nextafter(Scalar(9.25), Scalar(0)), 10)}, 1, 0, {}, Scalar(.75));
    require(
        oneUlpInside.state.activeCount == 0 && oneUlpOutside.state.activeCount == 1,
        "Tolerance retirement mishandled neighboring lower-bound ULPs");
    auto exact = run({pair(0), pair(1)}, {bounds(0, Scalar(9.25), 10), bounds(1, Scalar(9.5), 10)}, 2, 0, {}, 0);
    require(
        exact.state.activeCount == 2 && exact.state.toleranceRetiredCount == 0 &&
            std::isinf(exact.state.retiredLowerBound),
        "Zero tolerance changed legacy scheduling");
    auto precision = bounds(1, Scalar(9.5), 10);
    precision.status = PatchPairBoundsStatus::PrecisionLimit;
    auto invalid = bounds(2, Scalar(9.5), 10);
    invalid.status = PatchPairBoundsStatus::InvalidInput;
    auto errors = run({pair(0), pair(1), pair(2)}, {bounds(0, Scalar(9.5), 10), precision, invalid}, 3, 0, {}, 100);
    require(
        errors.state.activeCount == 2 && errors.state.precisionCount == 1 && errors.state.invalidCount == 1 &&
            errors.state.toleranceRetiredCount == 1 && errors.state.status == PatchPairQueueStatus::InvalidBounds,
        "Tolerance retirement discarded a precision or invalid region");
    std::vector<SurfacePatchPair> pairs;
    std::vector<PatchPairDistanceBounds> records;
    for (int i = 0; i < 137; ++i) {
        pairs.push_back(pair(i));
        records.push_back(bounds(i, Scalar(9.25), 10));
    }
    auto many = run(pairs, records, 137, 0, {}, tolerance);
    require(
        many.state.activeCount == 0 && many.state.toleranceRetiredCount == 137 &&
            many.state.retiredLowerBound == Scalar(9.25),
        "Multi-block retirement reduction failed");
}

static void argumentTest() {
    require(patchPairQueueStorageBytes(0) == 0, "Empty queue needs temporary storage");
    bool caught = false;
    try {
        patchPairQueueStorageBytes(-1);
    }
    catch (std::invalid_argument const&) {
        caught = true;
    }
    require(caught, "Negative queue storage count was accepted");
    gpu::Buffer<SurfacePatchPair> pairs(2);
    gpu::Buffer<PatchPairDistanceBounds> records(2);
    gpu::Buffer<PatchPairQueueState> state(1);
    gpu::Buffer<std::byte> scratch(patchPairQueueStorageBytes(1));
    for (int test = 0; test < 3; ++test) {
        caught = false;
        try {
            preparePatchPairQueue(
                1,
                test == 0 ? 0 : 1,
                pairs.data(),
                records.data(),
                pairs.data() + 1,
                records.data() + 1,
                state.data(),
                scratch.data(),
                test == 2 ? 0 : patchPairQueueStorageBytes(1),
                test == 1 ? -1 : 1);
        }
        catch (std::invalid_argument const&) {
            caught = true;
        }
        require(caught, "Invalid capacity, budget or temporary storage was accepted");
    }
}

int main() {
    try {
        backlogTest();
        int devices = 0;
        if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
            return 77;
        }
        argumentTest();
        toleranceRetirementTest();
        for (int extra = 0; extra <= 6; ++extra) {
            schedulingTest(137, 137 + extra, 1000, false);
        }
        schedulingTest(137, 548, 0, false);
        schedulingTest(137, 548, 7, false);
        schedulingTest(137, 137, 1000, true, true);
        schedulingTest(4097, 16388, 31, true, true);
        limitAndIncumbentTest();
        invalidTest();
        std::cout
            << "GPU pair queue: CUB ordering, compaction, capacity, coverage, incumbents and error states passed\n";
        return 0;
    }
    catch (std::exception const& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
