#include "GlobalDistanceSearch.cuh"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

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

static bool consistent(Scalar lower, Scalar upper) {
    return std::isfinite(lower) && lower >= 0 && std::isfinite(upper) && lower <= upper;
}

// A region above the incumbent can be pruned outright. Otherwise round
// the gap up so a downward-rounded subtraction cannot certify convergence.
static bool withinTolerance(Scalar lower, Scalar upper, Scalar tolerance) {
    return lower >= upper || std::nextafter(upper - lower, std::numeric_limits<Scalar>::infinity()) <= tolerance;
}

Result GlobalDistanceSearch::run() {
    m_workspace.m_backlog.clear();
    m_workspace.m_timer.tick(m_stream);
    try {
        m_result.status = search();
        publishWitness();
        m_result.globalGpuTimeMs = m_workspace.m_timer.tock(m_stream) * 1000;
        return m_result;
    }
    catch (...) {
        // Drain outstanding writes to pinned storage before the workspace can be reused.
        LOG_CUDA(cudaStreamSynchronize(m_stream));
        throw;
    }
}

DistanceStatus GlobalDistanceSearch::search() {
    if (auto status = initializeGeometry()) {
        return *status;
    }
    initializeUpperBound();
    if (auto status = checkQueue()) {
        return *status;
    }
    if (m_result.closest.distance == 0) {
        if (m_options.candidates) {
            m_result.localCoverageVerified = true;
            m_result.certifiedExcludedPairCount = uint64_t(m_modelA.triangleCount) * m_modelB.triangleCount;
        }
        return DistanceStatus::Converged;
    }

    enumerateInitialPairs();
    if (!consistent(m_result.lowerBound, m_result.closest.distance)) {
        return DistanceStatus::NumericalFailure;
    }
    if (withinTolerance(m_result.lowerBound, m_result.closest.distance, m_result.distanceTolerance)) {
        return DistanceStatus::Converged;
    }
    if (m_result.initialPairCount == 0) {
        return DistanceStatus::NumericalFailure;
    }

    // Enumeration may choose a larger capacity. The prefix scan is complete,
    // so scratch storage can now grow without invalidating in-flight work.
    m_workspace.m_scratch.reserve(patchPairQueueStorageBytes(m_result.queueCapacity));
    m_workspace.reserveQueues(m_result.queueCapacity);
    if (m_result.initialPairCount > uint64_t(m_result.queueCapacity)) {
        if (auto status = screenInitialPages()) {
            return *status;
        }
    }
    return refineRegions();
}

// Reduce, compact and sort in one stream. Seed selection, page screening
// and refinement all consume the same synchronized feedback.
void GlobalDistanceSearch::prepareQueue(int count, int capacity, int maxSplits, Scalar tolerance) {
    auto& w = m_workspace;
    preparePatchPairQueue(
        count,
        capacity,
        w.m_input.pairs.data(),
        w.m_input.bounds.data(),
        w.m_sorted.pairs.data(),
        w.m_sorted.bounds.data(),
        w.m_queueState.data(),
        w.m_scratch.data(),
        w.m_scratch.size(),
        maxSplits,
        m_stream,
        tolerance);
    auto& state = m_feedback.state;
    CHECK_CUDA(cudaMemcpyAsync(&state, w.m_queueState.data(), sizeof(state), cudaMemcpyDeviceToHost, m_stream));
    CHECK_CUDA(cudaStreamSynchronize(m_stream));

    m_result.closest = state.best;
    m_result.invalidCount = state.invalidCount;
    m_result.precisionCount = state.precisionCount;
}

std::optional<DistanceStatus> GlobalDistanceSearch::checkQueue() {
    auto const& state = m_feedback.state;
    if (state.invalidCount > 0 || state.status == PatchPairQueueStatus::InvalidIncumbent ||
        state.status == PatchPairQueueStatus::InvalidBounds) {
        return DistanceStatus::NumericalFailure;
    }
    if (state.precisionCount > 0) {
        if (certifyFromFeasibleUpper()) {
            return DistanceStatus::Converged;
        }
        if (!consistent(m_result.lowerBound, m_result.closest.distance)) {
            m_result.lowerBound = 0;
        }
        return DistanceStatus::PrecisionLimit;
    }
    if (!consistent(m_result.lowerBound, m_result.closest.distance)) {
        return DistanceStatus::NumericalFailure;
    }
    return std::nullopt;
}

void GlobalDistanceSearch::updateGlobalInterval() {
    // Never omit coverage from ungenerated pages, host batches or retired regions.
    auto const& backlog = m_workspace.m_backlog;
    auto remaining = m_result.initialPairCount - m_nextInitialPair;
    Scalar lower = std::min(m_retiredLowerBound, m_currentLowerBound);
    if (remaining > 0) {
        lower = std::min(lower, m_initialLowerBound);
    }
    if (!backlog.empty()) {
        lower = std::min(lower, backlog.front().lowerBound);
    }
    lower = std::min(lower, m_result.closest.distance);
    m_result.lowerBound = std::max(m_result.lowerBound, lower);
    m_result.pendingPairCount = remaining + backlog.pairCount();
    m_result.activePairCount = m_result.pendingPairCount + m_currentCount;
}

void GlobalDistanceSearch::updateResidentBounds() {
    auto const& state = m_feedback.state;
    m_retiredLowerBound = std::min(m_retiredLowerBound, state.retiredLowerBound);
    m_currentLowerBound = state.lowerBound;
    m_currentCount = state.activeCount;
    updateGlobalInterval();
}

void GlobalDistanceSearch::clearResidentQueue() {
    m_currentCount = 0;
    m_currentLowerBound = std::numeric_limits<Scalar>::infinity();
}

void GlobalDistanceSearch::loadInitialPage() {
    uint64_t remaining = m_result.initialPairCount - m_nextInitialPair;
    m_currentCount = static_cast<int>(std::min<uint64_t>(m_result.queueCapacity, remaining));
    m_currentLowerBound = m_initialLowerBound;
    emitInitialPage(m_nextInitialPair, m_nextInitialPair + m_currentCount, m_initialLowerBound);
    m_nextInitialPair += m_currentCount;
    ++m_result.initialBatchCount;
}

// Inspect every page without subdivision so a poor first page cannot exhaust
// the iteration budget before a better witness is found on a later page.
std::optional<DistanceStatus> GlobalDistanceSearch::screenInitialPages() {
    int capacity = m_result.queueCapacity;
    while (m_nextInitialPair < m_result.initialPairCount) {
        updateGlobalInterval();
        if (withinTolerance(m_result.lowerBound, m_result.closest.distance, m_result.distanceTolerance)) {
            return DistanceStatus::Converged;
        }

        uint64_t begin = m_nextInitialPair;
        loadInitialPage();
        evaluateCurrentRegions(0, true);
        prepareQueue(m_currentCount, capacity);
        updateResidentBounds();
        if (auto status = checkQueue()) {
            return status;
        }

        // Cache at most one queue of survivors. Larger pages can be
        // regenerated later using their original range in the frozen scan.
        if (withinTolerance(m_currentLowerBound, m_result.closest.distance, m_result.distanceTolerance)) {
            m_retiredLowerBound = std::min(m_retiredLowerBound, m_currentLowerBound);
        }
        else if (m_result.cachedInitialPairCount + m_currentCount <= uint64_t(capacity)) {
            auto* records = downloadSortedRecords(0, m_currentCount);
            for (int i = 0; i < m_currentCount; ++i) {
                records[i].bounds.status = PatchPairBoundsStatus::NeedsEvaluation;
                records[i].bounds.upperBound = std::numeric_limits<Scalar>::infinity();
            }
            m_workspace.m_backlog.save({records, size_t(m_currentCount)});
            m_result.cachedInitialPairCount += m_currentCount;
        }
        else {
            m_workspace.m_backlog.savePage(begin, m_nextInitialPair, m_currentLowerBound);
        }
        clearResidentQueue();
    }
    return std::nullopt;
}

void GlobalDistanceSearch::loadPendingBatch() {
    auto& backlog = m_workspace.m_backlog;
    auto const& batch = backlog.front();
    if (withinTolerance(batch.lowerBound, m_result.closest.distance, m_result.distanceTolerance)) {
        m_retiredLowerBound = std::min(m_retiredLowerBound, batch.lowerBound);
    }
    else {
        m_currentCount = static_cast<int>(batch.size());
        m_currentLowerBound = batch.lowerBound;
        if (batch.isPage()) {
            emitInitialPage(batch.pageBegin, batch.pageEnd, batch.lowerBound);
            ++m_result.replayedBatchCount;
        }
        else {
            std::memcpy(
                m_workspace.m_hostRecords.data(),
                batch.records.data(),
                batch.records.size() * sizeof(GlobalDistanceTask));
            uploadPendingRecords(m_currentCount);
        }
    }
    backlog.pop();
}

DistanceStatus GlobalDistanceSearch::refineRegions() {
    auto const& state = m_feedback.state;
    for (;;) {
        updateGlobalInterval();
        if (!consistent(m_result.lowerBound, m_result.closest.distance)) {
            return DistanceStatus::NumericalFailure;
        }
        if (withinTolerance(m_result.lowerBound, m_result.closest.distance, m_result.distanceTolerance)) {
            return DistanceStatus::Converged;
        }

        if (m_currentCount == 0) {
            if (!m_workspace.m_backlog.empty()) {
                loadPendingBatch();
                if (m_currentCount == 0) {
                    continue; // The best saved batch was retired by the current upper bound.
                }
            }
            else if (m_nextInitialPair < m_result.initialPairCount) {
                loadInitialPage();
            }
            else {
                return DistanceStatus::NumericalFailure;
            }
            evaluateCurrentRegions(m_options.fwIterations);
        }

        prepareQueue(
            m_currentCount, m_result.queueCapacity, m_options.maxSplitsPerIteration, m_result.distanceTolerance);
        updateResidentBounds();
        if (auto status = checkQueue()) {
            return *status;
        }
        if (withinTolerance(m_result.lowerBound, state.best.distance, m_result.distanceTolerance)) {
            return DistanceStatus::Converged;
        }
        if (withinTolerance(m_currentLowerBound, state.best.distance, m_result.distanceTolerance)) {
            m_retiredLowerBound = std::min(m_retiredLowerBound, m_currentLowerBound);
            clearResidentQueue();
            continue;
        }

        // A valid but unsplittable region can still meet tolerance. Only
        // enforce the budgets after testing the newly tightened interval.
        if (state.status == PatchPairQueueStatus::PrecisionLimit) {
            return DistanceStatus::PrecisionLimit;
        }
        if (m_options.maxSplitsPerIteration == 0) {
            return DistanceStatus::SplitBudgetLimit;
        }
        if (m_result.iterations >= m_options.maxIterations) {
            return DistanceStatus::IterationLimit;
        }
        if (state.status == PatchPairQueueStatus::CapacityLimit) {
            if (!handleCapacityLimit()) {
                return DistanceStatus::PrecisionLimit;
            }
            continue;
        }
        if (state.status == PatchPairQueueStatus::SplitBudgetLimit) {
            return DistanceStatus::SplitBudgetLimit;
        }

        auto& w = m_workspace;
        expandPatchPairQueue(
            state.inputCount,
            w.m_sorted.pairs.data(),
            w.m_sorted.bounds.data(),
            w.m_input.pairs.data(),
            w.m_input.bounds.data(),
            w.m_queueState.data(),
            m_stream);
        m_currentCount = state.nextCount;
        evaluateCurrentRegions(m_options.fwIterations);
        ++m_result.iterations;
    }
}

void GlobalDistanceSearch::evaluateCurrentRegions(int budget, bool cachedRoot) {
    auto& w = m_workspace;
    auto* pairs = w.m_input.pairs.data();
    auto* bounds = w.m_input.bounds.data();
    m_result.peakResidentPairCount = std::max(m_result.peakResidentPairCount, m_currentCount);

    // Cached chords apply only to initial root domains. Subdivided regions
    // need their own surface evaluations, while deferred bounds stay valid.
    if (cachedRoot && m_options.candidates) {
        evaluateCachedPatchPairBounds(
            m_currentCount, pairs, w.m_geometryA.data(), w.m_geometryB.data(), bounds, m_stream);
    }
    else {
        evaluatePatchPairDistanceBounds(
            m_currentCount, pairs, m_modelA, m_modelB, bounds, budget, m_stream, true, m_result.closest.distance);
    }
}

void GlobalDistanceSearch::spillRecords(GlobalDistanceTask const* records, int count) {
    // Even a single four-way split can require several batches at tiny capacities.
    m_result.spilledPairCount += count;
    while (count > 0) {
        int length = std::min(count, m_result.queueCapacity);
        m_workspace.m_backlog.save({records, size_t(length)});
        records += length;
        count -= length;
    }
}

GlobalDistanceTask* GlobalDistanceSearch::downloadSortedRecords(int begin, int count) {
    auto& w = m_workspace;
    w.reserveTransfers(m_result.queueCapacity);
    auto* packed = w.m_deviceRecords.data();
    packQueueKernel<<<divUp(count, 128), 128, 0, m_stream>>>(
        count, w.m_sorted.pairs.data() + begin, w.m_sorted.bounds.data() + begin, packed);
    w.m_hostRecords.copyFromDeviceAsync({packed, size_t(count)}, m_stream);
    CHECK_CUDA(cudaStreamSynchronize(m_stream));
    return w.m_hostRecords.data();
}

void GlobalDistanceSearch::uploadPendingRecords(int count) {
    auto& w = m_workspace;
    auto* packed = w.m_deviceRecords.data();
    w.m_hostRecords.copyToDeviceAsync({packed, size_t(count)}, m_stream);
    unpackQueueKernel<<<divUp(count, 128), 128, 0, m_stream>>>(
        count, packed, w.m_input.pairs.data(), w.m_input.bounds.data());
}

bool GlobalDistanceSearch::handleCapacityLimit() {
    auto& w = m_workspace;
    auto const& sorted = w.m_sorted;
    if (m_result.queueCapacity >= 4) {
        // Retain the best prefix and leave space for at least one four-way split.
        int keep = std::min(m_result.queueCapacity - 3, std::max(1, m_currentCount / 2));
        int spill = m_currentCount - keep;
        spillRecords(downloadSortedRecords(keep, spill), spill);
        CHECK_CUDA(cudaMemcpyAsync(
            w.m_input.pairs.data(),
            sorted.pairs.data(),
            size_t(keep) * sizeof(SurfacePatchPair),
            cudaMemcpyDeviceToDevice,
            m_stream));
        CHECK_CUDA(cudaMemcpyAsync(
            w.m_input.bounds.data(),
            sorted.bounds.data(),
            size_t(keep) * sizeof(PatchPairDistanceBounds),
            cudaMemcpyDeviceToDevice,
            m_stream));
        m_currentCount = keep;
        return true;
    }

    // Capacities 1..3 need a scratch split. Keep one child resident and
    // preserve its siblings with the parent's lower bound in the backlog.
    auto* records = downloadSortedRecords(0, m_currentCount);
    spillRecords(records + 1, m_currentCount - 1);
    m_currentLowerBound = records[0].bounds.lowerBound;
    m_currentCount = 1;

    auto* metrics = w.m_splitMetrics.data();
    auto* children = w.m_splitChildren.data();
    auto* decision = w.m_splitDecision.data();
    splitMetricsKernel<<<1, 1, 0, m_stream>>>(sorted.bounds.data(), m_result.closest.distance, metrics);
    subdivideSurfacePatchPairs(1, sorted.pairs.data(), metrics, children, decision, m_stream);
    CHECK_CUDA(
        cudaMemcpyAsync(m_feedback.children, children, sizeof(m_feedback.children), cudaMemcpyDeviceToHost, m_stream));
    CHECK_CUDA(
        cudaMemcpyAsync(&m_feedback.decision, decision, sizeof(m_feedback.decision), cudaMemcpyDeviceToHost, m_stream));
    CHECK_CUDA(cudaStreamSynchronize(m_stream));
    if (m_feedback.decision.childCount != 4) {
        return false;
    }

    PatchPairDistanceBounds pending{};
    pending.lowerBound = m_currentLowerBound;
    pending.upperBound = std::numeric_limits<Scalar>::infinity();
    pending.status = PatchPairBoundsStatus::NeedsEvaluation;
    for (int i = 0; i < 4; ++i) {
        records[i] = {m_feedback.children[i], pending};
    }
    spillRecords(records + 1, 3);
    uploadPendingRecords(1);
    ++m_result.iterations;
    evaluateCurrentRegions(m_options.fwIterations);
    return true;
}

SurfaceDistanceWitness const& GlobalDistanceSearch::checkWitness() {
    auto* device = m_workspace.m_checkedWitness.data();
    auto& checked = m_feedback.checkedWitness;
    reevaluateSurfaceDistanceWitness(m_result.closest, m_modelA, m_modelB, device, m_stream);
    CHECK_CUDA(cudaMemcpyAsync(&checked, device, sizeof(checked), cudaMemcpyDeviceToHost, m_stream));
    CHECK_CUDA(cudaStreamSynchronize(m_stream));
    return checked;
}

bool GlobalDistanceSearch::certifyFromFeasibleUpper() {
    // A feasible [0,U] within tolerance covers the model even if a regional
    // lower bound is uncertain. Check both the proposed and reevaluated U.
    auto sufficient = [&](Scalar upper) {
        return consistent(0, upper) && withinTolerance(0, upper, m_result.distanceTolerance);
    };
    if (!sufficient(m_result.closest.distance)) {
        return false;
    }
    auto const& checked = checkWitness();
    if (!sufficient(checked.distance)) {
        return false;
    }

    m_result.closest = checked;
    m_result.lowerBound = 0;
    m_result.activePairCount = 0;
    m_result.pendingPairCount = 0;
    if (m_options.candidates) {
        m_result.localCoverageVerified = true;
        if (checked.distance == 0) {
            m_result.certifiedExcludedPairCount =
                uint64_t(m_modelA.triangleCount) * m_modelB.triangleCount - m_result.initialPairCount;
        }
    }
    return true;
}

void GlobalDistanceSearch::publishWitness() {
    // Even a budget-limited search publishes its best feasible Cartesian points.
    if (!std::isfinite(m_result.closest.distance)) {
        if (m_result.status == DistanceStatus::Converged) {
            m_result.status = DistanceStatus::NumericalFailure;
        }
        return;
    }
    auto const& checked = checkWitness();
    if (!std::isfinite(checked.distance)) {
        m_result.status = DistanceStatus::NumericalFailure;
        return;
    }

    m_result.closest = checked;
    m_result.distanceSquared = checked.distanceSquared;
    m_result.pointA = checked.pointA;
    m_result.pointB = checked.pointB;
    m_result.upperBound = checked.distance;

    // UV reconstruction can change the last bits. Discard a contradictory
    // lower bound and recheck convergence against the published interval.
    if (m_result.lowerBound > m_result.upperBound) {
        m_result.lowerBound = 0;
    }
    if (!consistent(m_result.lowerBound, m_result.upperBound)) {
        m_result.status = DistanceStatus::NumericalFailure;
    }
    else if (m_result.status == DistanceStatus::Converged &&
             !withinTolerance(m_result.lowerBound, m_result.upperBound, m_result.distanceTolerance)) {
        m_result.status = DistanceStatus::PrecisionLimit;
    }
}
