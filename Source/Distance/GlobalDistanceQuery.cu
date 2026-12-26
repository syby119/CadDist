#include "GlobalDistanceSearch.cuh"
#include "GlobalDistanceKernels.cuh"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <memory>
#include <new>
#include <stdexcept>
#include <utility>

static bool consistent(MixResult const& result) {
    return std::isfinite(result.lowerBound) && result.lowerBound >= 0 && std::isfinite(result.closest.distance) &&
           result.lowerBound <= result.closest.distance;
}

static bool withinTolerance(MixResult const& result) {
    if (result.lowerBound == result.closest.distance) {
        return true;
    }

    // Round the gap upward so subtraction cannot turn a failed certificate into a pass.
    Scalar gap = std::nextafter(result.closest.distance - result.lowerBound, std::numeric_limits<Scalar>::infinity());
    return gap <= result.distanceTolerance;
}

static void
validateGlobalDistanceInput(ModelData const& modelA, ModelData const& modelB, GlobalDistanceOptions const& options) {
    constexpr int maxTriangles = std::numeric_limits<int>::max() / 3;
    if (modelA.triangleCount <= 0 || modelA.triangleCount > maxTriangles || modelA.surfaceCount <= 0 ||
        modelB.triangleCount <= 0 || modelB.triangleCount > maxTriangles || modelB.surfaceCount <= 0 || !modelA.uvs ||
        !modelA.triangleToSurface || !modelA.secondDerivativeBounds || !modelA.surfaces || !modelB.uvs ||
        !modelB.triangleToSurface || !modelB.secondDerivativeBounds || !modelB.surfaces ||
        !std::isfinite(options.relativeTolerance) || options.relativeTolerance < 0 || options.queueCapacity <= 0 ||
        options.maxIterations < 0 || options.maxSplitsPerIteration < 0 || options.fwIterations < 0) {
        throw std::invalid_argument("Invalid global distance query input or options");
    }

    if (bool(options.modelRootA) != bool(options.modelRootB)) {
        throw std::invalid_argument("Supply both original model BVH roots or neither");
    }

    if (auto const& view = options.candidates) {
        if (view->leafPairCount < 0 || view->leafPairCount == std::numeric_limits<int>::max() ||
            (view->leafPairCount > 0 &&
             (!view->nodeIndicesA || !view->nodeIndicesB || !view->patchLowerBoundsSquared))) {
            throw std::invalid_argument("Incomplete Mix candidate frontier");
        }
    }
}

static int firstHeapLeaf(int triangles) {
    return int(std::bit_floor(unsigned(triangles)));
}

void GlobalDistanceWorkspace::reserveInitialGroups(int groups) {
    // The trailing zero makes the final exclusive-scan offset the total pair count.
    size_t slots = size_t(groups) + 1;
    m_initialPairCountsBuffer.reallocate(std::max(m_initialPairCountsBuffer.size(), slots));
    m_initialPairOffsetsBuffer.reallocate(std::max(m_initialPairOffsetsBuffer.size(), slots));
    m_initialLowerBoundsBuffer.reallocate(std::max<size_t>(m_initialLowerBoundsBuffer.size(), groups));
}

void GlobalDistanceWorkspace::reserve(int trianglesA, int trianglesB, int queueCapacity, int localCandidates) {
    constexpr int maxTriangles = std::numeric_limits<int>::max() / 3;
    if (trianglesA <= 0 || trianglesA > maxTriangles || trianglesB <= 0 || trianglesB > maxTriangles ||
        queueCapacity <= 0 || localCandidates < 0 || localCandidates == std::numeric_limits<int>::max()) {
        throw std::invalid_argument("Invalid query workspace dimensions");
    }

    // Preserve existing capacities. Fixed-size state buffers were allocated by the constructor.
    m_patchBoxesABuffer.reallocate(std::max<size_t>(m_patchBoxesABuffer.size(), trianglesA));
    m_patchBoxesBBuffer.reallocate(std::max<size_t>(m_patchBoxesBBuffer.size(), trianglesB));

    // Each B-hierarchy leaf contains one or two consecutive base patches.
    int firstLeaf = firstHeapLeaf(trianglesB);
    m_hierarchyNodesBBuffer.reallocate(std::max<size_t>(m_hierarchyNodesBBuffer.size(), 2 * size_t(firstLeaf)));

    m_patchGeometryABuffer.reallocate(std::max<size_t>(m_patchGeometryABuffer.size(), trianglesA));
    m_patchGeometryBBuffer.reallocate(std::max<size_t>(m_patchGeometryBBuffer.size(), trianglesB));

    for (int i = 0; i < 2; ++i) {
        m_patchPairsBuffer[i].reallocate(std::max<size_t>(m_patchPairsBuffer[i].size(), queueCapacity));
        m_pairBoundsBuffer[i].reallocate(std::max<size_t>(m_pairBoundsBuffer[i].size(), queueCapacity));
    }

    m_validationCodesBuffer.reallocate(
        std::max<size_t>(m_validationCodesBuffer.size(), 2 * (size_t(trianglesA) + trianglesB)));

    reserveInitialGroups(std::max(trianglesA, localCandidates));

    // Sequential CUB operations share one allocation sized for the largest requirement.
    size_t bytes = std::max(
        initializationStorageBytes(trianglesA, trianglesB, localCandidates), patchPairQueueStorageBytes(queueCapacity));
    m_cubScratchBuffer.reallocate(std::max<size_t>(m_cubScratchBuffer.size(), bytes));

    // The four-element minimum also serves the tiny-queue subdivision fallback.
    m_deviceRecordsBuffer.reallocate(std::max<size_t>(m_deviceRecordsBuffer.size(), std::max(queueCapacity, 4)));
    m_hostRecordsBuffer.reallocate(std::max<size_t>(m_hostRecordsBuffer.size(), std::max(queueCapacity, 4)));
}

GlobalDistanceSearch::GlobalDistanceSearch(
    ModelData const& modelA,
    ModelData const& modelB,
    GlobalDistanceOptions const& options,
    cudaStream_t stream,
    GlobalDistanceWorkspace& workspace)
    : m_modelA(modelA)
    , m_modelB(modelB)
    , m_options(options)
    , m_stream(stream)
    , m_workspace(workspace)
    , m_groupCount(options.candidates ? options.candidates->leafPairCount : modelA.triangleCount)
    , m_queueCapacity(options.adaptiveQueueCapacity ? std::min(options.queueCapacity, 262144) : options.queueCapacity)
    , m_firstLeafB(firstHeapLeaf(modelB.triangleCount)) {
    m_result.queueCapacity = m_queueCapacity;
}

MixResult GlobalDistanceSearch::run() {
    m_workspace.m_backlog.clear();
    m_workspace.m_timer.tick(m_stream);

    try {
        // Establish valid geometry and a feasible upper bound before enumerating the proof domain.
        if (!initializeGeometry()) {
            return finish(m_result.status);
        }

        if (!initializeUpperBound()) {
            return finish(m_result.status);
        }

        if (!enumerateInitialPairs()) {
            return finish(m_result.status);
        }

        // Inspect oversized initial input before spending the adaptive subdivision budget.
        prepareResidentQueue();
        if (!scanInitialPages()) {
            return finish(m_result.status);
        }

        return refineRegions();
    }
    catch (...) {
        release();
        throw;
    }
}

// Validate every base patch before any zero-distance early return; then establish the tolerance scale.
bool GlobalDistanceSearch::initializeGeometry() {
    // Restore default statuses and an empty witness in the retained pinned feedback record.
    m_feedback = m_workspace.m_feedback.data();
    new (m_feedback) GlobalDistanceHostFeedback{};

    int codeCount = m_modelA.triangleCount + m_modelB.triangleCount;
    m_storageBytes = std::max(
        initializationStorageBytes(m_modelA.triangleCount, m_modelB.triangleCount, m_groupCount),
        patchPairQueueStorageBytes(m_queueCapacity));
    // Search borrows pointers; the workspace retains ownership and capacity across queries.
    m_workspace.m_cubScratchBuffer.reallocate(std::max<size_t>(m_workspace.m_cubScratchBuffer.size(), m_storageBytes));
    m_storage = m_workspace.m_cubScratchBuffer.data();
    m_storageBytes = m_workspace.m_cubScratchBuffer.size();

    m_workspace.m_patchBoxesABuffer.reallocate(
        std::max<size_t>(m_workspace.m_patchBoxesABuffer.size(), m_modelA.triangleCount));
    m_boxesA = m_workspace.m_patchBoxesABuffer.data();
    m_workspace.m_patchBoxesBBuffer.reallocate(
        std::max<size_t>(m_workspace.m_patchBoxesBBuffer.size(), m_modelB.triangleCount));
    m_boxesB = m_workspace.m_patchBoxesBBuffer.data();

    m_workspace.m_validationCodesBuffer.reallocate(
        std::max<size_t>(m_workspace.m_validationCodesBuffer.size(), 2 * size_t(codeCount)));
    m_modelCodes = m_workspace.m_validationCodesBuffer.data();
    m_modelErrors = m_workspace.m_modelErrors.data();

    // Retain evaluated root-patch vertices and deviations for the initial Local-candidate scan.
    if (m_options.candidates) {
        m_workspace.m_patchGeometryABuffer.reallocate(
            std::max<size_t>(m_workspace.m_patchGeometryABuffer.size(), m_modelA.triangleCount));
        m_geometryA = m_workspace.m_patchGeometryABuffer.data();
        m_workspace.m_patchGeometryBBuffer.reallocate(
            std::max<size_t>(m_workspace.m_patchGeometryBBuffer.size(), m_modelB.triangleCount));
        m_geometryB = m_workspace.m_patchGeometryBBuffer.data();
    }

    evaluateSurfacePatchBoxes(m_modelA, m_boxesA, m_stream, m_geometryA);
    evaluateSurfacePatchBoxes(m_modelB, m_boxesB, m_stream, m_geometryB);

    // Reduce per-patch validation into a maximum status code and an invalid-patch count.
    boxCodesKernel<<<divUp(codeCount, 128), 128, 0, m_stream>>>(
        m_modelA.triangleCount, m_modelB.triangleCount, m_boxesA, m_boxesB, m_modelCodes, m_modelCodes + codeCount);

    size_t tempBytes = m_storageBytes;
    CHECK_CUDA(cub::DeviceReduce::Max(m_storage, tempBytes, m_modelCodes, m_modelErrors, codeCount, m_stream));
    tempBytes = m_storageBytes;
    CHECK_CUDA(
        cub::DeviceReduce::Sum(m_storage, tempBytes, m_modelCodes + codeCount, m_modelErrors + 1, codeCount, m_stream));
    CHECK_CUDA(cudaMemcpyAsync(
        m_feedback->modelErrors, m_modelErrors, sizeof(m_feedback->modelErrors), cudaMemcpyDeviceToHost, m_stream));

    // Slots 1 and 2 hold D and tau here. Slot 0 is reserved for initial lower-bound reduction.
    m_coarseBounds = m_workspace.m_coarseBounds.data();
    if (m_options.modelRootA) {
        modelScaleKernel<<<1, 1, 0, m_stream>>>(
            m_options.modelRootA, m_options.modelRootB, m_options.relativeTolerance, m_coarseBounds + 1);
    }
    else {
        // Standalone callers without an original BVH retain the surface-root
        // fallback. The application always supplies its existing roots.
        buildTargetHierarchy();
        m_rootA = m_workspace.m_rootA.data();
        tempBytes = m_storageBytes;
        CHECK_CUDA(
            cub::DeviceReduce::Reduce(
                m_storage,
                tempBytes,
                m_boxesA,
                m_rootA,
                m_modelA.triangleCount,
                MergeSurfacePatchBoxes{},
                emptyBox(),
                m_stream));
        modelScaleKernel<<<1, 1, 0, m_stream>>>(m_rootA, m_nodesB + 1, m_options.relativeTolerance, m_coarseBounds + 1);
    }

    CHECK_CUDA(cudaMemcpyAsync(
        m_feedback->scaleAndTolerance,
        m_coarseBounds + 1,
        sizeof(m_feedback->scaleAndTolerance),
        cudaMemcpyDeviceToHost,
        m_stream));
    CHECK_CUDA(cudaStreamSynchronize(m_stream));

    if (m_feedback->modelErrors[0] != 0) {
        m_result.invalidCount = m_feedback->modelErrors[1];
        m_result.status = m_feedback->modelErrors[0] == int(PatchPairBoundsStatus::InvalidInput)
                              ? DistanceStatus::InvalidInput
                              : DistanceStatus::NumericalFailure;
        return false;
    }

    m_result.modelScale = m_feedback->scaleAndTolerance[0];
    m_result.distanceTolerance = m_feedback->scaleAndTolerance[1];
    if (!std::isfinite(m_result.modelScale) || !std::isfinite(m_result.distanceTolerance)) {
        m_result.status = DistanceStatus::NumericalFailure;
        return false;
    }

    return true;
}

// Reevaluate the Local proposal or build a greedy feasible witness. Seed lower bounds never cover the model.
bool GlobalDistanceSearch::initializeUpperBound() {
    m_deviceState = m_workspace.m_queueState.data();
    auto& state = m_feedback->state;
    CHECK_CUDA(cudaMemcpyAsync(m_deviceState, &state, sizeof(state), cudaMemcpyHostToDevice, m_stream));

    // Reevaluate the proposed parameters on the surfaces instead of trusting the Local distance.
    if (m_options.initialGuess.triangleA >= 0 || m_options.initialGuess.triangleB >= 0) {
        reevaluateSurfaceDistanceWitness(m_options.initialGuess, m_modelA, m_modelB, &m_deviceState->best, m_stream);
        CHECK_CUDA(
            cudaMemcpyAsync(&state.best, &m_deviceState->best, sizeof(state.best), cudaMemcpyDeviceToHost, m_stream));
        CHECK_CUDA(cudaStreamSynchronize(m_stream));

        m_result.initialGuessAccepted = std::isfinite(state.best.distance);
        m_result.initialGuessDistance = state.best.distance;
    }

    // A missing or invalid proposal still needs a feasible upper bound.
    if (!std::isfinite(state.best.distance)) {
        buildTargetHierarchy();
        int seedCount = std::min(m_modelA.triangleCount, m_queueCapacity);
        m_result.peakResidentPairCount = std::max(m_result.peakResidentPairCount, seedCount);
        reserveResidentQueues(seedCount);

        seedPairsKernel<<<divUp(seedCount, 128), 128, 0, m_stream>>>(
            seedCount,
            m_modelA.triangleCount,
            m_modelB.triangleCount,
            m_firstLeafB,
            m_boxesA,
            m_boxesB,
            m_nodesB,
            m_pairs[0]);

        evaluatePatchPairDistanceBounds(
            seedCount,
            m_pairs[0],
            m_modelA,
            m_modelB,
            m_bounds[0],
            m_options.fwIterations,
            m_stream,
            false,
            state.best.distance);

        preparePatchPairQueue(
            seedCount,
            seedCount,
            m_pairs[0],
            m_bounds[0],
            m_pairs[1],
            m_bounds[1],
            m_deviceState,
            m_storage,
            m_storageBytes,
            0,
            m_stream);

        CHECK_CUDA(cudaMemcpyAsync(&state, m_deviceState, sizeof(state), cudaMemcpyDeviceToHost, m_stream));
        CHECK_CUDA(cudaStreamSynchronize(m_stream));
    }

    m_result.closest = state.best;
    m_result.initialUpperBound = m_result.closest.distance;
    m_result.precisionCount = state.precisionCount;

    if (state.precisionCount > 0 && state.invalidCount == 0 && state.status != PatchPairQueueStatus::InvalidIncumbent &&
        state.status != PatchPairQueueStatus::InvalidBounds) {
        if (certifyFromFeasibleUpper()) {
            m_result.status = DistanceStatus::Converged;
            return false;
        }
        m_result.status = DistanceStatus::PrecisionLimit;
        return false;
    }

    if (state.invalidCount > 0 || state.status == PatchPairQueueStatus::InvalidIncumbent ||
        state.status == PatchPairQueueStatus::InvalidBounds || !consistent(m_result)) {
        m_result.invalidCount = state.invalidCount;
        m_result.status = DistanceStatus::NumericalFailure;
        return false;
    }

    // Seed-region lower bounds do not cover the model and are never used.
    if (m_result.closest.distance == 0) {
        if (m_options.candidates) {
            m_result.localCoverageVerified = true;
            m_result.certifiedExcludedPairCount = uint64_t(m_modelA.triangleCount) * m_modelB.triangleCount;
        }
        m_result.status = DistanceStatus::Converged;
        return false;
    }

    return true;
}

// Count a complete search domain and retain immutable prefix scans for bounded initial-page generation.
bool GlobalDistanceSearch::enumerateInitialPairs() {
    auto& workspace = m_workspace;
    m_feedback->lowerBound = m_result.initialUpperBound;
    if (m_groupCount > 0) {
        workspace.reserveInitialGroups(m_groupCount);
        auto* counts = workspace.m_initialPairCountsBuffer.data();
        auto* offsets = workspace.m_initialPairOffsetsBuffer.data();
        auto* lower = workspace.m_initialLowerBoundsBuffer.data();
        auto* raw = workspace.m_localRawCount.data();
        if (m_options.candidates) {
            CHECK_CUDA(cudaMemsetAsync(raw, 0, sizeof(uint64_t), m_stream));
        }
        else {
            buildTargetHierarchy();
        }

        CHECK_CUDA(cudaMemsetAsync(counts + m_groupCount, 0, sizeof(uint64_t), m_stream));
        generateInitialPairs({counts, lower, raw});

        size_t tempBytes = m_storageBytes;
        CHECK_CUDA(cub::DeviceScan::ExclusiveSum(m_storage, tempBytes, counts, offsets, m_groupCount + 1, m_stream));
        tempBytes = m_storageBytes;
        CHECK_CUDA(cub::DeviceReduce::Min(m_storage, tempBytes, lower, m_coarseBounds, m_groupCount, m_stream));

        CHECK_CUDA(cudaMemcpyAsync(
            &m_feedback->initialPairCount, offsets + m_groupCount, sizeof(uint64_t), cudaMemcpyDeviceToHost, m_stream));
        CHECK_CUDA(
            cudaMemcpyAsync(&m_feedback->lowerBound, m_coarseBounds, sizeof(Scalar), cudaMemcpyDeviceToHost, m_stream));
        if (m_options.candidates) {
            CHECK_CUDA(cudaMemcpyAsync(
                &m_feedback->localInputPairCount, raw, sizeof(uint64_t), cudaMemcpyDeviceToHost, m_stream));
        }
        CHECK_CUDA(cudaStreamSynchronize(m_stream));
    }

    m_result.initialPairCount = m_feedback->initialPairCount;
    m_result.lowerBound = m_feedback->lowerBound;
    if (m_options.candidates) {
        m_result.localInputPairCount = m_feedback->localInputPairCount;
        m_result.reusedLocalPairCount = m_result.initialPairCount;
        m_result.localPruningInherited = true;
        m_result.inheritedExcludedPairCount =
            uint64_t(m_modelA.triangleCount) * m_modelB.triangleCount - m_result.initialPairCount;
    }

    // Decide whether the initial working capacity is sufficient before allocating full queues.
    if (m_options.adaptiveQueueCapacity && m_result.initialPairCount > uint64_t(m_queueCapacity)) {
        m_queueCapacity = m_options.queueCapacity;
    }

    m_result.queueCapacity = m_queueCapacity;
    m_result.activePairCount = m_result.initialPairCount;
    m_result.pendingPairCount = m_result.initialPairCount;

    if (!consistent(m_result)) {
        m_result.status = DistanceStatus::NumericalFailure;
        return false;
    }
    if (withinTolerance(m_result)) {
        m_result.status = DistanceStatus::Converged;
        return false;
    }
    if (m_result.initialPairCount == 0) {
        m_result.status = DistanceStatus::NumericalFailure;
        return false;
    }

    return true;
}

// Bind the selected resident capacity after initial counting has completed its CUB operations.
void GlobalDistanceSearch::prepareResidentQueue() {
    // Enumeration may select a larger queue. Rebind scratch only after the earlier scans and reductions finish.
    size_t queueBytes = patchPairQueueStorageBytes(m_queueCapacity);
    m_workspace.m_cubScratchBuffer.reallocate(std::max<size_t>(m_workspace.m_cubScratchBuffer.size(), queueBytes));
    m_storage = m_workspace.m_cubScratchBuffer.data();
    m_storageBytes = m_workspace.m_cubScratchBuffer.size();

    reserveResidentQueues(m_queueCapacity);

    m_initialLowerBound = m_result.lowerBound;
}

// Visit all oversized input pages before refining one, so an early poor page cannot consume the entire budget.
bool GlobalDistanceSearch::scanInitialPages() {
    auto& state = m_feedback->state;

    // An inexpensive first pass over oversized input establishes page
    // lower bounds and a model-wide incumbent before refining any page.
    // Only range descriptors are retained, not the full candidate arrays.
    // Otherwise a poor early page could consume the subdivision budget
    // before a closer pair in a later page has even been considered.
    if (m_result.initialPairCount > uint64_t(m_queueCapacity)) {
        while (m_nextInitialPair < m_result.initialPairCount) {
            updateGlobalInterval();
            if (withinTolerance(m_result)) {
                m_result.status = DistanceStatus::Converged;
                return false;
            }

            uint64_t begin = m_nextInitialPair;
            m_currentCount = static_cast<int>(std::min(uint64_t(m_queueCapacity), m_result.initialPairCount - begin));
            uint64_t end = begin + m_currentCount;
            emitInitialPage(begin, end, m_initialLowerBound);
            m_nextInitialPair = end;
            ++m_result.initialBatchCount;
            m_activeCount = m_currentCount;
            m_currentLowerBound = m_initialLowerBound;

            // Initial screening computes bounds and feasible witnesses without FW iterations or subdivision.
            evaluateCurrentRegions(0, true);
            preparePatchPairQueue(
                m_currentCount,
                m_queueCapacity,
                m_pairs[0],
                m_bounds[0],
                m_pairs[1],
                m_bounds[1],
                m_deviceState,
                m_storage,
                m_storageBytes,
                0,
                m_stream);

            CHECK_CUDA(cudaMemcpyAsync(&state, m_deviceState, sizeof(state), cudaMemcpyDeviceToHost, m_stream));
            CHECK_CUDA(cudaStreamSynchronize(m_stream));

            m_result.closest = state.best;
            m_currentLowerBound = state.lowerBound;
            m_activeCount = state.activeCount;
            m_result.invalidCount = state.invalidCount;
            m_result.precisionCount = state.precisionCount;
            updateGlobalInterval();

            if (state.precisionCount > 0 && state.invalidCount == 0 &&
                state.status != PatchPairQueueStatus::InvalidIncumbent &&
                state.status != PatchPairQueueStatus::InvalidBounds) {
                if (certifyFromFeasibleUpper()) {
                    m_result.status = DistanceStatus::Converged;
                    return false;
                }
                if (!consistent(m_result)) {
                    m_result.lowerBound = 0;
                }
                m_result.status = DistanceStatus::PrecisionLimit;
                return false;
            }

            if (state.invalidCount > 0 || state.status == PatchPairQueueStatus::InvalidIncumbent ||
                !consistent(m_result)) {
                m_result.status = DistanceStatus::NumericalFailure;
                return false;
            }

            if (regionMeetsTolerance(m_currentLowerBound)) {
                m_retiredLowerBound = std::min(m_retiredLowerBound, m_currentLowerBound);
            }
            else if (uint64_t(state.activeCount) <= uint64_t(m_queueCapacity) - m_result.cachedInitialPairCount) {
                // Keep at most one queue's worth of compact initial work
                // on the host. A sparse surviving page then needs no full
                // replay; larger backlogs still use range descriptors.
                downloadSortedRecords(0, state.activeCount);
                for (int i = 0; i < state.activeCount; ++i) {
                    m_hostRecords[i].bounds.status = PatchPairBoundsStatus::NeedsEvaluation;
                    m_hostRecords[i].bounds.upperBound = std::numeric_limits<Scalar>::infinity();
                }
                savePendingRecords(m_hostRecords, state.activeCount, false);
                m_result.cachedInitialPairCount += state.activeCount;
            }
            else {
                m_workspace.m_backlog.savePage(begin, end, m_currentLowerBound);
                m_pendingHostPairs += m_currentCount;
            }

            // The retired envelope or pending host batch now carries this page's coverage.
            m_activeCount = 0;
            m_currentLowerBound = std::numeric_limits<Scalar>::infinity();
        }
    }

    return true;
}

MixResult GlobalDistanceSearch::refineRegions() {
    auto& state = m_feedback->state;

    for (;;) {
        updateGlobalInterval();
        if (!consistent(m_result)) {
            return finish(DistanceStatus::NumericalFailure);
        }
        if (withinTolerance(m_result)) {
            return finish(DistanceStatus::Converged);
        }

        // Resume the pending batch with the smallest lower bound, or generate the next initial page.
        if (!m_hasCurrentQueue) {
            if (!m_workspace.m_backlog.empty()) {
                size_t batchIndex = m_workspace.m_backlog.pop();
                auto& batch = m_workspace.m_backlog[batchIndex];
                m_pendingHostPairs -= batch.size();

                if (regionMeetsTolerance(batch.lowerBound)) {
                    m_retiredLowerBound = std::min(m_retiredLowerBound, batch.lowerBound);
                    m_workspace.m_backlog.recycle(batchIndex);
                    continue;
                }

                m_currentCount = static_cast<int>(batch.size());
                m_currentLowerBound = batch.lowerBound;
                if (batch.initialPage) {
                    emitInitialPage(batch.pageBegin, batch.pageEnd, batch.lowerBound);
                    ++m_result.replayedBatchCount;
                }
                else {
                    std::memcpy(m_hostRecords, batch.records.data(), batch.records.size() * sizeof(GlobalDistanceTask));
                    uploadPendingRecords(m_currentCount);
                }

                m_workspace.m_backlog.recycle(batchIndex);
            }
            else if (m_nextInitialPair < m_result.initialPairCount) {
                m_currentCount = static_cast<int>(
                    std::min(uint64_t(m_queueCapacity), m_result.initialPairCount - m_nextInitialPair));
                uint64_t end = m_nextInitialPair + m_currentCount;
                emitInitialPage(m_nextInitialPair, end, m_initialLowerBound);
                m_nextInitialPair = end;
                ++m_result.initialBatchCount;
                m_currentLowerBound = m_initialLowerBound;
            }
            else {
                return finish(DistanceStatus::NumericalFailure);
            }

            m_hasCurrentQueue = true;
            m_activeCount = m_currentCount;
            evaluateCurrentRegions(m_options.fwIterations);
        }

        // Compact and sort [0] into [1], reduce the incumbent, and select parents within the split budget.
        preparePatchPairQueue(
            m_currentCount,
            m_queueCapacity,
            m_pairs[0],
            m_bounds[0],
            m_pairs[1],
            m_bounds[1],
            m_deviceState,
            m_storage,
            m_storageBytes,
            m_options.maxSplitsPerIteration,
            m_stream,
            m_result.distanceTolerance);

        CHECK_CUDA(cudaMemcpyAsync(&state, m_deviceState, sizeof(state), cudaMemcpyDeviceToHost, m_stream));
        CHECK_CUDA(cudaStreamSynchronize(m_stream));

        m_result.closest = state.best;

        // Records retired by tolerance still cover real regions. Retain
        // their actual lower envelope across rounds and resumed batches.
        m_retiredLowerBound = std::min(m_retiredLowerBound, state.retiredLowerBound);
        m_currentLowerBound = state.lowerBound;
        m_activeCount = state.activeCount;
        m_result.invalidCount = state.invalidCount;
        m_result.precisionCount = state.precisionCount;
        updateGlobalInterval();

        if (state.precisionCount > 0 && state.invalidCount == 0 &&
            state.status != PatchPairQueueStatus::InvalidIncumbent &&
            state.status != PatchPairQueueStatus::InvalidBounds) {
            if (certifyFromFeasibleUpper()) {
                return finish(DistanceStatus::Converged);
            }
            if (!consistent(m_result)) {
                m_result.lowerBound = 0;
            }
            return finish(DistanceStatus::PrecisionLimit);
        }

        if (state.status == PatchPairQueueStatus::InvalidBounds ||
            state.status == PatchPairQueueStatus::InvalidIncumbent || !consistent(m_result)) {
            return finish(DistanceStatus::NumericalFailure);
        }

        if (withinTolerance(m_result)) {
            return finish(DistanceStatus::Converged);
        }

        if (regionMeetsTolerance(m_currentLowerBound)) {
            m_retiredLowerBound = std::min(m_retiredLowerBound, m_currentLowerBound);
            m_hasCurrentQueue = false;
            m_activeCount = 0;
            m_currentLowerBound = std::numeric_limits<Scalar>::infinity();
            continue;
        }

        // Check precision and resource limits before generating more children.
        if (state.status == PatchPairQueueStatus::PrecisionLimit) {
            return finish(DistanceStatus::PrecisionLimit);
        }
        if (m_options.maxSplitsPerIteration == 0) {
            return finish(DistanceStatus::SplitBudgetLimit);
        }
        if (m_result.iterations >= m_options.maxIterations) {
            return finish(DistanceStatus::IterationLimit);
        }

        if (state.status == PatchPairQueueStatus::CapacityLimit) {
            if (!handleCapacityLimit()) {
                return finish(m_result.status);
            }
            continue;
        }

        if (state.status == PatchPairQueueStatus::SplitBudgetLimit) {
            return finish(DistanceStatus::SplitBudgetLimit);
        }

        // Write children and deferred regions back to [0]; only new children require fresh bounds.
        expandPatchPairQueue(m_currentCount, m_pairs[1], m_bounds[1], m_pairs[0], m_bounds[0], m_deviceState, m_stream);
        m_currentCount = state.nextCount;
        m_activeCount = m_currentCount;
        evaluateCurrentRegions(m_options.fwIterations);
        ++m_result.iterations;
    }
}

// Make room without dropping regions: spill a sorted tail, or split one parent using four-child scratch.
bool GlobalDistanceSearch::handleCapacityLimit() {
    auto& state = m_feedback->state;

    if (m_queueCapacity >= 4) {
        // Keep the best prefix and room for a four-way split; preserve the remaining tasks on the host.
        int keep = std::min(m_queueCapacity - 3, std::max(1, state.activeCount / 2));
        int spill = state.activeCount - keep;
        downloadSortedRecords(keep, spill);
        savePendingRecords(m_hostRecords, spill);

        CHECK_CUDA(cudaMemcpyAsync(
            m_pairs[0], m_pairs[1], size_t(keep) * sizeof(SurfacePatchPair), cudaMemcpyDeviceToDevice, m_stream));
        CHECK_CUDA(cudaMemcpyAsync(
            m_bounds[0],
            m_bounds[1],
            size_t(keep) * sizeof(PatchPairDistanceBounds),
            cudaMemcpyDeviceToDevice,
            m_stream));

        m_currentCount = keep;
        m_activeCount = keep;
        return true;
    }

    // Capacities 1..3 cannot hold four siblings. Split one parent
    // in a four-element scratch buffer, saving every other region.
    downloadSortedRecords(0, state.activeCount);
    auto parent = m_hostRecords[0];
    savePendingRecords(m_hostRecords + 1, state.activeCount - 1);
    m_activeCount = 1;
    m_currentLowerBound = parent.bounds.lowerBound;

    if (!m_splitMetrics) {
        m_splitMetrics = m_workspace.m_splitMetrics.data();
        m_splitChildren = m_workspace.m_splitChildren.data();
        m_splitDecision = m_workspace.m_splitDecision.data();
    }

    splitMetricsKernel<<<1, 1, 0, m_stream>>>(m_bounds[1], m_result.closest.distance, m_splitMetrics);
    subdivideSurfacePatchPairs(1, m_pairs[1], m_splitMetrics, m_splitChildren, m_splitDecision, m_stream);

    CHECK_CUDA(cudaMemcpyAsync(
        m_feedback->children, m_splitChildren, sizeof(m_feedback->children), cudaMemcpyDeviceToHost, m_stream));
    CHECK_CUDA(cudaMemcpyAsync(
        &m_feedback->decision, m_splitDecision, sizeof(m_feedback->decision), cudaMemcpyDeviceToHost, m_stream));
    CHECK_CUDA(cudaStreamSynchronize(m_stream));
    if (m_feedback->decision.childCount != 4) {
        m_result.status = DistanceStatus::PrecisionLimit;
        return false;
    }

    // Process one child immediately; the other three retain the parent's valid lower bound in the backlog.
    PatchPairDistanceBounds pending{};
    pending.lowerBound = parent.bounds.lowerBound;
    pending.upperBound = std::numeric_limits<Scalar>::infinity();
    pending.status = PatchPairBoundsStatus::NeedsEvaluation;
    for (int i = 1; i < 4; ++i) {
        m_hostRecords[i - 1] = {m_feedback->children[i], pending};
    }
    savePendingRecords(m_hostRecords, 3);

    m_hostRecords[0] = {m_feedback->children[0], pending};
    uploadPendingRecords(1);
    m_currentCount = 1;
    ++m_result.iterations;
    evaluateCurrentRegions(m_options.fwIterations);

    return true;
}

void GlobalDistanceSearch::release() noexcept {
    // An exceptional exit can leave a copy targeting the pinned buffer.
    if (m_feedback && !m_completed) {
        LOG_CUDA(cudaStreamSynchronize(m_stream));
    }

    // Clear logical work while retaining all workspace allocation capacities for the next query.
    m_workspace.m_backlog.clear();
}

void GlobalDistanceSearch::reserveResidentQueues(int capacity) {
    // Rebind borrowed pointers after any workspace growth.
    for (int i = 0; i < 2; ++i) {
        m_workspace.m_patchPairsBuffer[i].reallocate(
            std::max<size_t>(m_workspace.m_patchPairsBuffer[i].size(), capacity));
        m_pairs[i] = m_workspace.m_patchPairsBuffer[i].data();

        m_workspace.m_pairBoundsBuffer[i].reallocate(
            std::max<size_t>(m_workspace.m_pairBoundsBuffer[i].size(), capacity));
        m_bounds[i] = m_workspace.m_pairBoundsBuffer[i].data();
    }
}

MixResult GlobalDistanceSearch::finish(DistanceStatus status) {
    // Every exit with a feasible incumbent returns its Cartesian points,
    // including initial-guess certificates and unresolved resource limits.
    if (std::isfinite(m_result.closest.distance)) {
        if (!m_checkedWitness) {
            m_checkedWitness = m_workspace.m_checkedWitness.data();
        }

        reevaluateSurfaceDistanceWitness(m_result.closest, m_modelA, m_modelB, m_checkedWitness, m_stream);
        CHECK_CUDA(cudaMemcpyAsync(
            &m_feedback->checkedWitness,
            m_checkedWitness,
            sizeof(SurfaceDistanceWitness),
            cudaMemcpyDeviceToHost,
            m_stream));
        CHECK_CUDA(cudaStreamSynchronize(m_stream));

        auto const& checked = m_feedback->checkedWitness;
        if (std::isfinite(checked.distance)) {
            m_result.closest = checked;
            m_result.distanceSquared = checked.distanceSquared;
            m_result.pointA = checked.pointA;
            m_result.pointB = checked.pointB;
            m_result.upperBound = checked.distance;

            if (m_result.lowerBound > m_result.upperBound) {
                // A contradictory lower bound cannot support a certificate.
                // The nonnegative interval remains valid for a feasible pair.
                m_result.lowerBound = 0;
            }

            // Reconstructing UVs can change the final few bits. Do not retain
            // a convergence claim if the published interval misses tolerance.
            if (!consistent(m_result)) {
                status = DistanceStatus::NumericalFailure;
            }
            else if (status == DistanceStatus::Converged && !withinTolerance(m_result)) {
                status = DistanceStatus::PrecisionLimit;
            }
        }
        else {
            status = DistanceStatus::NumericalFailure;
        }
    }
    else if (status == DistanceStatus::Converged) {
        status = DistanceStatus::NumericalFailure;
    }

    m_result.status = status;
    m_result.globalGpuTimeMs = m_workspace.m_timer.tock(m_stream) * 1000;
    m_completed = true;
    release();

    return m_result;
}

bool GlobalDistanceSearch::certifyFromFeasibleUpper() {
    // A feasible U with [0,U] inside the requested error already covers the
    // whole model, independently of uncertain regional lower bounds.
    auto proof = m_result;
    proof.lowerBound = 0;
    if (!consistent(proof) || !withinTolerance(proof)) {
        return false;
    }

    if (!m_checkedWitness) {
        m_checkedWitness = m_workspace.m_checkedWitness.data();
    }

    reevaluateSurfaceDistanceWitness(m_result.closest, m_modelA, m_modelB, m_checkedWitness, m_stream);
    CHECK_CUDA(cudaMemcpyAsync(
        &m_feedback->checkedWitness,
        m_checkedWitness,
        sizeof(SurfaceDistanceWitness),
        cudaMemcpyDeviceToHost,
        m_stream));
    CHECK_CUDA(cudaStreamSynchronize(m_stream));

    proof.closest = m_feedback->checkedWitness;
    if (!consistent(proof) || !withinTolerance(proof)) {
        return false;
    }

    m_result.closest = proof.closest;
    m_result.lowerBound = 0;
    m_result.activePairCount = 0;
    m_result.pendingPairCount = 0;
    if (m_options.candidates) {
        m_result.localCoverageVerified = true;
        if (m_result.closest.distance == 0) {
            m_result.certifiedExcludedPairCount =
                uint64_t(m_modelA.triangleCount) * m_modelB.triangleCount - m_result.initialPairCount;
        }
    }

    return true;
}

void GlobalDistanceSearch::buildTargetHierarchy() {
    if (m_nodesB) {
        return;
    }

    m_workspace.m_hierarchyNodesBBuffer.reallocate(
        std::max<size_t>(m_workspace.m_hierarchyNodesBBuffer.size(), 2 * size_t(m_firstLeafB)));
    m_nodesB = m_workspace.m_hierarchyNodesBBuffer.data();

    // Build one-or-two-patch leaves, then merge each internal level up to the root at index 1.
    bvhLeavesKernel<<<divUp(m_firstLeafB, 128), 128, 0, m_stream>>>(
        m_modelB.triangleCount, m_firstLeafB, m_boxesB, m_nodesB);

    for (int firstNode = m_firstLeafB / 2; firstNode > 0; firstNode /= 2) {
        bvhLevelKernel<<<divUp(firstNode, 128), 128, 0, m_stream>>>(firstNode, m_nodesB);
    }
}

// Both passes must use the same upper bound. Improving it between pages would
// change which pairs occupy the offsets recorded by the initial prefix scan.
void GlobalDistanceSearch::generateInitialPairs(InitialPairOutput const& output) {
    int blocks = divUp(m_groupCount, 128);
    if (m_options.candidates) {
        localCandidatePairsKernel<<<blocks, 128, 0, m_stream>>>(
            m_modelA.triangleCount,
            m_modelB.triangleCount,
            firstHeapLeaf(m_modelA.triangleCount),
            m_firstLeafB,
            m_boxesA,
            m_boxesB,
            *m_options.candidates,
            m_result.initialUpperBound,
            output);
    }
    else {
        initialPairsKernel<<<blocks, 128, 0, m_stream>>>(
            m_modelA.triangleCount,
            m_modelB.triangleCount,
            m_firstLeafB,
            m_boxesA,
            m_boxesB,
            m_nodesB,
            m_result.initialUpperBound,
            output);
    }
}

void GlobalDistanceSearch::emitInitialPage(uint64_t begin, uint64_t end, Scalar inheritedLower) {
    InitialPairOutput output{};
    output.offsets = m_workspace.m_initialPairOffsetsBuffer.data();
    output.pairs = m_pairs[0];
    output.bounds = m_bounds[0];
    output.begin = begin;
    output.end = end;
    output.inheritedLower = inheritedLower;
    generateInitialPairs(output);
}

bool GlobalDistanceSearch::regionMeetsTolerance(Scalar lower) {
    if (lower >= m_result.closest.distance) {
        return true;
    }

    Scalar gap = std::nextafter(m_result.closest.distance - lower, std::numeric_limits<Scalar>::infinity());
    return gap <= m_result.distanceTolerance;
}

void GlobalDistanceSearch::updateGlobalInterval() {
    // Every region is in the current queue, an ungenerated initial
    // page, a saved host batch, or the retired-region lower envelope.
    Scalar lower = std::min(m_retiredLowerBound, m_currentLowerBound);
    if (m_nextInitialPair < m_result.initialPairCount) {
        lower = std::min(lower, m_initialLowerBound);
    }

    if (!m_workspace.m_backlog.empty()) {
        lower = std::min(lower, m_workspace.m_backlog.front().lowerBound);
    }

    // Tighten L monotonically after combining every source of unprocessed or retired coverage.
    lower = std::min(lower, m_result.closest.distance);
    m_result.lowerBound = std::max(m_result.lowerBound, lower);

    m_result.pendingPairCount = m_result.initialPairCount - m_nextInitialPair + m_pendingHostPairs;
    m_result.activePairCount = m_result.pendingPairCount + uint64_t(m_activeCount);
}

void GlobalDistanceSearch::reserveTransferBuffers() {
    if (m_deviceRecords) {
        return;
    }

    size_t capacity = std::max(m_queueCapacity, 4);
    m_workspace.m_deviceRecordsBuffer.reallocate(std::max<size_t>(m_workspace.m_deviceRecordsBuffer.size(), capacity));
    m_deviceRecords = m_workspace.m_deviceRecordsBuffer.data();

    m_workspace.m_hostRecordsBuffer.reallocate(std::max<size_t>(m_workspace.m_hostRecordsBuffer.size(), capacity));
    m_hostRecords = m_workspace.m_hostRecordsBuffer.data();
}

void GlobalDistanceSearch::savePendingRecords(GlobalDistanceTask const* records, int length, bool adaptive) {
    for (int begin = 0; begin < length;) {
        int n = std::min(m_queueCapacity, length - begin);
        m_workspace.m_backlog.save(records + begin, n);
        m_pendingHostPairs += n;

        if (adaptive) {
            m_result.spilledPairCount += n;
        }

        begin += n;
    }
}

void GlobalDistanceSearch::downloadSortedRecords(int begin, int length) {
    reserveTransferBuffers();

    // Pack pair/bound arrays for one transfer; synchronize before the CPU reads pinned records.
    packQueueKernel<<<divUp(length, 128), 128, 0, m_stream>>>(
        length, m_pairs[1] + begin, m_bounds[1] + begin, m_deviceRecords);
    CHECK_CUDA(cudaMemcpyAsync(
        m_hostRecords, m_deviceRecords, size_t(length) * sizeof(GlobalDistanceTask), cudaMemcpyDeviceToHost, m_stream));
    CHECK_CUDA(cudaStreamSynchronize(m_stream));
}

void GlobalDistanceSearch::uploadPendingRecords(int length) {
    CHECK_CUDA(cudaMemcpyAsync(
        m_deviceRecords, m_hostRecords, size_t(length) * sizeof(GlobalDistanceTask), cudaMemcpyHostToDevice, m_stream));

    unpackQueueKernel<<<divUp(length, 128), 128, 0, m_stream>>>(length, m_deviceRecords, m_pairs[0], m_bounds[0]);
}

void GlobalDistanceSearch::evaluateCurrentRegions(int budget, bool cachedRoot) {
    m_result.peakResidentPairCount = std::max(m_result.peakResidentPairCount, m_currentCount);

    // Cached geometry applies to initial root domains. Subdivided domains need their own surface evaluations.
    if (m_options.candidates && cachedRoot) {
        evaluateCachedPatchPairBounds(m_currentCount, m_pairs[0], m_geometryA, m_geometryB, m_bounds[0], m_stream);
        return;
    }

    // Keep valid deferred bounds and evaluate records marked NeedsEvaluation by subdivision or page generation.
    evaluatePatchPairDistanceBounds(
        m_currentCount, m_pairs[0], m_modelA, m_modelB, m_bounds[0], budget, m_stream, true, m_result.closest.distance);
}

MixResult refineDistanceBounds(
    ModelData const& modelA,
    ModelData const& modelB,
    GlobalDistanceOptions const& options,
    cudaStream_t stream,
    GlobalDistanceWorkspace* workspace) {
    auto const started = std::chrono::steady_clock::now();
    validateGlobalDistanceInput(modelA, modelB, options);

    // Repeated callers retain workspace ownership; one-shot callers use a temporary owner.
    std::unique_ptr<GlobalDistanceWorkspace> temporary;
    if (!workspace) {
        temporary = std::make_unique<GlobalDistanceWorkspace>();
        workspace = temporary.get();
    }

    MixResult result;
    {
        GlobalDistanceSearch search(modelA, modelB, options, stream, *workspace);
        result = search.run();
    }

    // Include one-shot workspace destruction in the CPU stage interval. The
    // search never owns reusable allocations and cannot outlive their owner.
    temporary.reset();
    result.globalTimeMs = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - started).count();
    result.totalTimeMs = result.globalTimeMs;
    return result;
}
