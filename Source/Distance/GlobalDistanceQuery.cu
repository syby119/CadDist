#include "GlobalDistanceSearch.cuh"
#include "GlobalDistanceKernels.cuh"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>

static constexpr int maxTriangles = std::numeric_limits<int>::max() / 3;

static bool validModel(ModelData const& model) {
    return model.triangleCount > 0 && model.triangleCount <= maxTriangles && model.surfaceCount > 0 && model.uvs &&
           model.triangleToSurface && model.secondDerivativeBounds && model.surfaces;
}

static void
validateGlobalDistanceInput(ModelData const& modelA, ModelData const& modelB, GlobalDistanceOptions const& options) {
    if (!validModel(modelA) || !validModel(modelB) || !std::isfinite(options.relativeTolerance) ||
        options.relativeTolerance < 0 || options.queueCapacity <= 0 || options.maxIterations < 0 ||
        options.maxSplitsPerIteration < 0 || options.fwIterations < 0) {
        throw std::invalid_argument("Invalid global distance query input or options");
    }

    if (bool(options.modelRootA) != bool(options.modelRootB)) {
        throw std::invalid_argument("Supply both original model BVH roots or neither");
    }

    if (auto const& view = options.candidates) {
        if (view->leafPairCount < 0 || view->leafPairCount == std::numeric_limits<int>::max() ||
            (view->leafPairCount > 0 &&
             (!view->nodeIndicesA || !view->nodeIndicesB || !view->patchLowerBoundsSquared))) {
            throw std::invalid_argument("Incomplete candidate frontier");
        }
    }
}

static int firstHeapLeaf(int triangles) {
    return int(std::bit_floor(unsigned(triangles)));
}

void GlobalDistanceWorkspace::reserveGeometry(int countA, int countB, bool cacheGeometry) {
    m_boxesA.reserve(countA);
    m_boxesB.reserve(countB);
    m_validationCodes.reserve(2 * (size_t(countA) + countB));
    if (cacheGeometry) {
        m_geometryA.reserve(countA);
        m_geometryB.reserve(countB);
    }
}

void GlobalDistanceWorkspace::reserveInitialGroups(int groups) {
    // The trailing zero makes the last exclusive-scan offset the total pair count.
    m_initialCounts.reserve(size_t(groups) + 1);
    m_initialOffsets.reserve(size_t(groups) + 1);
    m_initialLowerBounds.reserve(groups);
}

void GlobalDistanceWorkspace::reserveQueues(int capacity) {
    m_input.reserve(capacity);
    m_sorted.reserve(capacity);
}

void GlobalDistanceWorkspace::reserveTransfers(int capacity) {
    // Tiny queues use the same staging buffers to split one parent into four children.
    size_t count = std::max(capacity, 4);
    m_deviceRecords.reserve(count);
    m_hostRecords.reserve(count);
}

void GlobalDistanceWorkspace::reserve(int trianglesA, int trianglesB, int queueCapacity, int localCandidates) {
    if (trianglesA <= 0 || trianglesA > maxTriangles || trianglesB <= 0 || trianglesB > maxTriangles ||
        queueCapacity <= 0 || localCandidates < 0 || localCandidates == std::numeric_limits<int>::max()) {
        throw std::invalid_argument("Invalid query workspace dimensions");
    }

    reserveGeometry(trianglesA, trianglesB, true);
    m_nodesB.reserve(2 * size_t(firstHeapLeaf(trianglesB)));
    reserveInitialGroups(std::max(trianglesA, localCandidates));
    reserveQueues(queueCapacity);
    reserveTransfers(queueCapacity);
    m_scratch.reserve(
        std::max(
            initializationStorageBytes(trianglesA, trianglesB, localCandidates),
            patchPairQueueStorageBytes(queueCapacity)));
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
    , m_feedback(*std::construct_at(workspace.m_feedback.data()))
    , m_groupCount(options.candidates ? options.candidates->leafPairCount : modelA.triangleCount)
    , m_firstLeafB(firstHeapLeaf(modelB.triangleCount)) {
    m_result.queueCapacity = initialQueueCapacity(options);
}

// Validate every patch before a zero-distance early return. CUDA operations on
// the same stream can reuse the scratch allocation until the next synchronization.
std::optional<DistanceStatus> GlobalDistanceSearch::initializeGeometry() {
    auto& w = m_workspace;
    int countA = m_modelA.triangleCount;
    int countB = m_modelB.triangleCount;
    int count = countA + countB;
    bool cacheGeometry = m_options.candidates.has_value();
    w.reserveGeometry(countA, countB, cacheGeometry);
    w.m_scratch.reserve(
        std::max(
            initializationStorageBytes(countA, countB, m_groupCount),
            patchPairQueueStorageBytes(m_result.queueCapacity)));

    auto* boxesA = w.m_boxesA.data();
    auto* boxesB = w.m_boxesB.data();
    evaluateSurfacePatchBoxes(m_modelA, boxesA, m_stream, cacheGeometry ? w.m_geometryA.data() : nullptr);
    evaluateSurfacePatchBoxes(m_modelB, boxesB, m_stream, cacheGeometry ? w.m_geometryB.data() : nullptr);

    // Reduce per-patch validation into a maximum status and an invalid-patch count.
    auto* codes = w.m_validationCodes.data();
    auto* errors = w.m_modelErrors.data();
    auto* scratch = w.m_scratch.data();
    boxCodesKernel<<<divUp(count, 128), 128, 0, m_stream>>>(countA, countB, boxesA, boxesB, codes, codes + count);
    size_t bytes = w.m_scratch.size();
    CHECK_CUDA(cub::DeviceReduce::Max(scratch, bytes, codes, errors, count, m_stream));
    bytes = w.m_scratch.size();
    CHECK_CUDA(cub::DeviceReduce::Sum(scratch, bytes, codes + count, errors + 1, count, m_stream));
    CHECK_CUDA(cudaMemcpyAsync(
        m_feedback.modelErrors, errors, sizeof(m_feedback.modelErrors), cudaMemcpyDeviceToHost, m_stream));

    // Use the original model roots for the tolerance scale when available.
    auto* scale = w.m_coarseBounds.data() + 1;
    if (m_options.modelRootA) {
        modelScaleKernel<<<1, 1, 0, m_stream>>>(
            m_options.modelRootA, m_options.modelRootB, m_options.relativeTolerance, scale);
    }
    else {
        buildTargetHierarchy();
        auto* rootA = w.m_rootA.data();
        bytes = w.m_scratch.size();
        CHECK_CUDA(
            cub::DeviceReduce::Reduce(
                scratch, bytes, boxesA, rootA, countA, MergeSurfacePatchBoxes{}, emptyBox(), m_stream));
        modelScaleKernel<<<1, 1, 0, m_stream>>>(rootA, m_nodesB + 1, m_options.relativeTolerance, scale);
    }
    CHECK_CUDA(cudaMemcpyAsync(
        m_feedback.scaleAndTolerance, scale, sizeof(m_feedback.scaleAndTolerance), cudaMemcpyDeviceToHost, m_stream));
    CHECK_CUDA(cudaStreamSynchronize(m_stream));

    if (m_feedback.modelErrors[0] != 0) {
        m_result.invalidCount = m_feedback.modelErrors[1];
        return m_feedback.modelErrors[0] == int(PatchPairBoundsStatus::InvalidInput) ? DistanceStatus::InvalidInput
                                                                                     : DistanceStatus::NumericalFailure;
    }
    m_result.modelScale = m_feedback.scaleAndTolerance[0];
    m_result.distanceTolerance = m_feedback.scaleAndTolerance[1];
    if (!std::isfinite(m_result.modelScale) || !std::isfinite(m_result.distanceTolerance)) {
        return DistanceStatus::NumericalFailure;
    }
    return std::nullopt;
}

void GlobalDistanceSearch::buildTargetHierarchy() {
    if (m_nodesB) {
        return;
    }
    m_workspace.m_nodesB.reserve(2 * size_t(m_firstLeafB));
    m_nodesB = m_workspace.m_nodesB.data();

    // Build one-or-two-patch leaves, then merge each internal level up to the root at index 1.
    bvhLeavesKernel<<<divUp(m_firstLeafB, 128), 128, 0, m_stream>>>(
        m_modelB.triangleCount, m_firstLeafB, m_workspace.m_boxesB.data(), m_nodesB);

    for (int firstNode = m_firstLeafB / 2; firstNode > 0; firstNode /= 2) {
        bvhLevelKernel<<<divUp(firstNode, 128), 128, 0, m_stream>>>(firstNode, m_nodesB);
    }
}

void GlobalDistanceSearch::initializeUpperBound() {
    auto& w = m_workspace;
    auto* deviceState = w.m_queueState.data();
    auto& state = m_feedback.state;
    CHECK_CUDA(cudaMemcpyAsync(deviceState, &state, sizeof(state), cudaMemcpyHostToDevice, m_stream));

    // The proposal's coordinates are reusable. Recompute the distance on the surfaces.
    auto const& guess = m_options.initialGuess;
    if (guess.triangleA >= 0 || guess.triangleB >= 0) {
        reevaluateSurfaceDistanceWitness(guess, m_modelA, m_modelB, &deviceState->best, m_stream);
        CHECK_CUDA(
            cudaMemcpyAsync(&state.best, &deviceState->best, sizeof(state.best), cudaMemcpyDeviceToHost, m_stream));
        CHECK_CUDA(cudaStreamSynchronize(m_stream));
        m_result.initialGuessAccepted = std::isfinite(state.best.distance);
        m_result.initialGuessDistance = state.best.distance;
    }

    // A greedy sample can supply an upper bound, but cannot certify a lower bound.
    if (!std::isfinite(state.best.distance)) {
        buildTargetHierarchy();
        int count = std::min(m_modelA.triangleCount, m_result.queueCapacity);
        m_result.peakResidentPairCount = count;
        w.reserveQueues(count);
        auto* pairs = w.m_input.pairs.data();
        seedPairsKernel<<<divUp(count, 128), 128, 0, m_stream>>>(
            count,
            m_modelA.triangleCount,
            m_modelB.triangleCount,
            m_firstLeafB,
            w.m_boxesA.data(),
            w.m_boxesB.data(),
            m_nodesB,
            pairs);

        evaluatePatchPairDistanceBounds(
            count,
            pairs,
            m_modelA,
            m_modelB,
            w.m_input.bounds.data(),
            m_options.fwIterations,
            m_stream,
            false,
            state.best.distance);
        prepareQueue(count, count);
    }
    m_result.closest = state.best;
    m_result.initialUpperBound = state.best.distance;
}

// Count a complete search domain and retain immutable prefix scans for bounded initial-page generation.
void GlobalDistanceSearch::enumerateInitialPairs() {
    auto& workspace = m_workspace;
    m_feedback.lowerBound = m_result.initialUpperBound;
    if (m_groupCount > 0) {
        workspace.reserveInitialGroups(m_groupCount);
        auto* counts = workspace.m_initialCounts.data();
        auto* offsets = workspace.m_initialOffsets.data();
        auto* lower = workspace.m_initialLowerBounds.data();
        auto* raw = workspace.m_localRawCount.data();
        if (m_options.candidates) {
            CHECK_CUDA(cudaMemsetAsync(raw, 0, sizeof(uint64_t), m_stream));
        }
        else {
            buildTargetHierarchy();
        }

        CHECK_CUDA(cudaMemsetAsync(counts + m_groupCount, 0, sizeof(uint64_t), m_stream));
        generateInitialPairs({counts, lower, raw});

        auto* scratch = workspace.m_scratch.data();
        auto* lowerBound = workspace.m_coarseBounds.data();
        size_t tempBytes = workspace.m_scratch.size();
        CHECK_CUDA(cub::DeviceScan::ExclusiveSum(scratch, tempBytes, counts, offsets, m_groupCount + 1, m_stream));
        tempBytes = workspace.m_scratch.size();
        CHECK_CUDA(cub::DeviceReduce::Min(scratch, tempBytes, lower, lowerBound, m_groupCount, m_stream));

        CHECK_CUDA(cudaMemcpyAsync(
            &m_feedback.initialPairCount, offsets + m_groupCount, sizeof(uint64_t), cudaMemcpyDeviceToHost, m_stream));
        CHECK_CUDA(
            cudaMemcpyAsync(&m_feedback.lowerBound, lowerBound, sizeof(Scalar), cudaMemcpyDeviceToHost, m_stream));
        if (m_options.candidates) {
            CHECK_CUDA(cudaMemcpyAsync(
                &m_feedback.localInputPairCount, raw, sizeof(uint64_t), cudaMemcpyDeviceToHost, m_stream));
        }
        CHECK_CUDA(cudaStreamSynchronize(m_stream));
    }

    m_result.initialPairCount = m_feedback.initialPairCount;
    m_result.lowerBound = m_feedback.lowerBound;
    if (m_options.candidates) {
        m_result.localInputPairCount = m_feedback.localInputPairCount;
        m_result.reusedLocalPairCount = m_result.initialPairCount;
        m_result.localPruningInherited = true;
        m_result.inheritedExcludedPairCount =
            uint64_t(m_modelA.triangleCount) * m_modelB.triangleCount - m_result.initialPairCount;
    }

    // Decide whether the initial working capacity is sufficient before allocating full queues.
    if (m_options.adaptiveQueueCapacity && m_result.initialPairCount > uint64_t(m_result.queueCapacity)) {
        m_result.queueCapacity = m_options.queueCapacity;
    }

    m_result.activePairCount = m_result.initialPairCount;
    m_result.pendingPairCount = m_result.initialPairCount;
    m_initialLowerBound = m_result.lowerBound;
}

// Both passes must use the same upper bound. Improving it between pages would
// change which pairs occupy the offsets recorded by the initial prefix scan.
void GlobalDistanceSearch::generateInitialPairs(InitialPairOutput const& output) {
    int blocks = divUp(m_groupCount, 128);
    if (m_options.candidates) {
        localCandidatePairsKernel<<<blocks, 128, 0, m_stream>>>(
            m_modelA.triangleCount,
            m_modelB.triangleCount,
            m_workspace.m_boxesA.data(),
            m_workspace.m_boxesB.data(),
            *m_options.candidates,
            m_result.initialUpperBound,
            output);
    }
    else {
        initialPairsKernel<<<blocks, 128, 0, m_stream>>>(
            m_modelA.triangleCount,
            m_modelB.triangleCount,
            m_firstLeafB,
            m_workspace.m_boxesA.data(),
            m_workspace.m_boxesB.data(),
            m_nodesB,
            m_result.initialUpperBound,
            output);
    }
}

void GlobalDistanceSearch::emitInitialPage(uint64_t begin, uint64_t end, Scalar inheritedLower) {
    InitialPairOutput output{};
    output.offsets = m_workspace.m_initialOffsets.data();
    output.pairs = m_workspace.m_input.pairs.data();
    output.bounds = m_workspace.m_input.bounds.data();
    output.begin = begin;
    output.end = end;
    output.inheritedLower = inheritedLower;
    generateInitialPairs(output);
}

Result refineDistanceBounds(
    ModelData const& modelA,
    ModelData const& modelB,
    GlobalDistanceOptions const& options,
    cudaStream_t stream,
    GlobalDistanceWorkspace* workspace) {
    auto const started = std::chrono::steady_clock::now();
    validateGlobalDistanceInput(modelA, modelB, options);

    // Keep one-shot workspace destruction inside the CPU timing interval.
    Result result;
    if (workspace) {
        result = GlobalDistanceSearch(modelA, modelB, options, stream, *workspace).run();
    }
    else {
        GlobalDistanceWorkspace temporary;
        result = GlobalDistanceSearch(modelA, modelB, options, stream, temporary).run();
    }

    result.globalTimeMs = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - started).count();
    result.totalTimeMs = result.globalTimeMs;
    return result;
}
