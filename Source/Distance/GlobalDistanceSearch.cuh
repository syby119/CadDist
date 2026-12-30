#pragma once

#include "GlobalDistanceQuery.cuh"

#include <cstdint>
#include <limits>
#include <optional>

struct InitialPairOutput;

// One synchronous query. The models and workspace outlive this controller.
// The workspace owns every allocation, including the pinned feedback record.
class GlobalDistanceSearch {
public:
    GlobalDistanceSearch(
        ModelData const& modelA,
        ModelData const& modelB,
        GlobalDistanceOptions const& options,
        cudaStream_t stream,
        GlobalDistanceWorkspace& workspace);

    GlobalDistanceSearch(GlobalDistanceSearch const&) = delete;
    GlobalDistanceSearch& operator=(GlobalDistanceSearch const&) = delete;
    Result run();

private:
    ModelData const& m_modelA;
    ModelData const& m_modelB;
    GlobalDistanceOptions const& m_options;
    cudaStream_t m_stream;
    GlobalDistanceWorkspace& m_workspace;
    GlobalDistanceHostFeedback& m_feedback;
    Result m_result;

    // One group per surviving leaf pair or, on fallback, per triangle in A.
    int const m_groupCount;
    int const m_firstLeafB;
    SurfacePatchBox* m_nodesB = nullptr; // Non-null once this query has built B's hierarchy.

    // Coverage consists of ungenerated pages, saved batches, the resident
    // queue and the lower envelope of all regions retired by tolerance.
    uint64_t m_nextInitialPair = 0;
    Scalar m_initialLowerBound = 0;
    Scalar m_retiredLowerBound = std::numeric_limits<Scalar>::infinity();
    Scalar m_currentLowerBound = std::numeric_limits<Scalar>::infinity();
    int m_currentCount = 0;

    // Geometry validation, feasible starting witness and frozen prefix scan.
    std::optional<DistanceStatus> initializeGeometry();
    void buildTargetHierarchy();
    void initializeUpperBound();
    void enumerateInitialPairs();
    void generateInitialPairs(InitialPairOutput const& output);
    void emitInitialPage(uint64_t begin, uint64_t end, Scalar inheritedLower);

    // Screen every oversized page before spending the subdivision budget.
    DistanceStatus search();
    std::optional<DistanceStatus> screenInitialPages();
    void loadInitialPage();
    void loadPendingBatch();
    DistanceStatus refineRegions();
    void evaluateCurrentRegions(int budget, bool cachedRoot = false);
    void prepareQueue(int count, int capacity, int maxSplits = 0, Scalar tolerance = 0);
    void updateGlobalInterval();
    void updateResidentBounds();
    void clearResidentQueue();
    std::optional<DistanceStatus> checkQueue();

    // Preserve coverage under memory pressure, even for capacities below four.
    bool handleCapacityLimit();
    void spillRecords(GlobalDistanceTask const* records, int count);
    GlobalDistanceTask* downloadSortedRecords(int begin, int count);
    void uploadPendingRecords(int count);

    // Only a reevaluated Cartesian witness can certify the final result.
    SurfaceDistanceWitness const& checkWitness();
    bool certifyFromFeasibleUpper();
    void publishWitness();
};
