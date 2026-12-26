#pragma once

#include "GlobalDistanceQuery.cuh"

#include <cstddef>
#include <cstdint>
#include <limits>

// Borrowed Local coverage used to enumerate initial pairs and, when requested, their complement.
struct LocalCandidateCoverage {
    // Sorted keys encode A/B triangle indices or BVH leaf indices in their high/low 32 bits.
    uint64_t const* keys = nullptr;
    int count = 0;

    // A's first heap leaf, needed to map a base patch back to its Local leaf key.
    int firstLeafA = 1;
    bool triangles = false;

    // Optional cached squared OBB bounds: one per triangle key or four per leaf-pair key.
    float const* lower2 = nullptr;
};

// Per-query host control. The workspace retains allocation capacity; this object
// starts a fresh search and tracks its covering interval. Device and pinned storage
// remain owned by the workspace or the caller's Local candidate cache.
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

    MixResult run();

private:
    // Model descriptors copy pointers; model arrays, options and workspace outlive this search.
    ModelData const m_modelA;
    ModelData const m_modelB;
    GlobalDistanceOptions const& m_options;
    cudaStream_t m_stream;
    GlobalDistanceWorkspace& m_workspace;

    // Published interval, witness and query statistics.
    MixResult m_result;

    // finish() has synchronized feedback; exceptional cleanup must still drain the stream.
    bool m_completed = false;

    // Input key count and logical resident capacity, independent of retained buffer sizes.
    int m_localCandidateCount;
    int m_queueCapacity;

    // Base-patch leaf mapping and complete Local coverage, separate from optional upper-bound seeds.
    int m_firstLeafB = 1;
    LocalCandidateCoverage m_localCoverage{};

    // Frozen enumeration bounds: later improvements to U must not change initial page numbering.
    Scalar m_initialUpperBound = 0;
    Scalar m_initialLowerBound = 0;

    // First ungenerated initial pair and number of pairs retained in host batches/pages.
    uint64_t m_nextInitialPair = 0;
    uint64_t m_pendingHostPairs = 0;

    // Real lower envelope of tolerance-retired regions across all rounds and resumed batches.
    Scalar m_retiredLowerBound = std::numeric_limits<Scalar>::infinity();

    // Current batch lower bound, or infinity when no resident batch contributes coverage.
    Scalar m_currentLowerBound = std::numeric_limits<Scalar>::infinity();

    // Input prefix in queue [0], and surviving resident count after the latest queue preparation.
    int m_currentCount = 0;
    int m_activeCount = 0;

    // A batch has been loaded for adaptive refinement; initial screening alone does not set this flag.
    bool m_hasCurrentQueue = false;

    // Buffer pointers below borrow workspace storage and are bound as each query phase needs them.

    // Conservative AABBs for all base patches.
    SurfacePatchBox* m_boxesA = nullptr;
    SurfacePatchBox* m_boxesB = nullptr;

    // Cached basis-evaluated chord vertices and deviations for initial root-pair screening.
    SurfacePatchGeometry* m_geometryA = nullptr;
    SurfacePatchGeometry* m_geometryB = nullptr;

    // Auxiliary B hierarchy and A root, built only when the query needs them.
    SurfacePatchBox* m_nodesB = nullptr;
    SurfacePatchBox* m_rootA = nullptr;

    // Per-patch status/invalid flags, followed by their reduced maximum status and invalid count.
    int* m_modelCodes = nullptr;
    int* m_modelErrors = nullptr;

    // Workspace copy of sorted Local keys, expansion offsets and pre-culling patch-pair count.
    // Inherited pruning can borrow keys directly through m_localCoverage instead.
    uint64_t* m_sortedLocalKeys = nullptr;
    uint64_t* m_localOffsets = nullptr;
    uint64_t* m_localRawCount = nullptr;

    // Optional seed counters: valid, box-pruned and selected pairs.
    int* m_localSeedCounts = nullptr;

    // Shared enumeration counts/minima and retained fallback offsets; Local offsets remain separate.
    uint64_t* m_pairCounts = nullptr;
    uint64_t* m_pairOffsets = nullptr;
    Scalar* m_regionLowerBounds = nullptr;

    // Three scalars: fallback L, D (later reused for Local L), and absolute tolerance tau.
    Scalar* m_coarseBounds = nullptr;

    // Paired region/bound arrays: [0] input or next round; [1] compacted and sorted work.
    SurfacePatchPair* m_pairs[2]{};
    PatchPairDistanceBounds* m_bounds[2]{};

    // Device-side incumbent, current-batch lower bounds, counters and queue status.
    PatchPairQueueState* m_deviceState = nullptr;

    // Basis-reevaluated witness used for certification checks and final Cartesian output.
    SurfaceDistanceWitness* m_checkedWitness = nullptr;

    // Sequential CUB operations and queue sorting arrays share this byte workspace.
    void* m_storage = nullptr;
    size_t m_storageBytes = 0;

    // Pinned host record for query feedback; synchronize m_stream before reading GPU outputs.
    GlobalDistanceHostFeedback* m_feedback = nullptr;

    // Packed pair/bound staging for transfers between resident queues and the workspace's host backlog.
    GlobalDistanceTask* m_deviceRecords = nullptr;
    GlobalDistanceTask* m_hostRecords = nullptr;

    // Four-child fallback for logical queue capacities smaller than four.
    PatchPairRefinementMetrics* m_splitMetrics = nullptr;
    SurfacePatchPair* m_splitChildren = nullptr;
    PatchPairSplitDecision* m_splitDecision = nullptr;

private:
    // Stage and capacity handlers return true to continue, or false after setting m_result.status.
    // All CUDA work is ordered on m_stream.
    bool initializeGeometry();
    bool initializeUpperBound();
    bool enumerateInitialPairs();
    void prepareResidentQueue();
    bool scanInitialPages();
    MixResult refineRegions();

    // Initial geometry hierarchy and implicit candidate-page generation.
    void buildTargetHierarchy();
    void emitInitialPage(uint64_t begin, uint64_t end, Scalar inheritedLower);

    // Resident queue allocation, regional evaluation and overflow handling.
    void reserveResidentQueues(int capacity);
    void evaluateCurrentRegions(int budget, bool cachedRoot = false);
    bool handleCapacityLimit();

    // Combine resident, ungenerated, pending and retired coverage into the global interval.
    bool regionMeetsTolerance(Scalar lower);
    void updateGlobalInterval();
    bool certifyFromFeasibleUpper();

    // Transfer staging and persistent host-batch storage.
    void reserveTransferBuffers();
    void savePendingRecords(GlobalDistanceTask const* records, int length, bool adaptive = true);
    void downloadSortedRecords(int begin, int length);
    void uploadPendingRecords(int length);

    // Publish a verified witness and stop, or drain pending work after an exception.
    MixResult finish(DistanceStatus status);
    void release() noexcept;
};
