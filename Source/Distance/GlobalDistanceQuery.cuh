#pragma once

#include "Type.h"
#include "Query/GlobalDistanceOptions.h"
#include "Query/MixResult.h"
#include "Query/GlobalDistanceTaskBacklog.h"
#include "PatchPairQueue.cuh"
#include "SurfacePatchBounds.cuh"
#include "Gpu/Buffer/Buffer.h"
#include "Gpu/Buffer/PinnedBuffer.h"
#include "Gpu/Timer.h"

#include <cstdint>

// Transfer record used by the workspace's pinned GPU-to-CPU feedback buffer.
struct GlobalDistanceHostFeedback {
    // Queue status, counters and the best feasible parameter witness.
    PatchPairQueueState state;

    // Final basis-reevaluated Cartesian witness.
    SurfaceDistanceWitness checkedWitness;

    // Model scale D and absolute distance tolerance tau.
    Scalar scaleAndTolerance[2];

    // Lower-bound reduction and initial candidate enumeration.
    Scalar lowerBound;
    uint64_t initialPairCount;

    // Maximum validation status and number of invalid patches.
    int modelErrors[2];

    // Valid, box-pruned and selected Local seed records.
    int localSeedCounts[3];

    // Retained Local candidates, real input pairs and their lower envelope.
    uint64_t localCandidateCount;
    uint64_t localInputPairCount;
    Scalar localCandidateLower;

    // Four-child fallback for logical queue capacities smaller than four.
    SurfacePatchPair children[4];
    PatchPairSplitDecision decision;
};

// Owns reusable device/pinned buffers, CUDA events and host overflow storage.
// Dynamic buffers retain capacity; fixed-size buffers allocate on construction.
// Queries reset search state and rebuild geometric data. Use one workspace per
// concurrently executing query.
class GlobalDistanceWorkspace {
public:
    GlobalDistanceWorkspace() = default;
    ~GlobalDistanceWorkspace() noexcept = default;

    GlobalDistanceWorkspace(GlobalDistanceWorkspace&&) noexcept = default;
    GlobalDistanceWorkspace& operator=(GlobalDistanceWorkspace&&) noexcept = default;

    void reserve(int trianglesA, int trianglesB, int queueCapacity, int localCandidates = 0);

private:
    // Conservative boxes for every base patch, in model BVH order.
    gpu::Buffer<SurfacePatchBox> m_patchBoxesABuffer;
    gpu::Buffer<SurfacePatchBox> m_patchBoxesBBuffer;

    // Basis-evaluated chord vertices and deviation bounds for initial pairs.
    gpu::Buffer<SurfacePatchGeometry> m_patchGeometryABuffer;
    gpu::Buffer<SurfacePatchGeometry> m_patchGeometryBBuffer;

    // B-model search hierarchy and A-model root for fallback scale computation.
    gpu::Buffer<SurfacePatchBox> m_hierarchyNodesBBuffer;
    gpu::Buffer<SurfacePatchBox, 1> m_rootA;

    // Per-patch validation statuses and invalid-patch flags.
    gpu::Buffer<int> m_validationCodesBuffer;

    // Maximum validation status and invalid-patch count.
    gpu::Buffer<int, 2> m_modelErrors;

    // Sorted Local coverage keys and offsets into their expanded patch pairs.
    gpu::Buffer<uint64_t> m_localCandidateKeysBuffer;
    gpu::Buffer<uint64_t> m_localCandidateOffsetsBuffer;

    // Real Local input pair count, before Global culling.
    gpu::Buffer<uint64_t, 1> m_localRawCount;

    // Valid, box-pruned and selected Local seed counts.
    gpu::Buffer<int, 3> m_localSeedCounts;

    // Counts and prefix offsets for initial candidate enumeration.
    gpu::Buffer<uint64_t> m_initialPairCountsBuffer;
    gpu::Buffer<uint64_t> m_initialPairOffsetsBuffer;

    // Per-group lower bounds reduced into the initial global interval.
    gpu::Buffer<Scalar> m_initialLowerBoundsBuffer;

    // Initial lower bound, model scale D and absolute tolerance tau.
    gpu::Buffer<Scalar, 3> m_coarseBounds;

    // Resident B&B regions and bounds; ping-pong buffers retain their capacity.
    gpu::Buffer<SurfacePatchPair> m_patchPairsBuffer[2];
    gpu::Buffer<PatchPairDistanceBounds> m_pairBoundsBuffer[2];

    // Queue incumbent, active counts and refinement status.
    gpu::Buffer<PatchPairQueueState, 1> m_queueState;

    // Feasible witness validation.
    gpu::Buffer<SurfaceDistanceWitness, 1> m_checkedWitness;

    // Shared queue-key/index scratch and sequential CUB work areas.
    gpu::Buffer<unsigned char> m_cubScratchBuffer;

    // One pinned GPU-to-CPU feedback record, reused by every query phase.
    gpu::PinnedBuffer<GlobalDistanceHostFeedback, 1> m_feedback;

    // Device/pinned staging for spilling and resuming task records.
    gpu::Buffer<GlobalDistanceTask> m_deviceRecordsBuffer;
    gpu::PinnedBuffer<GlobalDistanceTask> m_hostRecordsBuffer;

    // Host overflow and implicit pages; recycled batches keep their capacity.
    GlobalDistanceTaskBacklog m_backlog;

    // Four-child fallback when the logical resident capacity is smaller than four.
    gpu::Buffer<PatchPairRefinementMetrics, 1> m_splitMetrics;
    gpu::Buffer<SurfacePatchPair, 4> m_splitChildren;
    gpu::Buffer<PatchPairSplitDecision, 1> m_splitDecision;

    gpu::Timer m_timer;

private:
    friend class GlobalDistanceSearch;
};

// Synchronous query on stream; model arrays remain owned by the caller.
// Triangle data must share one BVH order. The independent path does not use
// saved mesh/OBB/BVH bounds for pruning. The inherited Local path additionally requires its
// supplied OBB lower bounds and excluded-region coverage to be valid.
// Initialization builds Scalar-precision surface boxes, and a B hierarchy only
// when greedy seeding, full coverage traversal or fallback scaling needs it.
// It accounts for every base triangle pair (or inherits Local's coverage), and
// then refines both sides with the CUB queue. Initial pages are implicit and
// adaptive overflow is retained in host batches; both participate in the global
// lower bound. Bounds require smooth surfaces
// and valid saved derivative bounds, under the existing NURBS evaluation
// floating-point contract. Only Converged establishes the requested tolerance;
// resource and precision limits retain a covering, unresolved distance interval.
MixResult refineDistanceBounds(
    ModelData const& modelA,
    ModelData const& modelB,
    GlobalDistanceOptions const& options = {},
    cudaStream_t stream = nullptr,
    GlobalDistanceWorkspace* workspace = nullptr);
