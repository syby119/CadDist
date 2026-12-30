#pragma once

#include "Type.h"
#include "Query/GlobalDistanceOptions.h"
#include "Query/Result.h"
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

    // Real patch pairs in the frontier before filtering with the verified upper bound.
    uint64_t localInputPairCount;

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
    void reserve(int trianglesA, int trianglesB, int queueCapacity, int localCandidates = 0);

private:
    struct RegionQueue {
        gpu::Buffer<SurfacePatchPair> pairs;
        gpu::Buffer<PatchPairDistanceBounds> bounds;

        void reserve(size_t capacity) {
            pairs.reserve(capacity);
            bounds.reserve(capacity);
        }
    };

    // Base patch data in BVH order. Only candidate screening needs chord geometry.
    gpu::Buffer<SurfacePatchBox> m_boxesA, m_boxesB;
    gpu::Buffer<SurfacePatchGeometry> m_geometryA, m_geometryB;
    gpu::Buffer<SurfacePatchBox> m_nodesB;
    gpu::Buffer<SurfacePatchBox, 1> m_rootA;

    // Per-patch status codes and invalid flags, reduced to two scalars.
    gpu::Buffer<int> m_validationCodes;
    gpu::Buffer<int, 2> m_modelErrors;

    // Count and replay candidate pages using the same prefix offsets.
    gpu::Buffer<uint64_t, 1> m_localRawCount;
    gpu::Buffer<uint64_t> m_initialCounts, m_initialOffsets;
    gpu::Buffer<Scalar> m_initialLowerBounds;
    gpu::Buffer<Scalar, 3> m_coarseBounds; // lower bound, model scale, absolute tolerance

    // Compaction sorts the input into a separate queue. Expansion writes back to the input.
    RegionQueue m_input, m_sorted;
    gpu::Buffer<PatchPairQueueState, 1> m_queueState;
    gpu::Buffer<SurfaceDistanceWitness, 1> m_checkedWitness;
    gpu::Buffer<unsigned char> m_scratch;
    gpu::PinnedBuffer<GlobalDistanceHostFeedback, 1> m_feedback;

    // Stage a single transfer at a time. Host batches outlive the staging storage.
    gpu::Buffer<GlobalDistanceTask> m_deviceRecords;
    gpu::PinnedBuffer<GlobalDistanceTask> m_hostRecords;
    GlobalDistanceTaskBacklog m_backlog;

    // Four-child fallback when the logical resident capacity is smaller than four.
    gpu::Buffer<PatchPairRefinementMetrics, 1> m_splitMetrics;
    gpu::Buffer<SurfacePatchPair, 4> m_splitChildren;
    gpu::Buffer<PatchPairSplitDecision, 1> m_splitDecision;
    gpu::Timer m_timer;

    void reserveGeometry(int countA, int countB, bool cacheGeometry);
    void reserveInitialGroups(int groups);
    void reserveQueues(int capacity);
    void reserveTransfers(int capacity);
    friend class GlobalDistanceSearch;
};

// Synchronous query on stream; model arrays remain owned by the caller.
// Both models and the optional candidate frontier must share BVH order.
// A supplied frontier must cover every pair not excluded by a valid box bound.
// Initialization builds Scalar-precision surface boxes, and a B hierarchy only
// when greedy seeding, full coverage traversal or fallback scaling needs it.
// It accounts for every base triangle pair (or inherits Local's coverage), and
// then refines both sides with the CUB queue. Initial pages are implicit and
// adaptive overflow is retained in host batches; both participate in the global
// lower bound. Bounds require smooth surfaces
// and valid saved derivative bounds, under the existing NURBS evaluation
// floating-point contract. Only Converged establishes the requested tolerance;
// resource and precision limits retain a covering, unresolved distance interval.
Result refineDistanceBounds(
    ModelData const& modelA,
    ModelData const& modelB,
    GlobalDistanceOptions const& options = {},
    cudaStream_t stream = nullptr,
    GlobalDistanceWorkspace* workspace = nullptr);
