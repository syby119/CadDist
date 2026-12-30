#pragma once

#include "Type.h"
#include "Query/LocalCandidateView.h"
#include "Query/SurfaceDistanceWitness.h"
#include "Gpu/Buffer/Buffer.h"
#include "Gpu/Timer.h"

#include <limits>

// Leave room for rounding the final launch up to a whole block.
inline constexpr int localDistanceBlockSize = 128;
inline constexpr size_t maxLocalSlots = size_t(std::numeric_limits<int>::max()) - (localDistanceBlockSize - 1);

// Compact device proposal for block reductions. The score may come from a
// saved float vertex, so refinement reevaluates the parameters on the surface.
struct LocalDistanceWitness {
    Scalar distance2 = std::numeric_limits<Scalar>::infinity();
    int triangleA = -1;
    int triangleB = -1;
    Scalar2 baryA{};
    Scalar2 baryB{};
};

struct LocalDistanceWitnessState {
    LocalDistanceWitness best{};
    int lock = 0;
    // Used only to prune the traversal and local FW work. It can differ
    // from best.distance2 when saved vertices and surface evaluations differ.
    Scalar upper2;
};

struct LocalCandidates {
    LocalCandidateView coverage;
    SurfaceDistanceWitness initialGuess;
    float gpuTimeMs;
};

class LocalDistanceWorkspace {
public:
    // Each pair of leaves contains at most four triangle pairs.
    static constexpr size_t maxCandidateCapacity = maxLocalSlots / 4;
    void reserve(size_t candidates);

    // DistanceQueryApp supplies OBBs for all triangles and orders the models
    // by increasing triangle count. The returned view borrows this workspace.
    LocalCandidates findCandidates(ModelData const& modelA, ModelData const& modelB);

private:
    struct Frontier {
        gpu::Buffer<int> nodesA, nodesB;
        gpu::Buffer<float> lowerBoundsSquared;
        Bvtt reserve(size_t candidates);
    };

    // Grow only the output frontier while the traversal reads the input.
    Frontier m_frontiers[2];
    gpu::Buffer<float> m_patchLowerBoundsSquared;
    gpu::Buffer<int, 1> m_frontierCount;
    gpu::Buffer<LocalDistanceWitnessState, 1> m_witness;
    gpu::Timer m_timer;
};
