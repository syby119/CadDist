#pragma once

#include "Type.h"
#include "Query/LocalCandidateView.h"
#include "Query/SurfaceDistanceWitness.h"
#include "Gpu/Buffer/Buffer.h"
#include "Gpu/Timer.h"

#include <limits>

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
    void reserve(size_t candidates);

    // DistanceQueryApp supplies OBBs for all triangles and orders the models
    // by increasing triangle count. The returned view borrows this workspace.
    LocalCandidates findCandidates(ModelData const& modelA, ModelData const& modelB);

private:
    Bvtt reserveFrontier(int index, size_t candidates);

    // Alternate input and output so growth never invalidates the current input.
    gpu::Buffer<int> m_nodeIndicesABuffer[2];
    gpu::Buffer<int> m_nodeIndicesBBuffer[2];
    gpu::Buffer<float> m_boxDistanceSquaredBuffer[2];
    gpu::Buffer<float> m_patchLowerBoundsSquared;
    gpu::Buffer<int, 1> m_frontierCount;
    gpu::Buffer<LocalDistanceWitnessState, 1> m_witness;
    gpu::Timer m_timer;
};
