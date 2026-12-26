#pragma once

#include "Type.h"
#include "Query/LocalDistanceResult.h"
#include "Query/LocalDistanceOptions.h"
#include "Query/LocalCandidateView.h"
#include "Query/SurfaceDistanceWitness.h"
#include "Gpu/Buffer/Buffer.h"
#include "Gpu/Timer.h"

// Local's shared incumbent and counters use the selected query precision.
struct LocalDistanceRefinementState {
    Scalar min2;

    int solvedCount;
    int prunedCount;
};

struct LocalDistanceWitnessState {
    LocalDistanceWitness best{};

    int lock = 0;
};

class LocalDistanceWorkspace;

// Local-to-Global candidates, cached box distances and optional per-block shortlist.
// Reusable GPU buffers with retained capacity; counts specify valid entries.
// Arrays stay on the device; empty shortlist blocks use (-1, -1).
class LocalCandidateCache {
public:
    LocalCandidateCache() = default;
    ~LocalCandidateCache() noexcept;

    LocalCandidateCache(LocalCandidateCache&&) noexcept = default;
    LocalCandidateCache& operator=(LocalCandidateCache&&) noexcept = default;

    void reserve(size_t candidates, size_t slots);
    void clear() noexcept;
    void reset() noexcept;

    LocalCandidateView view() const noexcept;

private:
    // Complete broad-phase leaf pairs: A/B heap-node indices in the high/low 32 bits.
    gpu::Buffer<uint64_t> m_leafPairKeysBuffer;

    // Four squared patch-pair box distances per leaf pair; unused slots are -1.
    gpu::Buffer<float> m_patchLowerBoundsSquaredBuffer;

    // One triangle pair per narrow-phase block, selected by the smallest box-distance bound.
    gpu::Buffer<int2> m_shortlistPairsBuffer;

    // Valid key count on the CPU, independent of reserved buffer capacity.
    int m_leafPairCount = 0;

    // Valid shortlist length on the CPU, including (-1, -1) placeholders.
    int m_shortlistCount = 0;

private:
    friend void findLocalCandidates(
        ModelData const&,
        ModelData const&,
        LocalDistanceResult&,
        LocalDistanceOptions const&,
        LocalCandidateCache*,
        LocalDistanceWorkspace*,
        bool);
};

// Use one workspace per concurrent query. Reserve before timing repeated calls;
// larger candidate sets grow it on demand without discarding the retained capacity.
class LocalDistanceWorkspace {
public:
    LocalDistanceWorkspace();
    ~LocalDistanceWorkspace() noexcept;

    LocalDistanceWorkspace(LocalDistanceWorkspace&&) noexcept = default;
    LocalDistanceWorkspace& operator=(LocalDistanceWorkspace&&) noexcept = default;

    void reserve(size_t candidates);

private:
    // Reusable BVTT ping-pong buffers with retained capacity; frontier counts specify valid entries.
    gpu::Buffer<int> m_nodeIndicesABuffer[2];
    gpu::Buffer<int> m_nodeIndicesBBuffer[2];
    gpu::Buffer<float> m_boxDistanceSquaredBuffer[2];

    // Broad-phase threshold and output count.
    gpu::Buffer<float, 1> m_upperDistanceSquared;
    gpu::Buffer<int, 1> m_frontierCount;

    // Local refinement and feasible witness.
    gpu::Buffer<LocalDistanceRefinementState, 1> m_refinementState;
    gpu::Buffer<LocalDistanceWitnessState, 1> m_witness;
    gpu::Buffer<SurfaceDistanceWitness, 1> m_checkedWitness;

    gpu::Timer m_timer;

private:
    void releaseFrontiers() noexcept;

    Bvtt reserveFrontier(int index, size_t candidates);

    friend void findLocalCandidates(
        ModelData const&,
        ModelData const&,
        LocalDistanceResult&,
        LocalDistanceOptions const&,
        LocalCandidateCache*,
        LocalDistanceWorkspace*,
        bool);
};

// Mix skips Cartesian output for its intermediate Local result. With
// evaluatePoints=false, distanceSquared and pointA/B remain unset; parameter
// witnesses, candidates, counters and timing remain available.
void findLocalCandidates(
    ModelData const& modelA,
    ModelData const& modelB,
    LocalDistanceResult& result,
    LocalDistanceOptions const& options = {},
    LocalCandidateCache* candidateCache = nullptr,
    LocalDistanceWorkspace* workspace = nullptr,
    bool evaluatePoints = true);
