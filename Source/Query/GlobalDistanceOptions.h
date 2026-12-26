#pragma once

#include "Query/MixOptions.h"
#include "Query/SurfaceDistanceWitness.h"

// Private handoff between the two stages of Mix.
struct GlobalDistanceOptions : MixOptions {
    // Optional device pointers to the original model BVH roots (not the arrays).
    // Supply both or neither. They define only the tolerance scale, independently
    // of derivative padding; Global still computes its own regional bounds.
    // Without these roots, the low-level API uses its rebuilt surface roots.
    AlignedBox const* modelRootA = nullptr;
    AlignedBox const* modelRootB = nullptr;

    // Optional point-pair proposal in BVH triangle order. Its distance is ignored:
    // Global validates the coordinates and recomputes a feasible upper bound.
    // A valid proposal replaces greedy initialization; invalid ones fall back.
    SurfaceDistanceWitness initialGuess{};

    // Optional device shortlist of BVH-ordered triangle-index pairs selected
    // from Local narrow phase. Invalid indices are ignored. Global prunes with
    // its own conservative boxes and current feasible upper bound before FW.
    // This improves the upper bound only; full candidate coverage is rebuilt.
    // The caller owns this array until refineDistanceBounds returns.
    int2 const* localSeedPairs = nullptr;
    int localSeedPairCount = 0;

    // Complete Local narrow-phase input, before Local OBB/FW rejection. Keys
    // pack A in the high 32 bits and B in the low 32 bits. Leaf indices refer
    // to the canonical balanced heap over the BVH-ordered triangles.
    // Global either audits their complement or inherits Local's exclusions,
    // as selected by inheritLocalPruning below.
    bool useLocalCandidates = false;
    uint64_t const* localCandidateKeys = nullptr;
    int localCandidateCount = 0;
    bool localCandidatesAreTriangles = false;

    // Inherit Local's complete broad-phase coverage and cached per-slot OBB
    // lower bounds. These bounds must cover the actual surface patches, and
    // Local's discarded regions must have been pruned with feasible uppers.
    // Keys must be unique; their order matches lower2 (four slots per leaf).
    bool inheritLocalPruning = false;
    float const* localCandidateLower2 = nullptr;
};
