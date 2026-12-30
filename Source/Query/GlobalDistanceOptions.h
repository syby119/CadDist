#pragma once

#include "LocalCandidateView.h"
#include "Query/Options.h"
#include "Query/SurfaceDistanceWitness.h"

#include <algorithm>
#include <optional>

// Reservation and the first query must choose the same working set.
inline int initialQueueCapacity(Options const& options) noexcept {
    constexpr int initialCapacity = 1 << 18;
    return options.adaptiveQueueCapacity ? std::min(options.queueCapacity, initialCapacity) : options.queueCapacity;
}

// Private handoff from candidate generation to refinement.
struct GlobalDistanceOptions : Options {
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

    // The full surviving BVH frontier, including pairs skipped by local FW.
    // An empty frontier means every pair was pruned. No frontier means the
    // candidate stage failed and refinement must traverse the entire domain.
    std::optional<LocalCandidateView> candidates;
};
