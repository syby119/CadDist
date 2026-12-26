#pragma once

#include "Type.h"

#include <cstdint>

// Borrowed device arrays from one Local query. Counts define valid prefixes;
// the cache keeps ownership and must outlive the synchronous Global query.
struct LocalCandidateView {
    // Complete broad-phase leaf-pair coverage, before OBB/FW rejection.
    uint64_t const* leafPairKeys = nullptr;
    int leafPairCount = 0;
    // Four squared patch-pair OBB bounds per leaf pair; padding slots are -1.
    float const* patchLowerBoundsSquared = nullptr;

    // Optional per-block shortlist; it improves U but does not cover the model.
    int2 const* shortlistPairs = nullptr;
    int shortlistCount = 0;
};
