#pragma once

#include "Type.h"

#include <cmath>
#include <limits>

// A Local proposal; its cached/file-space score must be reevaluated before
// it becomes a Global upper bound. Coordinates refer to the BVH-ordered UVs.
struct LocalDistanceWitness {
    Scalar distance2 = std::numeric_limits<Scalar>::infinity();
    int triangleA = -1;
    int triangleB = -1;
    Scalar2 baryA{};
    Scalar2 baryB{};
};

struct LocalDistanceResult {
    // Squared separation of the returned surface points. Their order follows
    // the internal models and need not match the original input file order.
    Scalar distanceSquared = std::numeric_limits<Scalar>::infinity();
    Scalar3 pointA{NAN, NAN, NAN};
    Scalar3 pointB{NAN, NAN, NAN};

    float gpuTimeMs = 0;

    // Actual triangle pairs solved or rejected by the narrow-phase distance bound.
    // Padding slots are excluded. UV degeneracy is checked after distance pruning,
    // so a pair rejected there contributes to neither count.
    int narrowPhaseSolvedCount = 0;
    int narrowPhasePrunedCount = 0;

    // Internal proposal retained for Mix initialization and diagnostics.
    LocalDistanceWitness witness{};
};
