#pragma once

// Seeds select the first vertex of each BVH-ordered patch. Every query returns
// a feasible surface-point pair independently of its internal pruning threshold.
struct LocalDistanceOptions {
    int seedTriangleA = 0;
    int seedTriangleB = 0;
};
