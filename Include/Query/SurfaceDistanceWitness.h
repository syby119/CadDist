#pragma once

#include "Type.h"

#include <cmath>
#include <limits>

// A feasible surface-point pair identified in the original patch coordinates.
struct SurfaceDistanceWitness {
    Scalar distance = std::numeric_limits<Scalar>::infinity();

    int triangleA = -1;
    int triangleB = -1;

    // Coordinates in the original BVH-ordered triangles' barycentric charts.
    Scalar2 baryA{};
    Scalar2 baryB{};

    // Populated by reevaluateSurfaceDistanceWitness, using the original
    // B-spline controls. Queue updates only maintain the parameters above;
    // reevaluate before reading these Cartesian output fields.
    Scalar distanceSquared = std::numeric_limits<Scalar>::infinity();
    Scalar3 pointA{NAN, NAN, NAN};
    Scalar3 pointB{NAN, NAN, NAN};
};
