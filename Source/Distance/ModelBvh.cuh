#pragma once

#include "Type.h"

// Triangle range [start, end) covered by a leaf in the balanced model BVH.
__host__ __device__ void getBvhLeafTriangleRange(int leafIndex, int depth, int triangleCount, int& start, int& end);

void buildModelBvh(
    int numTri,
    float3 const* vtxs,
    Scalar2 const* uvs,
    BV const* bvs,
    int const* triangleToSurface,
    Scalar3 const* secondDerivativeBounds,
    int& depth,
    AlignedBox*& d_bvh,
    float3*& d_vtxs,
    Scalar2*& d_uvs,
    BV*& d_bvs,
    int*& d_triangleToSurface,
    Scalar3*& d_secondDerivativeBounds);
