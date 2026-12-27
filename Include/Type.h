#pragma once

#include <cuda_runtime.h>
#include <GGM/Auxilary/AlignedBox.h>
#include <GGM/Auxilary/OrientedBox.h>
#include <GGM/Surface/RationalBsplineSurface.h>
#include <cstdint>

#ifndef CADDIST_USE_DOUBLE
#define CADDIST_USE_DOUBLE 0
#endif

// Preserve the 16-byte alignment of homogeneous points in host and device buffers.
#if CUDART_VERSION >= 13000
using Double4 = double4_16a;
#else
using Double4 = double4;
#endif

#if CADDIST_USE_DOUBLE
using Scalar = double;
using Scalar2 = double2;
using Scalar3 = double3;
using Scalar4 = Double4;
using ScalarBits = uint64_t;
#else
using Scalar = float;
using Scalar2 = float2;
using Scalar3 = float3;
using Scalar4 = float4;
using ScalarBits = uint32_t;
#endif

using AlignedBox = ggm::TAlignedBox<float3>;
using OrientedBox = ggm::TOrientedBox<float3>;
using NurbsSurface = ggm::TRationalBsplineSurface<Scalar4, Scalar3>;

using BV = OrientedBox;

// Counts and device arrays for one model, all in the same BVH patch ordering.
// This structure does not allocate or release memory. DistanceQueryApp manages
// its model allocations; low-level callers keep their arrays alive until return.
struct ModelData {
    // BVH and spatial patch data.
    AlignedBox* bvh = nullptr;
    float3* vertices = nullptr;
    BV* bvs = nullptr;
    int bvhDepth = 0;

    // NURBS surfaces.
    NurbsSurface** surfaces = nullptr;
    int surfaceCount = 0;

    // Parameter domains and curved patch metadata.
    Scalar2* uvs = nullptr;
    Scalar3* secondDerivativeBounds = nullptr;
    int* triangleToSurface = nullptr;
    int triangleCount = 0;
};

// Structure-of-arrays view of a BVH-pair traversal frontier.
// Bounds are squared float box distances; entries identify heap nodes, not patches.
struct Bvtt {
    int* nodeIndicesA;
    int* nodeIndicesB;
    float* lowerDistanceSquared;
};
