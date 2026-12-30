#pragma once

#include "Type.h"
#include "Gpu/Buffer/Buffer.h"

#include <cuda/std/bit>
#include <vector>

// CPU staging exists only while preparing and uploading one model.
struct ModelPatches {
    std::vector<float3> vertices;
    std::vector<Scalar2> uvs;
    std::vector<BV> bvs;
    std::vector<Scalar3> secondDerivativeBounds;
    std::vector<int> triangleToSurface;
};

// Owns the device arrays in one shared BVH ordering. ModelData only borrows them.
struct ModelBvh {
    gpu::Buffer<AlignedBox> nodes;
    gpu::Buffer<float3> vertices;
    gpu::Buffer<Scalar2> uvs;
    gpu::Buffer<BV> boxes;
    gpu::Buffer<Scalar3> secondDerivativeBounds;
    gpu::Buffer<int> triangleToSurface;
    int depth = 0;
};

ModelBvh buildModelBvh(ModelPatches const& patches);

// The high bit of a one-based heap index marks the root. Each remaining
// bit selects a child. The left child gets the extra triangle on odd splits.
// Construction, candidate generation and paging must agree on [start, end).
__host__ __device__ inline int2 bvhTriangleRange(unsigned node, int count) {
    int start = 0;
    for (unsigned bit = cuda::std::bit_floor(node) >> 1; bit; bit >>= 1) {
        int left = count - count / 2;
        if (node & bit) {
            start += left;
            count /= 2;
        }
        else {
            count = left;
        }
    }
    return {start, start + count};
}
