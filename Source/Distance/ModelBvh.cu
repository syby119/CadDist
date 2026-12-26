#include "ModelBvh.cuh"
#include "Gpu/Buffer/Buffer.h"
#include "Type.h"

#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>
#include <vector>

// Stable per-axis partitions produce one shared patch permutation for every
// uploaded array. Keeping the ordering state together avoids parallel raw-array
// argument lists and makes the recursion's ownership explicit.
class BvhLeafOrdering {
public:
    BvhLeafOrdering(float3 const* vertices, int triangleCount)
        : m_partitionMarks(triangleCount)
        , m_scratchIndices(triangleCount) {
        for (int axis = 0; axis < 3; ++axis) {
            m_centers[axis].resize(triangleCount);
            m_sortedIndices[axis].resize(triangleCount);
        }
        for (int triangle = 0; triangle < triangleCount; ++triangle) {
            AlignedBox box(vertices[3 * triangle]);
            box += vertices[3 * triangle + 1];
            box += vertices[3 * triangle + 2];
            auto center = box.getCenter();
            m_centers[0][triangle] = center.x;
            m_centers[1][triangle] = center.y;
            m_centers[2][triangle] = center.z;
            for (int axis = 0; axis < 3; ++axis) {
                m_sortedIndices[axis][triangle] = triangle;
            }
        }
        for (int axis = 0; axis < 3; ++axis) {
            auto& indices = m_sortedIndices[axis];
            auto const& centers = m_centers[axis];
            std::sort(indices.begin(), indices.end(), [&](int a, int b) { return centers[a] < centers[b]; });
        }
    }

    void build(int depth) {
        partitionNode(1, 1, depth, 0, static_cast<int>(m_sortedIndices[0].size()) - 1);
    }

    std::vector<int> const& triangleOrder() const noexcept {
        return m_sortedIndices[0];
    }

private:
    void partitionAxis(int axis, int node, int first, int middle, int last) {
        auto& indices = m_sortedIndices[axis];
        for (int i = first; i <= last; ++i) {
            m_scratchIndices[i] = indices[i];
        }
        int left = first;
        int right = middle + 1;
        for (int i = first; i <= last; ++i) {
            int triangle = m_scratchIndices[i];
            if (m_partitionMarks[triangle] == node) {
                indices[left++] = triangle;
            }
            else {
                indices[right++] = triangle;
            }
        }
    }

    void partitionNode(int node, int depth, int maxDepth, int first, int last) {
        if (depth == maxDepth) {
            return;
        }
        float extent[3];
        for (int axis = 0; axis < 3; ++axis) {
            auto const& indices = m_sortedIndices[axis];
            extent[axis] = m_centers[axis][indices[last]] - m_centers[axis][indices[first]];
        }
        // Preserve the established strict-comparison tie rule: ties select Z.
        int splitAxis = 2;
        if (extent[0] > extent[1] && extent[0] > extent[2]) {
            splitAxis = 0;
        }
        else if (extent[1] > extent[0] && extent[1] > extent[2]) {
            splitAxis = 1;
        }
        int middle = (first + last) / 2;
        for (int i = first; i <= middle; ++i) {
            m_partitionMarks[m_sortedIndices[splitAxis][i]] = node;
        }
        for (int axis = 0; axis < 3; ++axis) {
            if (axis != splitAxis) {
                partitionAxis(axis, node, first, middle, last);
            }
        }
        partitionNode(2 * node, depth + 1, maxDepth, first, middle);
        partitionNode(2 * node + 1, depth + 1, maxDepth, middle + 1, last);
    }

    std::array<std::vector<float>, 3> m_centers;
    std::array<std::vector<int>, 3> m_sortedIndices;
    std::vector<int> m_partitionMarks;
    std::vector<int> m_scratchIndices;
};

__host__ __device__ void getBvhLeafTriangleRange(int tid, int deep, int numTri, int& start, int& end) {
    start = 0;
    int length = numTri;
    for (int i = deep - 2; i >= 0; i--) {
        int lengthL = length - (length >> 1);
        if (tid & (1 << i)) {
            start += lengthL;
            length >>= 1;
        }
        else {
            length = lengthL;
        }
    }
    end = start + length;
}

static __global__ void
buildBvhNodeBoxesKernel(AlignedBox* nodes, float3* vtxs, BV* bvs, int* cnt, int deep, int numTri) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= (1 << (deep - 1))) {
        return;
    }

    int nodeId = tid + (1 << (deep - 1));
    int leafId = tid;

    int2 leaf;
    getBvhLeafTriangleRange(leafId, deep, numTri, leaf.x, leaf.y);

    AlignedBox box;
    if (bvs == nullptr) {
        box = AlignedBox(vtxs[leaf.x * 3]);
        box += vtxs[leaf.x * 3 + 1];
        box += vtxs[leaf.x * 3 + 2];
        box.min = ggm::minus(box.min, float3{0.01f, 0.01f, 0.01f});
        box.max = ggm::plus(box.max, float3{0.01f, 0.01f, 0.01f});
        box.min = ggm::minus(
            box.min, float3{0.002f * fabsf(box.min.x), 0.002f * fabsf(box.min.y), 0.002f * fabsf(box.min.z)});
        box.max =
            ggm::plus(box.max, float3{0.002f * fabsf(box.max.x), 0.002f * fabsf(box.max.y), 0.002f * fabsf(box.max.z)});
        if (leaf.x + 1 < leaf.y) {
            box += vtxs[leaf.x * 3 + 3];
            box += vtxs[leaf.x * 3 + 4];
            box += vtxs[leaf.x * 3 + 5];
            box.min = ggm::minus(box.min, float3{0.01f, 0.01f, 0.01f});
            box.max = ggm::plus(box.max, float3{0.01f, 0.01f, 0.01f});
            box.min = ggm::minus(
                box.min, float3{0.002f * fabsf(box.min.x), 0.002f * fabsf(box.min.y), 0.002f * fabsf(box.min.z)});
            box.max = ggm::plus(
                box.max, float3{0.002f * fabsf(box.max.x), 0.002f * fabsf(box.max.y), 0.002f * fabsf(box.max.z)});
        }
    }
    else {
        BV bv = bvs[leaf.x];
        box = AlignedBox(bv.getCorner(0));
        for (int i = 1; i < 8; ++i) {
            box += bv.getCorner(i);
        }

        if (leaf.x + 1 < leaf.y) {
            bv = bvs[leaf.x + 1];
            for (int i = 0; i < 8; ++i) {
                box += bv.getCorner(i);
            }
        }
    }

    nodes[nodeId] = box;

    int ret;
    while (nodeId > 1) {
        __threadfence();
        int parentId = (nodeId >> 1);
        ret = atomicAdd(cnt + parentId, 1);
        // The first child stops; the second observes its sibling after the
        // fence and alone publishes their union to the parent.
        if (ret % 2 == 0) {
            break;
        }
        else {
            box += nodes[nodeId ^ 1];
        }
        nodes[parentId] = box;
        nodeId = parentId;
    }
}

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
    Scalar3*& d_secondDerivativeBounds) {
    if (numTri <= 0 || numTri > std::numeric_limits<int>::max() / 3) {
        throw std::invalid_argument("Triangle count exceeds the supported vertex index range");
    }
    depth = 0;
    for (int temp = numTri; temp; temp /= 2) {
        ++depth;
    }
    size_t const nodeCount = size_t{1} << depth;
    size_t const leafCount = size_t{1} << (depth - 1);
    size_t const vertexCount = size_t(numTri) * 3;

    BvhLeafOrdering ordering(vtxs, numTri);

    std::vector<float3> sortedVtxs(vertexCount);
    std::vector<Scalar2> sortedUvs(vertexCount);
    std::vector<BV> sortedBvs(bvs ? numTri : 0);
    std::vector<int> sortedSurfaceIndices(numTri);
    std::vector<Scalar3> sortedBounds(numTri);
    ordering.build(depth);
    auto const& triangleOrder = ordering.triangleOrder();

    for (int i = 0; i < numTri; ++i) {
        int tri = triangleOrder[i];
        for (int j = 0; j < 3; ++j) {
            sortedVtxs[i * 3 + j] = vtxs[tri * 3 + j];
            sortedUvs[i * 3 + j] = uvs[tri * 3 + j];
        }
        if (bvs) {
            sortedBvs[i] = bvs[tri];
        }
        sortedSurfaceIndices[i] = triangleToSurface[tri];
        sortedBounds[i] = secondDerivativeBounds[tri];
    }

    gpu::Buffer<AlignedBox> bvh(nodeCount);
    gpu::Buffer<float3> vertices(vertexCount);
    gpu::Buffer<Scalar2> parameters(vertexCount);
    gpu::Buffer<int> surfaceIndices(numTri);
    gpu::Buffer<Scalar3> derivativeBounds(numTri);
    gpu::Buffer<BV> boxes(bvs ? numTri : 0);
    gpu::Buffer<int> mutex(leafCount);

    vertices.copyFromHost(sortedVtxs.data());
    parameters.copyFromHost(sortedUvs.data());
    surfaceIndices.copyFromHost(sortedSurfaceIndices.data());
    derivativeBounds.copyFromHost(sortedBounds.data());
    if (boxes) {
        boxes.copyFromHost(sortedBvs.data());
    }

    CHECK_CUDA(cudaMemset(mutex.data(), 0, mutex.sizeBytes()));
    buildBvhNodeBoxesKernel<<<(leafCount + 127u) / 128u, 128>>>(
        bvh.data(), vertices.data(), boxes.data(), mutex.data(), depth, numTri);
    CHECK_CUDA(cudaDeviceSynchronize());

    d_bvh = bvh.release();
    d_vtxs = vertices.release();
    d_uvs = parameters.release();
    d_triangleToSurface = surfaceIndices.release();
    d_secondDerivativeBounds = derivativeBounds.release();
    d_bvs = boxes.release();
}
