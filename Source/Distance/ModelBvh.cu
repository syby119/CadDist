#include "ModelBvh.cuh"
#include "Gpu/Buffer/Buffer.h"

#include <algorithm>
#include <array>
#include <bit>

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

static __global__ void
buildBvhNodeBoxesKernel(AlignedBox* nodes, BV const* boxes, int* childCounts, int firstLeaf, int triangleCount) {
    int leaf = threadIdx.x + blockIdx.x * blockDim.x;
    if (leaf >= firstLeaf) {
        return;
    }

    int nodeId = firstLeaf + leaf;
    auto range = bvhTriangleRange(nodeId, triangleCount);
    AlignedBox box(boxes[range.x].getCorner(0));
    for (int i = range.x; i < range.y; ++i) {
        for (int corner = 0; corner < 8; ++corner) {
            box += boxes[i].getCorner(corner);
        }
    }
    nodes[nodeId] = box;

    while (nodeId > 1) {
        __threadfence();
        int parentId = (nodeId >> 1);
        // First child stops. The second sees both published boxes after the fence.
        if (atomicAdd(childCounts + parentId, 1) == 0) {
            break;
        }
        box += nodes[nodeId ^ 1];
        nodes[parentId] = box;
        nodeId = parentId;
    }
}

// Vertices and UVs move in triples. All other arrays have one entry per
// triangle. Stage one attribute at a time to avoid a second full host model.
template <int Stride = 1, typename T>
static gpu::Buffer<T> uploadInBvhOrder(std::vector<T> const& values, std::vector<int> const& order) {
    std::vector<T> sorted(values.size());
    for (size_t i = 0; i < order.size(); ++i) {
        std::copy_n(values.data() + Stride * order[i], Stride, sorted.data() + Stride * i);
    }
    gpu::Buffer<T> device(sorted.size());
    device.copyFromHost(sorted.data());
    return device;
}

void buildModelBvh(ModelPatches const& patches, ModelData& model) {
    int triangleCount = static_cast<int>(patches.bvs.size());
    int depth = std::bit_width(unsigned(triangleCount));
    int firstLeaf = 1 << (depth - 1);
    BvhLeafOrdering ordering(patches.vertices.data(), triangleCount);
    ordering.build(depth);
    auto const& order = ordering.triangleOrder();

    auto vertices = uploadInBvhOrder<3>(patches.vertices, order);
    auto parameters = uploadInBvhOrder<3>(patches.uvs, order);
    auto surfaceIndices = uploadInBvhOrder(patches.triangleToSurface, order);
    auto derivativeBounds = uploadInBvhOrder(patches.secondDerivativeBounds, order);
    auto boxes = uploadInBvhOrder(patches.bvs, order);
    gpu::Buffer<AlignedBox> bvh(2 * size_t(firstLeaf));
    gpu::Buffer<int> childCounts(firstLeaf);
    CHECK_CUDA(cudaMemset(childCounts.data(), 0, childCounts.sizeBytes()));
    buildBvhNodeBoxesKernel<<<(firstLeaf + 127) / 128, 128>>>(
        bvh.data(), boxes.data(), childCounts.data(), firstLeaf, triangleCount);
    CHECK_CUDA(cudaDeviceSynchronize());

    // Transfer ownership only after every allocation and the build succeed.
    model.triangleCount = triangleCount;
    model.bvhDepth = depth;
    model.bvh = bvh.release();
    model.vertices = vertices.release();
    model.uvs = parameters.release();
    model.triangleToSurface = surfaceIndices.release();
    model.secondDerivativeBounds = derivativeBounds.release();
    model.bvs = boxes.release();
}
