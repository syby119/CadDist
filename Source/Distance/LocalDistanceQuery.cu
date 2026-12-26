#include "LocalDistanceKernels.cuh"

#include <algorithm>
#include <bit>
#include <limits>
#include <stdexcept>

// Rounded launch sizes and CUDA compaction counters must remain representable as int.
static int checkedLocalSlotCount(size_t count) {
    if (count > size_t(std::numeric_limits<int>::max()) - (localDistanceBlockSize - 1)) {
        throw std::overflow_error("Candidate count exceeds the supported CUDA index range");
    }
    return static_cast<int>(count);
}

Bvtt LocalDistanceWorkspace::reserveFrontier(int index, size_t candidates) {
    checkedLocalSlotCount(candidates);
    size_t capacity = m_nodeIndicesABuffer[index].size();
    if (candidates > capacity) {
        // Intermediate BVTT frontiers vary with parallel bound updates. Keep
        // spare capacity so nearby peaks do not repeatedly allocate and free.
        size_t rounded = std::bit_ceil(candidates);
        size_t maxSlots = size_t(std::numeric_limits<int>::max()) - (localDistanceBlockSize - 1);
        capacity = rounded <= maxSlots ? rounded : candidates;
    }
    m_nodeIndicesABuffer[index].reallocate(capacity);
    m_nodeIndicesBBuffer[index].reallocate(capacity);
    m_boxDistanceSquaredBuffer[index].reallocate(capacity);
    return {
        m_nodeIndicesABuffer[index].data(), m_nodeIndicesBBuffer[index].data(), m_boxDistanceSquaredBuffer[index].data()
    };
}

void LocalDistanceWorkspace::reserve(size_t candidates) {
    checkedLocalSlotCount(4 * candidates);
    for (int i = 0; i < 2; ++i) {
        reserveFrontier(i, candidates);
    }
    m_patchLowerBoundsSquared.reallocate(std::max(m_patchLowerBoundsSquared.size(), 4 * candidates));
}

static int blockCount(int slots) {
    return (slots + localDistanceBlockSize - 1) / localDistanceBlockSize;
}

// Descend several levels when the frontier is small. Each level produces
// four child pairs until A reaches a leaf, then two child pairs in B.
static int expansionDepth(int remaining, int trees, int count) {
    int target = 1024 * localDistanceBlockSize * 2 / count;
    int levels = 1;
    while (levels < remaining && (1 << (levels * trees)) < target) {
        ++levels;
    }
    return levels;
}

LocalCandidates LocalDistanceWorkspace::findCandidates(ModelData const& modelA, ModelData const& modelB) {
    try {
        int index = 0;
        Bvtt frontier = reserveFrontier(index, 1);
        int count = 1;
        int depth = 1;
        m_timer.tick();
        initializeBvttRootKernel<<<1, 1>>>(modelA, modelB, frontier, m_witness.data());

        while (count > 0 && depth < modelB.bvhDepth) {
            bool both = depth < modelA.bvhDepth;
            int remaining = (both ? modelA.bvhDepth : modelB.bvhDepth) - depth;
            int levelsB = expansionDepth(remaining, both ? 2 : 1, count);
            int levelsA = both ? levelsB : 0;
            int slots = checkedLocalSlotCount(size_t(count) << (levelsA + levelsB));

            index ^= 1;
            Bvtt next = reserveFrontier(index, slots);
            depth += levelsB;
            CHECK_CUDA(cudaMemset(m_frontierCount.data(), 0, sizeof(int)));
            traverseBvttKernel<<<blockCount(slots), localDistanceBlockSize>>>(
                modelA,
                modelB,
                depth,
                levelsA,
                levelsB,
                frontier,
                count,
                next,
                m_frontierCount.data(),
                m_witness.data());
            m_frontierCount.copyToHost(&count);
            frontier = next;
        }

        // A leaf covers one or two patches. Preserve all four slots, including
        // pairs skipped by FW, so refinement can apply its own verified bound.
        int slots = checkedLocalSlotCount(4 * size_t(count));
        if (slots > 0) {
            m_patchLowerBoundsSquared.reallocate(std::max<size_t>(m_patchLowerBoundsSquared.size(), slots));
            refineLocalCandidatesKernel<<<blockCount(slots), localDistanceBlockSize>>>(
                modelA, modelB, frontier, slots, m_patchLowerBoundsSquared.data(), m_witness.data());
        }

        LocalDistanceWitnessState state;
        m_witness.copyToHost(&state);
        auto const& best = state.best;
        return {
            {frontier.nodeIndicesA, frontier.nodeIndicesB, count, m_patchLowerBoundsSquared.data()},
            {0, best.triangleA, best.triangleB, best.baryA, best.baryB},
            m_timer.tock() * 1000.0f
        };
    }
    catch (...) {
        // Leave room for bounded full-domain enumeration after an allocation failure.
        LOG_CUDA(cudaDeviceSynchronize());
        for (int i = 0; i < 2; ++i) {
            m_nodeIndicesABuffer[i] = {};
            m_nodeIndicesBBuffer[i] = {};
            m_boxDistanceSquaredBuffer[i] = {};
        }
        m_patchLowerBoundsSquared = {};
        throw;
    }
}
