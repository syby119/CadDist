#include "LocalDistanceKernels.cuh"

#include <bit>
#include <stdexcept>

// Rounded launch sizes and CUDA compaction counters must remain representable as int.
static int checkedLocalSlotCount(size_t count) {
    if (count > maxLocalSlots) {
        throw std::overflow_error("Candidate count exceeds the supported CUDA index range");
    }
    return static_cast<int>(count);
}

Bvtt LocalDistanceWorkspace::Frontier::reserve(size_t candidates) {
    checkedLocalSlotCount(candidates);
    size_t capacity = nodesA.size();
    if (candidates > capacity) {
        // Intermediate BVTT frontiers vary with parallel bound updates. Keep
        // spare capacity so nearby peaks do not repeatedly allocate and free.
        size_t rounded = std::bit_ceil(candidates);
        capacity = rounded <= maxLocalSlots ? rounded : candidates;
    }
    nodesA.reallocate(capacity);
    nodesB.reallocate(capacity);
    lowerBoundsSquared.reallocate(capacity);
    return {nodesA.data(), nodesB.data(), lowerBoundsSquared.data()};
}

void LocalDistanceWorkspace::reserve(size_t candidates) {
    if (candidates > maxCandidateCapacity) {
        throw std::overflow_error("Candidate count exceeds the supported CUDA index range");
    }
    for (auto& frontier : m_frontiers) {
        frontier.reserve(candidates);
    }
    m_patchLowerBoundsSquared.reserve(4 * candidates);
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
        Bvtt frontier = m_frontiers[index].reserve(1);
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
            Bvtt next = m_frontiers[index].reserve(slots);
            depth += levelsB;
            CHECK_CUDA(cudaMemset(m_frontierCount.data(), 0, sizeof(int)));
            traverseBvttKernel<<<divUp(slots, localDistanceBlockSize), localDistanceBlockSize>>>(
                modelA, modelB, levelsA, levelsB, frontier, count, next, m_frontierCount.data(), m_witness.data());
            m_frontierCount.copyToHost(&count);
            frontier = next;
        }

        // A leaf covers one or two patches. Preserve all four slots, including
        // pairs skipped by FW, so refinement can apply its own verified bound.
        int slots = checkedLocalSlotCount(4 * size_t(count));
        if (slots > 0) {
            m_patchLowerBoundsSquared.reserve(slots);
            refineLocalCandidatesKernel<<<divUp(slots, localDistanceBlockSize), localDistanceBlockSize>>>(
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
        for (auto& frontier : m_frontiers) {
            frontier = {};
        }
        m_patchLowerBoundsSquared = {};
        throw;
    }
}
