#include "Gpu/Utility.h"
#include "LocalDistanceQuery.cuh"
#include "LocalDistanceKernels.cuh"
#include "ModelBvh.cuh"
#include "PatchPairQueue.cuh"
#include "Type.h"
#include "Gpu/Timer.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>

// Descend only as far as the two tree depths permit. Expanding both
// sides multiplies work faster, so choose the depth against a fixed slot target.
static int chooseBvttExpansionDepth(int depthA, int depthB, int frontierCount, int currentDepth) {
    int expansionDepth = 1, availableDepth;
    if (depthA > depthB) {
        std::swap(depthA, depthB);
    }

    if (currentDepth < depthA && currentDepth < depthB) {
        availableDepth = std::min(depthA - currentDepth, depthB - currentDepth);
        int targetWorkPerPair = 1024 * localDistanceBlockSize * 2 / frontierCount;
        while ((1 << expansionDepth) * (1 << expansionDepth) < targetWorkPerPair &&
               currentDepth + expansionDepth < depthA && currentDepth + expansionDepth < depthB) {
            expansionDepth++;
        }
    }
    else {
        availableDepth = std::max(depthA - currentDepth, depthB - currentDepth);
        int targetWorkPerPair = 1024 * localDistanceBlockSize * 2 / frontierCount;
        while ((1 << expansionDepth) < targetWorkPerPair && currentDepth + expansionDepth < depthB) {
            expansionDepth++;
        }
    }

    return std::min(expansionDepth, availableDepth);
}

LocalDistanceWorkspace::LocalDistanceWorkspace() = default;
LocalDistanceWorkspace::~LocalDistanceWorkspace() noexcept = default;

void LocalDistanceWorkspace::releaseFrontiers() noexcept {
    for (int i = 0; i < 2; ++i) {
        m_nodeIndicesABuffer[i] = {};
        m_nodeIndicesBBuffer[i] = {};
        m_boxDistanceSquaredBuffer[i] = {};
    }
}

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
    for (int i = 0; i < 2; ++i) {
        reserveFrontier(i, candidates);
    }
}

LocalCandidateCache::~LocalCandidateCache() noexcept = default;

void LocalCandidateCache::reserve(size_t candidates, size_t slots) {
    if (!m_leafPairKeysBuffer) {
        clear();
    }
    m_leafPairKeysBuffer.reallocate(std::max<size_t>(m_leafPairKeysBuffer.size(), candidates));
    m_patchLowerBoundsSquaredBuffer.reallocate(std::max<size_t>(m_patchLowerBoundsSquaredBuffer.size(), slots));
    m_shortlistPairsBuffer.reallocate(
        std::max<size_t>(
            m_shortlistPairsBuffer.size(), slots / localDistanceBlockSize + (slots % localDistanceBlockSize != 0)));
}

void LocalCandidateCache::clear() noexcept {
    m_shortlistCount = 0;
    m_leafPairCount = 0;
}

void LocalCandidateCache::reset() noexcept {
    m_shortlistPairsBuffer = {};
    m_leafPairKeysBuffer = {};
    m_patchLowerBoundsSquaredBuffer = {};
    clear();
}

LocalCandidateView LocalCandidateCache::view() const noexcept {
    // Default moves transfer the buffers but leave scalar counts unchanged.
    if (!m_leafPairKeysBuffer) {
        return {};
    }
    return {
        m_leafPairKeysBuffer.data(),
        m_leafPairCount,
        m_patchLowerBoundsSquaredBuffer.data(),
        m_shortlistPairsBuffer.data(),
        m_shortlistCount
    };
}

void findLocalCandidates(
    ModelData const& modelA,
    ModelData const& modelB,
    LocalDistanceResult& result,
    LocalDistanceOptions const& options,
    LocalCandidateCache* candidateCache,
    LocalDistanceWorkspace* workspace,
    bool evaluatePoints) {
    if (options.seedTriangleA < 0 || options.seedTriangleA >= modelA.triangleCount || options.seedTriangleB < 0 ||
        options.seedTriangleB >= modelB.triangleCount) {
        throw std::invalid_argument("Local seed triangle index is outside the model");
    }
    std::unique_ptr<LocalDistanceWorkspace> temporary;
    if (!workspace) {
        temporary = std::make_unique<LocalDistanceWorkspace>();
        workspace = temporary.get();
    }
    auto& scratch = *workspace;
    Bvtt frontiers[2]{};
    float* deviceUpperDistanceSquared = nullptr;
    LocalDistanceRefinementState* deviceRefinementState = nullptr;
    LocalDistanceWitnessState* deviceWitnessState = nullptr;
    result = {};
    if (candidateCache) {
        candidateCache->clear();
    }
    int* deviceFrontierCount = nullptr;
    try {
        deviceUpperDistanceSquared = scratch.m_upperDistanceSquared.data();
        deviceFrontierCount = scratch.m_frontierCount.data();
        frontiers[0] = scratch.reserveFrontier(0, 1);

        int frontierIndex = 0, outputIndex = 1;
        int currentDepth = 1;

        deviceWitnessState = scratch.m_witness.data();
        auto& timer = scratch.m_timer;
        timer.tick();
        if (deviceWitnessState) {
            initLocalWitness<<<1, 1>>>(
                options.seedTriangleA,
                options.seedTriangleB,
                modelA.uvs,
                modelB.uvs,
                modelA.triangleToSurface,
                modelB.triangleToSurface,
                modelA.surfaces,
                modelB.surfaces,
                deviceWitnessState);
        }
        initializeBvttRootKernel<<<1, 1>>>(
            modelA.bvh,
            modelB.bvh,
            modelA.vertices,
            modelB.vertices,
            frontiers[frontierIndex],
            options.seedTriangleA,
            options.seedTriangleB,
            deviceUpperDistanceSquared);

        // Broad phase alternates two frontiers. Refresh buffer views after every
        // growth, because reallocate may change their device addresses.
        int frontierCount = 1;
        while (frontierCount > 0 && currentDepth < std::max(modelA.bvhDepth, modelB.bvhDepth)) {
            CHECK_CUDA(cudaMemset(deviceFrontierCount, 0, sizeof(*deviceFrontierCount)));
            int expansionDepth =
                chooseBvttExpansionDepth(modelA.bvhDepth, modelB.bvhDepth, frontierCount, currentDepth);
            int expansion = currentDepth < modelA.bvhDepth && currentDepth < modelB.bvhDepth ? (expansionDepth << 1)
                                                                                             : expansionDepth;
            int outputSlotCount = checkedLocalSlotCount(size_t(frontierCount) * (size_t{1} << expansion));
            frontiers[outputIndex] = scratch.reserveFrontier(outputIndex, outputSlotCount);
            if (currentDepth < modelA.bvhDepth && currentDepth < modelB.bvhDepth) {
                traverseBvttTwoTreesKernel<<<
                    (outputSlotCount + unsigned(localDistanceBlockSize - 1)) / unsigned(localDistanceBlockSize),
                    localDistanceBlockSize>>>(
                    modelA.bvh,
                    modelB.bvh,
                    modelA.vertices,
                    modelB.vertices,
                    modelA.triangleCount,
                    modelB.triangleCount,
                    currentDepth,
                    expansionDepth,
                    frontiers[frontierIndex],
                    frontierCount,
                    frontiers[outputIndex],
                    deviceFrontierCount,
                    deviceUpperDistanceSquared,
                    deviceWitnessState);
            }
            else {
                traverseBvttOneTreeKernel<<<
                    (outputSlotCount + unsigned(localDistanceBlockSize - 1)) / unsigned(localDistanceBlockSize),
                    localDistanceBlockSize>>>(
                    modelA.bvh,
                    modelB.bvh,
                    modelA.vertices,
                    modelB.vertices,
                    modelA.triangleCount,
                    modelB.triangleCount,
                    modelA.bvhDepth,
                    currentDepth,
                    expansionDepth,
                    frontiers[frontierIndex],
                    frontierCount,
                    frontiers[outputIndex],
                    deviceFrontierCount,
                    deviceUpperDistanceSquared,
                    deviceWitnessState);
            }

            currentDepth += expansionDepth;
            std::swap(frontierIndex, outputIndex);

            CHECK_CUDA(cudaMemcpy(&frontierCount, deviceFrontierCount, sizeof(int), cudaMemcpyDeviceToHost));
        }

        // Each final leaf contains at most two patches on either side: four
        // candidate slots. Preserve this complete input before OBB/FW rejection.
        int candidateSlotCount = checkedLocalSlotCount(size_t(frontierCount) * 4);
        if (candidateCache && frontierCount > 0) {
            candidateCache->reserve(frontierCount, candidateSlotCount);
            candidateCache->m_leafPairCount = frontierCount;
            packLocalCandidateKeys<<<
                (frontierCount + unsigned(localDistanceBlockSize - 1)) / unsigned(localDistanceBlockSize),
                localDistanceBlockSize>>>(
                frontierCount, frontiers[frontierIndex], candidateCache->m_leafPairKeysBuffer.data());
        }
        deviceRefinementState = scratch.m_refinementState.data();
        initLocalNarrowPhase<<<1, 1>>>(deviceUpperDistanceSquared, deviceRefinementState);
        if (candidateSlotCount > 0) {
            if (candidateCache) {
                candidateCache->m_shortlistCount = static_cast<int>(
                    (candidateSlotCount + unsigned(localDistanceBlockSize - 1)) / unsigned(localDistanceBlockSize));
            }
            refineLocalCandidatesKernel<<<
                (candidateSlotCount + unsigned(localDistanceBlockSize - 1)) / unsigned(localDistanceBlockSize),
                localDistanceBlockSize>>>(
                frontiers[frontierIndex],
                frontierCount,
                modelA.bvh,
                modelB.bvh,
                modelA.bvs,
                modelB.bvs,
                modelA.bvhDepth,
                modelB.bvhDepth,
                modelA.triangleCount,
                modelB.triangleCount,
                modelA.triangleToSurface,
                modelB.triangleToSurface,
                modelA.surfaces,
                modelB.surfaces,
                modelA.uvs,
                modelB.uvs,
                deviceRefinementState,
                deviceWitnessState,
                candidateCache ? candidateCache->m_shortlistPairsBuffer.data() : nullptr,
                candidateCache ? candidateCache->m_patchLowerBoundsSquaredBuffer.data() : nullptr);
        }

        LocalDistanceRefinementState state;
        CHECK_CUDA(cudaMemcpy(&state, deviceRefinementState, sizeof(state), cudaMemcpyDeviceToHost));
        LocalDistanceWitnessState proposal;
        CHECK_CUDA(cudaMemcpy(&proposal, deviceWitnessState, sizeof(proposal), cudaMemcpyDeviceToHost));
        result.witness = proposal.best;

        if (evaluatePoints) {
            // The pruning threshold can come from saved float vertices. Publish
            // the separation of the actual returned surface points instead.
            auto const& best = proposal.best;
            reevaluateSurfaceDistanceWitness(
                {0, best.triangleA, best.triangleB, best.baryA, best.baryB},
                modelA,
                modelB,
                scratch.m_checkedWitness.data());
            SurfaceDistanceWitness checked;
            CHECK_CUDA(cudaMemcpy(&checked, scratch.m_checkedWitness.data(), sizeof(checked), cudaMemcpyDeviceToHost));
            if (!std::isfinite(checked.distance)) {
                throw std::runtime_error("Local query could not evaluate its surface-point pair");
            }
            result.distanceSquared = checked.distanceSquared;
            result.pointA = checked.pointA;
            result.pointB = checked.pointB;
        }
        result.narrowPhaseSolvedCount = state.solvedCount;
        result.narrowPhasePrunedCount = state.prunedCount;

        result.gpuTimeMs = timer.tock() * 1000.0f;
    }
    catch (...) {
        LOG_CUDA(cudaDeviceSynchronize());
        // Free the large frontiers so Global can proceed after an allocation
        // failure. The fixed-size state remains allocated for workspace reuse.
        scratch.releaseFrontiers();
        if (candidateCache) {
            candidateCache->reset();
        }
        throw;
    }
}
