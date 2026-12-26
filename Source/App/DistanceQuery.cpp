#include "App/DistanceQuery.h"

#include "App/BrepLoader.h"
#include "Distance/ModelBvh.cuh"
#include "Distance/LocalDistanceQuery.cuh"
#include "Distance/GlobalDistanceQuery.cuh"
#include "NurbsSurface.h"
#include "Gpu/Buffer/Buffer.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <utility>

static NurbsSurface** createGpuSurfaces(std::vector<BRepFace> const& faces) {
    std::vector<NurbsSurface*> hostSurfaces;
    hostSurfaces.reserve(faces.size());
    try {
        for (auto const& face : faces) {
            if (face.uknots.size() <= face.uDegree + 1 || face.vknots.size() <= face.vDegree + 1) {
                throw std::runtime_error("Invalid knot counts for face " + std::to_string(face.tag));
            }
            uint32_t uCount = static_cast<uint32_t>(face.uknots.size()) - face.uDegree - 1;
            uint32_t vCount = static_cast<uint32_t>(face.vknots.size()) - face.vDegree - 1;
            if (face.ctrlpts.size() != size_t(uCount) * vCount || face.weights.size() != face.ctrlpts.size()) {
                throw std::runtime_error("Invalid control point or weight counts for face " + std::to_string(face.tag));
            }
            std::vector<Scalar3> controlPoints;
            controlPoints.reserve(face.ctrlpts.size());
            for (auto p : face.ctrlpts) {
                controlPoints.push_back({Scalar(p.x), Scalar(p.y), Scalar(p.z)});
            }
            std::vector<Scalar> weights(face.weights.begin(), face.weights.end());
            std::vector<Scalar> uKnots(face.uknots.begin(), face.uknots.end());
            std::vector<Scalar> vKnots(face.vknots.begin(), face.vknots.end());
            auto* surface = createNurbsSurface(
                controlPoints.data(),
                uCount,
                vCount,
                weights.data(),
                uKnots.data(),
                static_cast<uint32_t>(face.uknots.size()),
                vKnots.data(),
                static_cast<uint32_t>(face.vknots.size()));
            if (!surface) {
                throw std::runtime_error("Failed to create GPU surface for face " + std::to_string(face.tag));
            }
            hostSurfaces.push_back(surface);
        }
        gpu::Buffer<NurbsSurface*> surfaces(hostSurfaces.size());
        if (surfaces) {
            surfaces.copyFromHost(hostSurfaces.data());
        }
        return surfaces.release();
    }
    catch (...) {
        for (auto* surface : hostSurfaces) {
            NurbsSurface::destroy(surface);
        }
        throw;
    }
}

static void destroyGpuSurfaces(NurbsSurface**& surfaces, int count) noexcept {
    if (!surfaces) {
        return;
    }
    for (int i = 0; i < count; ++i) {
        NurbsSurface* surface = nullptr;
        auto error = cudaMemcpy(&surface, surfaces + i, sizeof(surface), cudaMemcpyDeviceToHost);
        LOG_CUDA(error);
        if (error == cudaSuccess) {
            NurbsSurface::destroy(surface);
        }
    }
    LOG_CUDA(cudaFree(std::exchange(surfaces, nullptr)));
}

// CPU staging exists only while preparing and uploading one model.
struct ModelPatches {
    std::vector<float3> vertices;
    std::vector<Scalar2> uvs;
    std::vector<BV> bvs;
    std::vector<Scalar3> secondDerivativeBounds;
    std::vector<int> triangleToSurface;
};

static ModelPatches assembleModelPatches(std::vector<BRepFace> const& faces) {
    size_t totalPositions = 0;
    for (auto const& face : faces) {
        if (face.positions.size() % 3 != 0 || face.positions.size() != face.uvs.size() ||
            face.secondDerivativeBounds.size() != face.positions.size() / 3) {
            throw std::runtime_error("Invalid IBrep2 model: vertex, UV or second derivative bound count mismatch");
        }
        if (face.bvs.size() != face.positions.size() / 3) {
            throw std::runtime_error(
                "Invalid IBrep2 model: OBB count must match triangle count for face " + std::to_string(face.tag) +
                " (OBBs=" + std::to_string(face.bvs.size()) +
                ", triangles=" + std::to_string(face.positions.size() / 3) + ")");
        }
        totalPositions += face.positions.size();
    }

    if (totalPositions == 0 || totalPositions % 3 != 0) {
        throw std::runtime_error("Invalid IBrep model: total vertex count is not a multiple of 3");
    }

    if (totalPositions > static_cast<size_t>(std::numeric_limits<int>::max())) {
        throw std::runtime_error("Model exceeds the supported vertex index range");
    }

    size_t triCount = totalPositions / 3;
    ModelPatches patches;
    patches.vertices.resize(totalPositions);
    patches.uvs.resize(totalPositions);
    patches.bvs.resize(triCount);
    patches.secondDerivativeBounds.resize(triCount);
    patches.triangleToSurface.resize(triCount);
    auto upperBound = [](double value) {
        Scalar converted = static_cast<Scalar>(value);
        if (static_cast<double>(converted) < value) {
            converted = std::nextafter(converted, std::numeric_limits<Scalar>::infinity());
        }
        return converted;
    };

    size_t index = 0;
    for (auto const& face : faces) {
        for (size_t i = 0; i < face.positions.size(); ++i) {
            if (index >= totalPositions) [[unlikely]] {
                throw std::runtime_error("Internal error: index exceeds allocated buffer");
            }

            auto const& p = face.positions[i];
            auto const& uv = face.uvs[i];
            patches.vertices[index].x = p.x;
            patches.vertices[index].y = p.y;
            patches.vertices[index].z = p.z;

            patches.uvs[index].x = Scalar(uv.x);
            patches.uvs[index].y = Scalar(uv.y);

            if ((index % 3) == 0) {
                size_t triIdx = index / 3;
                patches.triangleToSurface[triIdx] = face.tag;
                auto bound = face.secondDerivativeBounds[i / 3];
                patches.secondDerivativeBounds[triIdx] = {
                    upperBound(bound.x), upperBound(bound.y), upperBound(bound.z)
                };
                patches.bvs[triIdx] = face.bvs[i / 3];
            }

            ++index;
        }
    }

    return patches;
}

DistanceQueryApp::DistanceQueryApp(std::string const& ibrep1, std::string const& ibrep2) {
    try {
        loadModel(m_modelA, ibrep1);
        loadModel(m_modelB, ibrep2);
        if (m_modelA.triangleCount > m_modelB.triangleCount) {
            std::swap(m_modelA, m_modelB);
        }
        reserveQueryMemory();
    }
    catch (...) {
        release();
        throw;
    }
}

// Fill an empty model. Partial GPU ownership remains attached to it so the
// constructor can release both models if loading or reservation fails.
void DistanceQueryApp::loadModel(ModelData& model, std::string const& path) {
    auto faces = loadBrepModel(path);
    auto patches = assembleModelPatches(faces);
    model.triangleCount = static_cast<int>(patches.vertices.size() / 3);
    model.surfaces = createGpuSurfaces(faces);
    model.surfaceCount = static_cast<int>(faces.size());
    buildModelBvh(
        model.triangleCount,
        patches.vertices.data(),
        patches.uvs.data(),
        patches.bvs.data(),
        patches.triangleToSurface.data(),
        patches.secondDerivativeBounds.data(),
        model.bvhDepth,
        model.bvh,
        model.vertices,
        model.uvs,
        model.bvs,
        model.triangleToSurface,
        model.secondDerivativeBounds);
}

DistanceQueryApp::~DistanceQueryApp() noexcept {
    release();
}

void DistanceQueryApp::reserveQueryMemory(MixOptions const& options, size_t localCandidateCapacity) {
    if (options.queueCapacity <= 0 || localCandidateCapacity > (size_t(std::numeric_limits<int>::max()) - 127) / 4) {
        throw std::invalid_argument("Invalid query memory capacity");
    }

    if (!m_localWorkspace) {
        m_localWorkspace = std::make_unique<LocalDistanceWorkspace>();
    }

    if (!m_localCandidateCache) {
        m_localCandidateCache = std::make_unique<LocalCandidateCache>();
    }

    if (!m_globalWorkspace) {
        m_globalWorkspace = std::make_unique<GlobalDistanceWorkspace>();
    }

    m_localWorkspace->reserve(localCandidateCapacity);
    m_localCandidateCache->reserve(localCandidateCapacity, 4 * localCandidateCapacity);
    int capacity = options.adaptiveQueueCapacity ? std::min(options.queueCapacity, 262144) : options.queueCapacity;
    m_globalWorkspace->reserve(
        m_modelA.triangleCount, m_modelB.triangleCount, capacity, static_cast<int>(localCandidateCapacity));
}

ModelData const& DistanceQueryApp::gpuModelA() const noexcept {
    return m_modelA;
}

ModelData const& DistanceQueryApp::gpuModelB() const noexcept {
    return m_modelB;
}

MixResult DistanceQueryApp::runMix(MixOptions const& options) {
    GlobalDistanceOptions configured{options};
    configured.modelRootA = m_modelA.bvh + 1;
    configured.modelRootB = m_modelB.bvh + 1;

    auto started = std::chrono::steady_clock::now();
    LocalDistanceResult local{};
    bool localFailed = false;
    try {
        // Only the parameter witness is needed here. Its XYZ positions and
        // distance are recomputed on the surfaces before accepting the upper bound.
        findLocalCandidates(m_modelA, m_modelB, local, {}, m_localCandidateCache.get(), m_localWorkspace.get(), false);
        auto const candidates = m_localCandidateCache->view();

        // Pass the complete broad-phase cover, including pairs skipped by local FW.
        configured.useLocalCandidates = true;
        configured.localCandidateKeys = candidates.leafPairKeys;
        configured.localCandidateCount = candidates.leafPairCount;
        configured.localCandidateLower2 = candidates.patchLowerBoundsSquared;
        configured.inheritLocalPruning = m_modelA.bvs && m_modelB.bvs;
        auto const& witness = local.witness;
        if (witness.triangleA >= 0 && witness.triangleB >= 0) {
            configured.initialGuess = {0, witness.triangleA, witness.triangleB, witness.baryA, witness.baryB};
        }
    }
    catch (std::overflow_error const&) {
        localFailed = true;
    }
    catch (std::runtime_error const& error) {
        if (std::string_view(error.what()).find("cudaErrorMemoryAllocation") == std::string_view::npos) {
            throw;
        }
        (void)cudaGetLastError();
        localFailed = true;
    }

    // When the candidate frontier overflowed, no exclusions are inherited.
    // Regenerate the full coverage in bounded pages with the same refinement stage.
    float const localTimeMs =
        std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - started).count();
    auto result = refineDistanceBounds(m_modelA, m_modelB, configured, nullptr, m_globalWorkspace.get());
    result.localTimeMs = localTimeMs;
    result.localGpuTimeMs = local.gpuTimeMs;
    result.localInitializationFailed = localFailed;
    result.totalTimeMs = result.globalTimeMs + localTimeMs;
    return result;
}

void DistanceQueryApp::releaseModel(ModelData& model) noexcept {
    destroyGpuSurfaces(model.surfaces, model.surfaceCount);
    if (model.bvh) {
        LOG_CUDA(cudaFree(std::exchange(model.bvh, nullptr)));
    }
    if (model.vertices) {
        LOG_CUDA(cudaFree(std::exchange(model.vertices, nullptr)));
    }
    if (model.uvs) {
        LOG_CUDA(cudaFree(std::exchange(model.uvs, nullptr)));
    }
    if (model.bvs) {
        LOG_CUDA(cudaFree(std::exchange(model.bvs, nullptr)));
    }
    if (model.triangleToSurface) {
        LOG_CUDA(cudaFree(std::exchange(model.triangleToSurface, nullptr)));
    }
    if (model.secondDerivativeBounds) {
        LOG_CUDA(cudaFree(std::exchange(model.secondDerivativeBounds, nullptr)));
    }
    model = {};
}

void DistanceQueryApp::release() noexcept {
    m_globalWorkspace.reset();
    m_localWorkspace.reset();
    m_localCandidateCache.reset();
    releaseModel(m_modelA);
    releaseModel(m_modelB);
}
