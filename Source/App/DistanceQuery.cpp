#include "App/DistanceQuery.h"

#include "App/BrepLoader.h"
#include "Distance/ModelBvh.cuh"
#include "Distance/LocalDistanceQuery.cuh"
#include "Distance/GlobalDistanceQuery.cuh"
#include "NurbsSurface.h"
#include "Gpu/Buffer/Buffer.h"
#include "Gpu/Utility.h"

#include <GGM/Common/DeviceGeometry.h>

#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

// Rounding down a saved derivative bound could shrink the patch enclosure.
static Scalar upperBound(double value) {
    Scalar converted = static_cast<Scalar>(value);
    if (static_cast<double>(converted) < value) {
        return std::nextafter(converted, std::numeric_limits<Scalar>::infinity());
    }
    return converted;
}

static size_t countVertices(std::vector<BRepFace> const& faces) {
    size_t total = 0;
    for (auto const& face : faces) {
        auto vertices = face.positions.size();
        auto triangles = vertices / 3;
        if (vertices % 3 != 0 || vertices != face.uvs.size() || face.secondDerivativeBounds.size() != triangles) {
            throw std::runtime_error("Invalid IBrep2 model: vertex, UV or second derivative bound count mismatch");
        }
        if (face.bvs.size() != triangles) {
            throw std::runtime_error(
                "Invalid IBrep2 model: OBB count must match triangle count for face " + std::to_string(face.tag) +
                " (OBBs=" + std::to_string(face.bvs.size()) + ", triangles=" + std::to_string(triangles) + ")");
        }
        total += vertices;
    }
    if (total == 0) {
        throw std::runtime_error("Invalid IBrep model: no triangles");
    }
    if (total > static_cast<size_t>(std::numeric_limits<int>::max())) {
        throw std::runtime_error("Model exceeds the supported vertex index range");
    }
    return total;
}

static ModelPatches assembleModelPatches(std::vector<BRepFace> const& faces) {
    size_t totalPositions = countVertices(faces);
    size_t triCount = totalPositions / 3;
    ModelPatches patches;
    patches.vertices.reserve(totalPositions);
    patches.uvs.reserve(totalPositions);
    patches.bvs.reserve(triCount);
    patches.secondDerivativeBounds.reserve(triCount);
    patches.triangleToSurface.reserve(triCount);

    for (auto const& face : faces) {
        patches.vertices.insert(patches.vertices.end(), face.positions.begin(), face.positions.end());
        for (auto uv : face.uvs) {
            patches.uvs.push_back({Scalar(uv.x), Scalar(uv.y)});
        }
        patches.bvs.insert(patches.bvs.end(), face.bvs.begin(), face.bvs.end());
        patches.triangleToSurface.insert(patches.triangleToSurface.end(), face.bvs.size(), int(face.tag));
        for (auto bound : face.secondDerivativeBounds) {
            patches.secondDerivativeBounds.push_back({upperBound(bound.x), upperBound(bound.y), upperBound(bound.z)});
        }
    }
    return patches;
}

struct DistanceQueryApp::GpuModel {
    // Keep the owners on the host so cleanup never has to download the pointer table.
    std::vector<ggm::DeviceGeometry<NurbsSurface>> surfaces;
    gpu::Buffer<NurbsSurface*> surfaceTable;
    ModelBvh bvh;
    ModelData view;

    explicit GpuModel(std::string const& path) {
        auto faces = loadBrepModel(path);
        auto patches = assembleModelPatches(faces);

        std::vector<NurbsSurface*> pointers;
        pointers.reserve(faces.size());
        surfaces.reserve(faces.size());
        for (auto const& face : faces) {
            auto& surface = surfaces.emplace_back(makeNurbsSurface(face).toDevice());
            if (!surface) {
                throw std::runtime_error("Failed to create GPU surface for face " + std::to_string(face.tag));
            }
            pointers.push_back(surface.get());
        }
        surfaceTable.reallocate(pointers.size());
        surfaceTable.copyFromHost(pointers.data());
        bvh = buildModelBvh(patches);

        view.bvh = bvh.nodes.data();
        view.bvhDepth = bvh.depth;
        view.vertices = bvh.vertices.data();
        view.bvs = bvh.boxes.data();
        view.uvs = bvh.uvs.data();
        view.triangleToSurface = bvh.triangleToSurface.data();
        view.secondDerivativeBounds = bvh.secondDerivativeBounds.data();
        view.triangleCount = static_cast<int>(bvh.boxes.size());
        view.surfaces = surfaceTable.data();
        view.surfaceCount = static_cast<int>(surfaces.size());
    }
};

DistanceQueryApp::DistanceQueryApp(std::string const& ibrep1, std::string const& ibrep2)
    : m_modelA(std::make_unique<GpuModel>(ibrep1))
    , m_modelB(std::make_unique<GpuModel>(ibrep2))
    , m_localWorkspace(std::make_unique<LocalDistanceWorkspace>())
    , m_globalWorkspace(std::make_unique<GlobalDistanceWorkspace>()) {
    // Traverse both trees until A reaches its leaves, then descend B alone.
    if (gpuModelA().triangleCount > gpuModelB().triangleCount) {
        std::swap(m_modelA, m_modelB);
    }
    reserveQueryMemory();
}

DistanceQueryApp::~DistanceQueryApp() noexcept = default;

ModelData const& DistanceQueryApp::gpuModelA() const noexcept {
    return m_modelA->view;
}

ModelData const& DistanceQueryApp::gpuModelB() const noexcept {
    return m_modelB->view;
}

void DistanceQueryApp::reserveQueryMemory(Options const& options, size_t localCandidateCapacity) {
    if (options.queueCapacity <= 0 || localCandidateCapacity > LocalDistanceWorkspace::maxCandidateCapacity) {
        throw std::invalid_argument("Invalid query memory capacity");
    }

    m_localWorkspace->reserve(localCandidateCapacity);
    m_globalWorkspace->reserve(
        gpuModelA().triangleCount,
        gpuModelB().triangleCount,
        initialQueueCapacity(options),
        static_cast<int>(localCandidateCapacity));
}

// On capacity or allocation failure, leave candidates unset. Refinement then
// enumerates the entire domain instead of inheriting a partial frontier.
static float findCandidates(
    LocalDistanceWorkspace& workspace,
    ModelData const& a,
    ModelData const& b,
    GlobalDistanceOptions& options) {
    try {
        auto local = workspace.findCandidates(a, b);
        // The workspace owns these arrays through synchronous refinement.
        options.candidates = local.coverage;
        options.initialGuess = local.initialGuess;
        return local.gpuTimeMs;
    }
    catch (std::overflow_error const&) {
        return 0;
    }
    catch (gpu::CudaError const& error) {
        if (error.code() != cudaErrorMemoryAllocation) {
            throw;
        }
        (void)cudaGetLastError();
        return 0;
    }
}

Result DistanceQueryApp::run(Options const& options) {
    auto const& a = gpuModelA();
    auto const& b = gpuModelB();
    GlobalDistanceOptions configured{options};
    configured.modelRootA = a.bvh + 1;
    configured.modelRootB = b.bvh + 1;

    auto started = std::chrono::steady_clock::now();
    float localGpuTimeMs = findCandidates(*m_localWorkspace, a, b, configured);
    float localTimeMs = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - started).count();

    auto result = refineDistanceBounds(a, b, configured, nullptr, m_globalWorkspace.get());
    result.localTimeMs = localTimeMs;
    result.localGpuTimeMs = localGpuTimeMs;
    result.localInitializationFailed = !configured.candidates;
    result.totalTimeMs = result.globalTimeMs + localTimeMs;
    return result;
}
