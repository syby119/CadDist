#include "App/DistanceQuery.h"
#include "Distance/PatchPairRefinement.cuh"
#include "Distance/GlobalDistanceQuery.cuh"
#include "Distance/PatchPairQueue.cuh"
#include "Gpu/Utility.h"
#include "Gpu/Stream.h"
#include "Gpu/Buffer/Buffer.h"
#include "App/NurbsSurface.h"
#include "PrecisionSupport.h"

#include <GGM/Algorithm/Distance/TriangleTriangleDistance.h>

#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <limits>
#include <malloc.h>
#include <stdexcept>
#include <utility>
#include <vector>

static void require(bool condition, char const* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

static MixResult globalQuery(
    ModelData const& a,
    ModelData const& b,
    GlobalDistanceOptions const& options,
    cudaStream_t stream = nullptr,
    GlobalDistanceWorkspace* workspace = nullptr) {
    return refineDistanceBounds(a, b, options, stream, workspace);
}

struct TestPatch {
    std::array<Scalar3, 9> controls;
    Scalar3 bounds{};
    std::array<Scalar2, 3> uvs{{{2, -1}, {4, -1}, {2, 2}}};
    uint32_t uCount = 3;
    uint32_t vCount = 3;
    std::array<Scalar, 6> uKnots{{2, 2, 2, 4, 4, 4}};
    std::array<Scalar, 6> vKnots{{-1, -1, -1, 2, 2, 2}};
};

static TestPatch affine(Scalar3 origin, Scalar3 du, Scalar3 dv) {
    TestPatch result;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            result.controls[3 * i + j] =
                ggm::plus(origin, ggm::plus(ggm::mul(du, i * Scalar(0.5)), ggm::mul(dv, j * Scalar(0.5))));
        }
    }
    return result;
}

struct Model {
    std::vector<NurbsSurface*> surfaces;
    gpu::Buffer<Scalar2> uvs;
    gpu::Buffer<int> indices;
    gpu::Buffer<Scalar3> bounds;
    gpu::Buffer<NurbsSurface*> nurbs;

    explicit Model(std::vector<TestPatch> const& patches)
        : uvs(3 * patches.size())
        , indices(patches.size())
        , bounds(patches.size())
        , nurbs(patches.size()) {
        try {
            std::vector<Scalar2> hostUvs;
            std::vector<int> hostIndices;
            std::vector<Scalar3> hostBounds;
            Scalar weights[]{1, 1, 1, 1, 1, 1, 1, 1, 1};
            for (auto const& patch : patches) {
                auto* surface = createNurbsSurface(
                    patch.controls.data(),
                    patch.uCount,
                    patch.vCount,
                    weights,
                    patch.uKnots.data(),
                    2 * patch.uCount,
                    patch.vKnots.data(),
                    2 * patch.vCount);
                require(surface != nullptr, "Cannot create test surface");
                hostIndices.push_back(static_cast<int>(surfaces.size()));
                surfaces.push_back(surface);
                hostBounds.push_back(patch.bounds);
                hostUvs.insert(hostUvs.end(), patch.uvs.begin(), patch.uvs.end());
            }
            CHECK_CUDA(
                cudaMemcpy(uvs.data(), hostUvs.data(), hostUvs.size() * sizeof(Scalar2), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(
                indices.data(), hostIndices.data(), hostIndices.size() * sizeof(int), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(
                bounds.data(), hostBounds.data(), hostBounds.size() * sizeof(Scalar3), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(
                nurbs.data(), surfaces.data(), surfaces.size() * sizeof(NurbsSurface*), cudaMemcpyHostToDevice));
            m_data = {
                .surfaces = nurbs.data(),
                .surfaceCount = static_cast<int>(surfaces.size()),
                .uvs = uvs.data(),
                .secondDerivativeBounds = bounds.data(),
                .triangleToSurface = indices.data(),
                .triangleCount = static_cast<int>(surfaces.size())
            };
        }
        catch (...) {
            for (auto* surface : surfaces) {
                NurbsSurface::destroy(surface);
            }
            throw;
        }
    }

    ~Model() {
        for (auto* surface : surfaces) {
            NurbsSurface::destroy(surface);
        }
    }

    ModelData const& data() const noexcept {
        return m_data;
    }

private:
    ModelData m_data;
};

static SurfacePatchDomain root(int triangle) {
    return {triangle, 0, {0, 0}, {1, 0}, {0, 1}};
}

__host__ __device__ static Scalar2 uvAt(Scalar2 const* uvs, Scalar2 bary) {
    return {
        uvs[0].x + bary.x * (uvs[1].x - uvs[0].x) + bary.y * (uvs[2].x - uvs[0].x),
        uvs[0].y + bary.x * (uvs[1].y - uvs[0].y) + bary.y * (uvs[2].y - uvs[0].y)
    };
}

// Independent double-precision de Boor reference, without the power cache or
// the production evaluator's basis recurrence.
__device__ static void deBoor(double4* points, Scalar const* knots, uint32_t span, uint32_t degree, Scalar parameter) {
    for (uint32_t level = 1; level <= degree; ++level) {
        for (uint32_t j = degree; j >= level; --j) {
            double left = knots[span - degree + j];
            double right = knots[span + 1 + j - level];
            double alpha = right > left ? (double(parameter) - left) / (right - left) : 0;
            points[j] = ggm::plus(ggm::mul(points[j - 1], 1 - alpha), ggm::mul(points[j], alpha));
        }
    }
}

__device__ static double3 pointAt(ModelData model, int triangle, Scalar2 bary) {
    auto uv = uvAt(model.uvs + 3 * triangle, bary);
    auto const& surface = *model.surfaces[model.triangleToSurface[triangle]];
    uint32_t pu = surface.getUDegree();
    uint32_t pv = surface.getVDegree();
    uint32_t uSpan = ggm::findKnotSpanIndex(surface.uCtrlptCnt, pu, surface.uKnots, uv.x);
    uint32_t vSpan = ggm::findKnotSpanIndex(surface.vCtrlptCnt, pv, surface.vKnots, uv.y);
    auto* uPoints = static_cast<double4*>(alloca((size_t(pu) + pv + 2) * sizeof(double4)));
    auto* vPoints = uPoints + pu + 1;
    for (uint32_t i = 0; i <= pu; ++i) {
        for (uint32_t j = 0; j <= pv; ++j) {
            auto p = surface.ctrlpts[size_t(uSpan - pu + i) * surface.vCtrlptCnt + vSpan - pv + j];
            vPoints[j] = {double(p.x), double(p.y), double(p.z), double(p.w)};
        }
        deBoor(vPoints, surface.vKnots, vSpan, pv, uv.y);
        uPoints[i] = vPoints[pv];
    }
    deBoor(uPoints, surface.uKnots, uSpan, pu, uv.x);
    auto p = uPoints[pu];
    return {p.x / p.w, p.y / p.w, p.z / p.w};
}

static __global__ void
referenceWitnessPoints(SurfaceDistanceWitness witness, ModelData a, ModelData b, double3* points) {
    points[0] = pointAt(a, witness.triangleA, witness.baryA);
    points[1] = pointAt(b, witness.triangleB, witness.baryB);
}

__host__ __device__ static Scalar2 domainPoint(SurfacePatchDomain const& domain, Scalar u, Scalar v) {
    return {
        (1 - u - v) * domain.bary0.x + u * domain.bary1.x + v * domain.bary2.x,
        (1 - u - v) * domain.bary0.y + u * domain.bary1.y + v * domain.bary2.y
    };
}

__host__ __device__ static Scalar cross(Scalar2 a, Scalar2 b, Scalar2 c) {
    return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
}

__host__ __device__ static bool contains(SurfacePatchDomain const& domain, Scalar2 p) {
    Scalar area = cross(domain.bary0, domain.bary1, domain.bary2);
    Scalar sign = area < 0 ? -1 : 1;
    Scalar tolerance = testTolerance(Scalar(1e-9)) * ::fabs(area);
    return sign * cross(domain.bary0, domain.bary1, p) >= -tolerance &&
           sign * cross(domain.bary1, domain.bary2, p) >= -tolerance &&
           sign * cross(domain.bary2, domain.bary0, p) >= -tolerance;
}

__global__ static void checkWitnesses(
    int count,
    SurfacePatchPair const* pairs,
    ModelData a,
    ModelData b,
    PatchPairDistanceBounds const* bounds,
    int* failures) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) {
        return;
    }
    failures[i] = 0;
    auto const& result = bounds[i];
    if (result.status != PatchPairBoundsStatus::Valid) {
        return;
    }
    auto const& pair = pairs[i];
    if (!contains(pair.a, result.witnessA) || !contains(pair.b, result.witnessB)) {
        failures[i] = 1;
    }
    auto pa = pointAt(a, pair.a.baseTriangleIndex, result.witnessA);
    auto pb = pointAt(b, pair.b.baseTriangleIndex, result.witnessB);
    Scalar feasible = ::sqrt(ggm::norm2(ggm::minus(pa, pb)));
    Scalar tolerance = testTolerance(Scalar(1e-9)) * (1 + result.upperBound);
    if (::fabs(result.upperBound - feasible) > tolerance) {
        failures[i] = 2;
    }
    // Independent reproducible samples check that the regional lower bound
    // does not exceed any observed feasible distance, including boundaries.
    for (int sample = 0; sample < 64; ++sample) {
        Scalar u = ((sample * 17) % 65) / Scalar(64.0);
        Scalar v = ((sample * 31) % 65) / Scalar(64.0);
        if (u + v > 1) {
            u = 1 - u;
            v = 1 - v;
        }
        auto qa = domainPoint(pair.a, u, v);
        auto qb = domainPoint(pair.b, v, u);
        Scalar distance = ::sqrt(
            ggm::norm2(ggm::minus(pointAt(a, pair.a.baseTriangleIndex, qa), pointAt(b, pair.b.baseTriangleIndex, qb))));
        if (result.lowerBound > distance + tolerance) {
            failures[i] = 3;
        }
    }
}

static std::vector<PatchPairDistanceBounds> evaluate(
    std::vector<SurfacePatchPair> const& pairs,
    ModelData a,
    ModelData b,
    int budget,
    Scalar globalUpperBound = std::numeric_limits<Scalar>::infinity()) {
    int count = static_cast<int>(pairs.size());
    gpu::Stream stream(gpu::Stream::Flags::NonBlocking);
    gpu::Buffer<SurfacePatchPair> devicePairs(count);
    gpu::Buffer<PatchPairDistanceBounds> deviceBounds(count + 2);
    gpu::Buffer<int> deviceFailures(count);
    PatchPairDistanceBounds sentinel{};
    sentinel.lowerBound = -99;
    sentinel.upperBound = -99;
    std::vector<PatchPairDistanceBounds> results(count + 2, sentinel);
    CHECK_CUDA(cudaMemcpyAsync(
        devicePairs.data(),
        pairs.data(),
        pairs.size() * sizeof(SurfacePatchPair),
        cudaMemcpyHostToDevice,
        stream.get()));
    CHECK_CUDA(cudaMemcpyAsync(
        deviceBounds.data(),
        results.data(),
        results.size() * sizeof(PatchPairDistanceBounds),
        cudaMemcpyHostToDevice,
        stream.get()));
    evaluatePatchPairDistanceBounds(
        count, devicePairs.data(), a, b, deviceBounds.data() + 1, budget, stream.get(), false, globalUpperBound);
    checkWitnesses<<<divUp(count, 128), 128, 0, stream.get()>>>(
        count, devicePairs.data(), a, b, deviceBounds.data() + 1, deviceFailures.data());
    CHECK_CUDA(cudaMemcpyAsync(
        results.data(),
        deviceBounds.data(),
        results.size() * sizeof(PatchPairDistanceBounds),
        cudaMemcpyDeviceToHost,
        stream.get()));
    std::vector<int> failures(count);
    CHECK_CUDA(cudaMemcpyAsync(
        failures.data(), deviceFailures.data(), failures.size() * sizeof(int), cudaMemcpyDeviceToHost, stream.get()));
    CHECK_CUDA(cudaStreamSynchronize(stream.get()));
    require(results.front().lowerBound == -99 && results.back().upperBound == -99, "Bounds output guard overwritten");
    for (int failure : failures) {
        require(failure == 0, "Invalid surface witness or lower bound exceeded a sample");
    }
    results.erase(results.begin());
    results.pop_back();
    return results;
}

static void checkGlobalWitness(MixResult const& result, ModelData a, ModelData b) {
    auto const& best = result.closest;
    require(
        best.triangleA >= 0 && best.triangleA < a.triangleCount && best.triangleB >= 0 &&
            best.triangleB < b.triangleCount,
        "Global query returned invalid triangle indices");
    SurfacePatchPair pair{root(best.triangleA), root(best.triangleB)};
    PatchPairDistanceBounds bounds{};
    bounds.lowerBound = result.lowerBound;
    bounds.upperBound = best.distance;
    bounds.witnessA = best.baryA;
    bounds.witnessB = best.baryB;
    bounds.status = PatchPairBoundsStatus::Valid;
    gpu::Buffer<SurfacePatchPair> devicePair(1);
    gpu::Buffer<PatchPairDistanceBounds> deviceBounds(1);
    gpu::Buffer<int> failure(1);
    CHECK_CUDA(cudaMemcpy(devicePair.data(), &pair, sizeof(pair), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(deviceBounds.data(), &bounds, sizeof(bounds), cudaMemcpyHostToDevice));
    checkWitnesses<<<1, 1>>>(1, devicePair.data(), a, b, deviceBounds.data(), failure.data());
    int resultCode = 0;
    CHECK_CUDA(cudaMemcpy(&resultCode, failure.data(), sizeof(resultCode), cudaMemcpyDeviceToHost));
    require(resultCode == 0, "Global query returned an infeasible witness or invalid lower bound");

    // Check the actual API output against independent double de Boor points,
    // rather than only checking the parameters used internally by the queue.
    gpu::Buffer<double3> reference(2);
    referenceWitnessPoints<<<1, 1>>>(best, a, b, reference.data());
    double3 expected[2];
    CHECK_CUDA(cudaMemcpy(expected, reference.data(), sizeof(expected), cudaMemcpyDeviceToHost));
    auto checkPoint = [](Scalar3 actual, double3 expected) {
        double scale = std::max({1.0, std::abs(expected.x), std::abs(expected.y), std::abs(expected.z)});
        double tolerance = 128 * std::numeric_limits<Scalar>::epsilon() * scale;
        require(
            std::isfinite(actual.x) && std::isfinite(actual.y) && std::isfinite(actual.z) &&
                std::abs(double(actual.x) - expected.x) <= tolerance &&
                std::abs(double(actual.y) - expected.y) <= tolerance &&
                std::abs(double(actual.z) - expected.z) <= tolerance,
            "Returned Cartesian witness does not match the independent surface evaluation");
    };
    checkPoint(result.pointA, expected[0]);
    checkPoint(result.pointB, expected[1]);
    double dx = double(result.pointA.x) - result.pointB.x;
    double dy = double(result.pointA.y) - result.pointB.y;
    double dz = double(result.pointA.z) - result.pointB.z;
    double distanceSquared = dx * dx + dy * dy + dz * dz;
    double tolerance = 32 * std::numeric_limits<Scalar>::epsilon() * std::max(1.0, distanceSquared);
    require(
        std::isfinite(result.distanceSquared) &&
            std::abs(double(result.distanceSquared) - distanceSquared) <= tolerance &&
            result.upperBound == best.distance &&
            std::sqrt(distanceSquared) <= result.upperBound + testTolerance(Scalar(1e-10)),
        "Returned points, distance squared and upper bound disagree");
}

static void requireConverged(MixResult const& result, Scalar expected) {
    if (result.status != DistanceStatus::Converged) {
        std::cerr << "Global status=" << distanceStatusName(result.status) << " interval=[" << result.lowerBound << ','
                  << result.closest.distance << "] iterations=" << result.iterations
                  << " initial=" << result.initialPairCount << " active=" << result.activePairCount << '\n';
    }
    require(result.status == DistanceStatus::Converged, "Global query did not converge");
    require(
        result.lowerBound <= expected + testTolerance(Scalar(1e-10)) &&
            result.closest.distance >= expected - testTolerance(Scalar(1e-10)) &&
            result.closest.distance - result.lowerBound <= result.distanceTolerance + testTolerance(Scalar(1e-10)),
        "Known global minimum is outside the returned interval");
}

static std::vector<TestPatch> fixtures() {
    std::vector<TestPatch> patches;
    patches.push_back(affine({0, 0, 0}, {1, 0, 0}, {0, 1, 0}));
    patches.push_back(affine({0, 0, 3}, {1, 0, 0}, {0, 1, 0}));
    patches.push_back(affine({Scalar(0.25), Scalar(0.25), -1}, {0, Scalar(0.5), 0}, {0, 0, 2}));
    patches.push_back(affine({Scalar(0.2), Scalar(0.2), 0}, {Scalar(0.2), 0, 0}, {0, Scalar(0.2), 0}));
    patches.push_back(affine({0, 0, 0}, {0, 0, 0}, {0, 0, 0}));
    patches.push_back(affine({3, 4, 0}, {0, 0, 0}, {0, 0, 0}));
    patches.push_back(affine({0, 0, 0}, {1, 0, 0}, {0, 0, 0}));
    patches.push_back(affine({Scalar(0.5), 1, 0}, {0, 0, 0}, {0, 0, 1}));
    auto bowl = patches[0];
    Scalar coefficients[]{Scalar(0.0625), -Scalar(0.1875), Scalar(0.5625)};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            bowl.controls[3 * i + j].z = Scalar(0.5) * (coefficients[i] + coefficients[j]);
        }
    }
    bowl.bounds = {Scalar(0.25), 0, Scalar(1.0) / 9}; // Non-unit U=[2,4], V=[-1,2].
    patches.push_back(bowl);
    patches.push_back(affine({0, 0, -1}, {1, 0, 0}, {0, 1, 0}));
    Scalar offset = CADDIST_USE_DOUBLE ? Scalar(1e8) : Scalar(1024);
    patches.push_back(affine({offset, -offset, offset}, {1, 0, 0}, {0, 1, 0}));
    patches.push_back(affine({offset, -offset, offset + 3}, {1, 0, 0}, {0, 1, 0}));
    patches.push_back(affine({0, 0, 0}, {Scalar(1e-7), 0, 0}, {0, Scalar(1e-7), 0}));
    patches.push_back(affine({0, 0, Scalar(3e-7)}, {Scalar(1e-7), 0, 0}, {0, Scalar(1e-7), 0}));
    for (int i = 0; i < 12; ++i) {
        patches.push_back(affine(
            {std::sin(i * Scalar(0.9)), std::cos(i * Scalar(0.7)), std::sin(i * Scalar(0.3))},
            {std::cos(i * Scalar(0.4)), std::sin(i * Scalar(0.6)), Scalar(0.1) * i},
            {std::sin(i * Scalar(0.5)), std::cos(i * Scalar(0.8)), Scalar(0.2)}));
    }
    // A parabolic strip and a point produce two unequal local minima of
    // squared distance, even though both surfaces are smooth polynomials.
    auto arch = affine({0, 0, 0}, {Scalar(0.1), 0, 0}, {0, 1, 0});
    Scalar archCoefficients[]{Scalar(0.25), -Scalar(0.25), Scalar(0.25)};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            arch.controls[3 * i + j].z = archCoefficients[i];
        }
    }
    arch.bounds = {Scalar(0.5), 0, 0};
    patches.push_back(arch);
    patches.push_back(affine({Scalar(0.055), Scalar(0.1), Scalar(0.1)}, {0, 0, 0}, {0, 0, 0}));
    return patches;
}

static void analyticTest(Model const& model, std::vector<TestPatch> const& patches) {
    std::vector<SurfacePatchPair> known;
    for (auto indices :
         {std::array{0, 1},
          std::array{0, 2},
          std::array{0, 3},
          std::array{4, 5},
          std::array{6, 7},
          std::array{10, 11},
          std::array{12, 13}}) {
        known.push_back({root(indices[0]), root(indices[1])});
    }
    auto exact = evaluate(known, model.data(), model.data(), 0);
    Scalar expected[]{3, 0, 0, 5, 1, 3, Scalar(3e-7)};
    for (size_t i = 0; i < known.size(); ++i) {
        require(exact[i].status == PatchPairBoundsStatus::Valid, "Analytic plane query failed");
        require(
            std::abs(exact[i].lowerBound - expected[i]) < testTolerance(Scalar(1e-10)) &&
                std::abs(exact[i].upperBound - expected[i]) < testTolerance(Scalar(1e-10)),
            "Affine or degenerate query did not close its interval");
    }
    std::vector<SurfacePatchPair> pairs;
    for (int i = 0; i < 137; ++i) {
        int a = i % static_cast<int>(patches.size());
        int b = (i * 7 + 1) % static_cast<int>(patches.size());
        int archIndex = static_cast<int>(patches.size()) - 2;
        if (a == 8 || a == archIndex) {
            a = 0;
        }
        if (b == 8 || b == archIndex) {
            b = 1;
        }
        auto pair = SurfacePatchPair{root(a), root(b)};
        if (i % 2) {
            std::swap(pair.a.bary1, pair.a.bary2);
        }
        if (i % 3) {
            pair.a.depth = 2;
            pair.a.bary1 = {Scalar(0.25), 0};
            pair.a.bary2 = {0, Scalar(0.25)};
        }
        pairs.push_back(pair);
    }
    auto zero = evaluate(pairs, model.data(), model.data(), 0);
    auto one = evaluate(pairs, model.data(), model.data(), 1);
    auto fifty = evaluate(pairs, model.data(), model.data(), 50);
    for (size_t i = 0; i < pairs.size(); ++i) {
        auto vertices = [&](SurfacePatchDomain const& domain) {
            auto const& patch = patches[domain.baseTriangleIndex];
            std::array<Scalar3, 3> result;
            int j = 0;
            for (auto bary : {domain.bary0, domain.bary1, domain.bary2}) {
                auto uv = uvAt(patch.uvs.data(), bary);
                auto p = patch.controls[0];
                auto du = ggm::minus(patch.controls[6], p);
                auto dv = ggm::minus(patch.controls[2], p);
                result[j++] = ggm::plus(p, ggm::plus(ggm::mul(du, (uv.x - 2) / 2), ggm::mul(dv, (uv.y + 1) / 3)));
            }
            return result;
        };
        auto a = vertices(pairs[i].a);
        auto b = vertices(pairs[i].b);
        Scalar reference = std::sqrt(ggm::getTriangleTriangleDistance2(a[0], a[1], a[2], b[0], b[1], b[2]));
        Scalar coordinateScale = 1;
        for (auto p : {a[0], a[1], a[2], b[0], b[1], b[2]}) {
            coordinateScale =
                std::fmax(coordinateScale, std::fmax(std::abs(p.x), std::fmax(std::abs(p.y), std::abs(p.z))));
        }
        Scalar tolerance = testTolerance(Scalar(1e-11)) * (1 + reference) +
                           128 * std::numeric_limits<Scalar>::epsilon() * coordinateScale;
        require(
            zero[i].status == PatchPairBoundsStatus::Valid && one[i].status == PatchPairBoundsStatus::Valid &&
                fifty[i].status == PatchPairBoundsStatus::Valid,
            "Affine batch query failed");
        require(
            std::abs(zero[i].lowerBound - reference) <= tolerance &&
                std::abs(zero[i].upperBound - reference) <= tolerance,
            "Primal/dual planar solve disagrees with reference");
        require(
            one[i].upperBound <= zero[i].upperBound && fifty[i].upperBound <= one[i].upperBound,
            "FW discarded a better feasible point");
        require(fifty[i].fwIterations == 50, "Finite affine query did not use the fixed FW budget");
    }
}

static void curvedTest(Model const& model) {
    SurfacePatchPair pair{root(8), root(9)};
    auto zero = evaluate({pair}, model.data(), model.data(), 0)[0];
    auto fifty = evaluate({pair}, model.data(), model.data(), 50)[0];
    require(zero.lowerBound <= 1 && zero.upperBound >= 1, "Quadratic minimum is outside the interval");
    require(fifty.upperBound < zero.upperBound, "FW did not improve the curved-patch candidate");
    Scalar initialWidth = zero.upperBound - zero.lowerBound;
    for (int iteration = 0; iteration < 8; ++iteration) {
        auto bounds = evaluate({pair}, model.data(), model.data(), 0)[0];
        require(
            bounds.status == PatchPairBoundsStatus::Valid && bounds.lowerBound <= 1 + testTolerance(Scalar(1e-12)) &&
                bounds.upperBound >= 1 - testTolerance(Scalar(1e-12)),
            "Known interior minimum left the refined interval");
        require(
            bounds.upperBound - bounds.lowerBound <=
                2 * (bounds.deviationA + bounds.deviationB) + testTolerance(Scalar(1e-12)),
            "Curved interval exceeds the deviation guarantee");
        if (iteration == 7) {
            require(
                bounds.upperBound - bounds.lowerBound < initialWidth / 1000,
                "Subdivision failed to tighten the curved-patch distance interval");
            break;
        }
        gpu::Buffer<SurfacePatchPair> parent(1);
        gpu::Buffer<PatchPairRefinementMetrics> metric(1);
        gpu::Buffer<SurfacePatchPair> children(4);
        gpu::Buffer<PatchPairSplitDecision> decision(1);
        PatchPairRefinementMetrics hostMetric{
            bounds.lowerBound,
            bounds.upperBound,
            bounds.deviationA,
            bounds.deviationB,
            bounds.chordDiameterA,
            bounds.chordDiameterB
        };
        CHECK_CUDA(cudaMemcpy(parent.data(), &pair, sizeof(pair), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(metric.data(), &hostMetric, sizeof(hostMetric), cudaMemcpyHostToDevice));
        subdivideSurfacePatchPairs(1, parent.data(), metric.data(), children.data(), decision.data());
        std::array<SurfacePatchPair, 4> hostChildren;
        PatchPairSplitDecision hostDecision;
        CHECK_CUDA(cudaMemcpy(hostChildren.data(), children.data(), sizeof(hostChildren), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(&hostDecision, decision.data(), sizeof(hostDecision), cudaMemcpyDeviceToHost));
        require(
            hostDecision.side == PatchPairSplitSide::A && hostDecision.childCount == 4, "Curved side was not refined");
        bool found = false;
        for (auto const& child : hostChildren) {
            if (contains(child.a, {Scalar(0.25), Scalar(0.25)})) {
                pair = child;
                found = true;
                break;
            }
        }
        require(found, "Subdivision lost the known interior minimum");
    }
}

static void powerCacheIsolationTest() {
    Model a({affine({0, 0, 0}, {1, 0, 0}, {0, 1, 0})});
    Model b({affine({0, 0, 3}, {1, 0, 0}, {0, 1, 0})});
    NurbsSurface surface;
    CHECK_CUDA(cudaMemcpy(&surface, b.surfaces[0], sizeof(surface), cudaMemcpyDeviceToHost));
    Scalar4 constant;
    CHECK_CUDA(cudaMemcpy(&constant, surface.coefs, sizeof(constant), cudaMemcpyDeviceToHost));
    // Make the approximate evaluator report separation 1 instead of 3. The
    // original controls still define the plane at z=3, so bounds must ignore
    // this deliberately inaccurate cache while FW continues to use it.
    constant.z -= 2 * constant.w;
    CHECK_CUDA(cudaMemcpy(surface.coefs, &constant, sizeof(constant), cudaMemcpyHostToDevice));
    SurfacePatchPair pair{root(0), root(0)};
    for (int budget : {0, 50}) {
        auto result = evaluate({pair}, a.data(), b.data(), budget)[0];
        require(
            result.status == PatchPairBoundsStatus::Valid &&
                std::abs(result.lowerBound - 3) <= testTolerance(Scalar(1e-12)) &&
                std::abs(result.upperBound - 3) <= testTolerance(Scalar(1e-12)),
            "Approximate power-cache values leaked into surface distance bounds");
        require(result.fwIterations == budget, "Hybrid evaluator changed the fixed FW iteration budget");
    }
    GlobalDistanceOptions options;
    options.queueCapacity = 64;
    auto result = globalQuery(a.data(), b.data(), options);
    requireConverged(result, 3);
    checkGlobalWitness(result, a.data(), b.data());
    options.initialGuess = {0, 0, 0, {0, 0}, {0, 0}};
    auto seeded = globalQuery(a.data(), b.data(), options);
    require(
        seeded.initialGuessAccepted && std::abs(seeded.initialGuessDistance - 3) <= testTolerance(Scalar(1e-12)),
        "Local's approximate cache value leaked into the verified Global seed");
    requireConverged(seeded, 3);
}

static void fwPruningTest(Model const& model) {
    std::vector<SurfacePatchPair> pairs{{root(0), root(1)}, {root(0), root(2)}, {root(8), root(9)}};
    auto results = evaluate(pairs, model.data(), model.data(), 50, 2);
    require(
        results[0].status == PatchPairBoundsStatus::Valid && results[0].fwIterations == 0 &&
            std::abs(results[0].lowerBound - 3) <= testTolerance(Scalar(1e-12)) &&
            std::abs(results[0].upperBound - 3) <= testTolerance(Scalar(1e-12)),
        "Incumbent pruning lost a feasible witness or ran an unnecessary FW search");
    require(
        results[1].fwIterations == 50 && results[2].fwIterations == 50 &&
            results[1].upperBound <= testTolerance(Scalar(1e-12)) && results[2].lowerBound <= 1 &&
            results[2].upperBound >= 1,
        "Incumbent pruning suppressed FW in a competitive region");
}

static void translatedPlaneEvaluationTest() {
    // Match the wheel pair's world-coordinate scale and plane separation.
    // All homogeneous weights are one: evaluating a constant height must not
    // move it merely because the UV sample changes.
    Scalar heightA = 10;
    Scalar heightB = Scalar(291.49997607057003);
    auto plane = [](Scalar height) {
        TestPatch patch{};
        patch.uCount = patch.vCount = 2;
        Scalar u0 = Scalar(0.041941840900089997), u1 = Scalar(0.95612115358399996);
        Scalar v0 = Scalar(0.045438305217929999), v1 = Scalar(0.95726840088499998);
        patch.uKnots = {u0, u0, u1, u1};
        patch.vKnots = {v0, v0, v1, v1};
        patch.uvs = {{{u0, v0}, {u1, v0}, {u0, v1}}};
        patch.controls[0] = {-1356, -255, height};
        patch.controls[1] = {-1356, 257, height};
        patch.controls[2] = {-843, -255, height};
        patch.controls[3] = {-843, 257, height};
        return patch;
    };
    Model a({plane(heightA)}), b({plane(heightB)});
    gpu::Buffer<SurfaceDistanceWitness> deviceWitness(1);
    for (int sample = 0; sample < 64; ++sample) {
        Scalar u = Scalar((17 * sample) % 65) / 67;
        Scalar v = Scalar((31 * sample) % 65) / 67;
        if (u + v > 1) {
            u = 1 - u;
            v = 1 - v;
        }
        SurfaceDistanceWitness proposal{0, 0, 0, {u, v}, {u, v}};
        reevaluateSurfaceDistanceWitness(proposal, a.data(), b.data(), deviceWitness.data());
        SurfaceDistanceWitness witness;
        deviceWitness.copyToHost(&witness);
        require(
            witness.pointA.z == heightA && witness.pointB.z == heightB,
            "Control-point evaluation moved an axis-aligned plane");
        require(
            witness.pointA.x == witness.pointB.x && witness.pointA.y == witness.pointB.y &&
                double(witness.distance) >= double(heightB) - heightA,
            "Translated-plane witness underestimated its known separation");
    }
    GlobalDistanceOptions options;
    options.queueCapacity = 64;
    options.relativeTolerance = Scalar(1.7890579329105094e-6);
    auto result = globalQuery(a.data(), b.data(), options);
    requireConverged(result, heightB - heightA);
    require(
        result.precisionCount == 0 && result.invalidCount == 0,
        "A constant-height plane produced contradictory regional bounds");
    checkGlobalWitness(result, a.data(), b.data());
}

static void nearContactPrecisionTest() {
#if !CADDIST_USE_DOUBLE
    // Two charts of the same affine surface overlap. Float evaluation can
    // produce a tiny positive chord lower bound with a zero feasible witness.
    // Exercise both greedy initialization and the normal refinement queue.
    auto patch = affine({1, 2, Scalar(.5)}, {4, 2, 1}, {2, 8, 4});
    auto clipped = patch;
    Scalar shift = Scalar(25) / 4000;
    clipped.uvs = {{{2 + shift, -1 + shift}, {4 - shift, -1 + shift}, {2 + shift, 2 - shift}}};
    Model a({patch}), b({clipped});
    GlobalDistanceOptions options;
    options.queueCapacity = 4;
    options.maxIterations = 0;
    auto seeded = globalQuery(a.data(), b.data(), options);
    requireConverged(seeded, 0);
    require(
        seeded.closest.distance == 0 && seeded.activePairCount == 0 && seeded.pendingPairCount == 0,
        "A zero-distance seed was vetoed by a regional precision flag");
    checkGlobalWitness(seeded, a.data(), b.data());
    options.initialGuess = {0, 0, 0, {0, 0}, {0, 0}};
    gpu::Stream stream(gpu::Stream::Flags::NonBlocking);
    auto queued = globalQuery(a.data(), b.data(), options, stream.get());
    requireConverged(queued, 0);
    require(
        queued.initialGuessAccepted && queued.initialGuessDistance > queued.distanceTolerance &&
            queued.initialPairCount == 1 && queued.closest.distance == 0 && queued.activePairCount == 0 &&
            queued.pendingPairCount == 0,
        "A queued zero-distance witness left unresolved work or a precision-limit status");
    checkGlobalWitness(queued, a.data(), b.data());

    // A positive feasible distance cannot prove exact contact at tolerance 0.
    // The same witness does establish the requested nonzero error when loose
    // enough, without trusting the contradictory regional lower bound.
    // Power-of-two scaling keeps the old roundoff fixture and independent
    // reference comparison away from large-coordinate cancellation.
    patch = affine(
        {Scalar(100) / 128, Scalar(200) / 128, Scalar(50) / 128},
        {Scalar(4) / 128, Scalar(2) / 128, Scalar(1) / 128},
        {Scalar(2) / 128, Scalar(8) / 128, Scalar(4) / 128});
    clipped = patch;
    shift = Scalar(367) / 4000;
    clipped.uvs = {{{2 + shift, -1 + shift}, {4 - shift, -1 + shift}, {2 + shift, 2 - shift}}};
    Model c({patch}), d({clipped});
    options.initialGuess = {};
    options.relativeTolerance = 0;
    auto strict = globalQuery(c.data(), d.data(), options);
    // Stable control interpolation may resolve this old roundoff fixture to
    // an exact zero witness. Otherwise a positive distance at tolerance zero
    // must remain unresolved; it cannot be promoted to exact contact.
    if (strict.closest.distance == 0) {
        requireConverged(strict, 0);
    }
    else {
        require(
            strict.status == DistanceStatus::PrecisionLimit && strict.closest.distance > 0 && strict.precisionCount > 0,
            "A positive witness outside tolerance falsely certified exact contact");
    }
    checkGlobalWitness(strict, c.data(), d.data());
    options.relativeTolerance = Scalar(1e-4);
    auto near = globalQuery(c.data(), d.data(), options, stream.get());
    requireConverged(near, 0);
    require(
        near.lowerBound == 0 && near.activePairCount == 0 && near.pendingPairCount == 0,
        "A verified feasible upper failed to establish the global nonnegative interval");
    checkGlobalWitness(near, c.data(), d.data());
#endif
}

static void invalidTest(Model& model) {
    std::vector<SurfacePatchPair> pairs(8, {root(0), root(1)});
    pairs[0].a.baseTriangleIndex = -1;
    pairs[1].a.baseTriangleIndex = model.data().triangleCount;
    pairs[2].a.bary0 = {-Scalar(0.1), 0};
    pairs[3].a.depth = maxSurfacePatchSubdivisionDepth + 1;
    int badSurface = model.data().surfaceCount;
    CHECK_CUDA(cudaMemcpy(model.indices.data() + 4, &badSurface, sizeof(int), cudaMemcpyHostToDevice));
    pairs[4].a = root(4);
    Scalar3 badBound{std::numeric_limits<Scalar>::quiet_NaN(), 0, 0};
    CHECK_CUDA(cudaMemcpy(model.bounds.data() + 5, &badBound, sizeof(badBound), cudaMemcpyHostToDevice));
    pairs[5].a = root(5);
    Scalar2 badUv{500, 0};
    CHECK_CUDA(cudaMemcpy(model.uvs.data() + 18, &badUv, sizeof(badUv), cudaMemcpyHostToDevice));
    pairs[6].a = root(6);
    badBound = {std::numeric_limits<Scalar>::max(), 0, 0};
    CHECK_CUDA(cudaMemcpy(model.bounds.data() + 7, &badBound, sizeof(badBound), cudaMemcpyHostToDevice));
    pairs[7].a = root(7);
    auto results = evaluate(pairs, model.data(), model.data(), 50);
    for (size_t i = 0; i < results.size(); ++i) {
        auto const& result = results[i];
        require(
            result.status == (i == 7 ? PatchPairBoundsStatus::NumericalFailure : PatchPairBoundsStatus::InvalidInput),
            "Invalid input was not reported");
        require(result.lowerBound == 0 && std::isinf(result.upperBound), "Invalid region could be incorrectly pruned");
    }
}

static void nonconvexTest(Model const& model) {
    // With q=t-0.5, minimize 0.01*(q-0.05)^2 + (q^2-0.1)^2.
    // Its derivative is 4*q^3 - 0.38*q - 0.001, with two minima.
    auto minimum = [](Scalar low, Scalar high) {
        for (int i = 0; i < 80; ++i) {
            Scalar q = (low + high) / 2;
            if (4 * q * q * q - Scalar(0.38) * q - Scalar(0.001) < 0) {
                low = q;
            }
            else {
                high = q;
            }
        }
        Scalar q = (low + high) / 2;
        return std::sqrt(
            Scalar(0.01) * (q - Scalar(0.05)) * (q - Scalar(0.05)) + (q * q - Scalar(0.1)) * (q * q - Scalar(0.1)));
    };
    Scalar global = minimum(Scalar(0.2), Scalar(0.5));
    Scalar local = minimum(-Scalar(0.5), -Scalar(0.2));
    require(global < local, "Nonconvex fixture does not have unequal minima");
    int arch = model.data().triangleCount - 2;
    SurfacePatchPair pair{root(arch), root(arch + 1)};
    auto zero = evaluate({pair}, model.data(), model.data(), 0)[0];
    auto fifty = evaluate({pair}, model.data(), model.data(), 50)[0];
    require(
        zero.status == PatchPairBoundsStatus::Valid && fifty.status == PatchPairBoundsStatus::Valid,
        "Nonconvex pair evaluation failed");
    require(
        fifty.lowerBound <= global && fifty.upperBound >= global - testTolerance(Scalar(1e-12)) &&
            fifty.upperBound <= zero.upperBound,
        "Nonconvex global minimum is outside the distance interval");
}

static void spinTest(std::filesystem::path const& data) {
    DistanceQueryApp app((data / "spin1.ibrep2").string(), (data / "spin2.ibrep2").string());
    auto const& a = app.gpuModelA();
    auto const& b = app.gpuModelB();
    std::vector<SurfacePatchPair> pairs;
    for (int i = 0; i < 129; ++i) {
        pairs.push_back({root((i * 13) % a.triangleCount), root((i * 37) % b.triangleCount)});
    }
    auto zero = evaluate(pairs, a, b, 0);
    auto fifty = evaluate(pairs, a, b, 50);
    for (size_t i = 0; i < pairs.size(); ++i) {
        require(
            zero[i].status == PatchPairBoundsStatus::Valid && fifty[i].status == PatchPairBoundsStatus::Valid,
            "Spin pair bounds failed");
        require(
            fifty[i].lowerBound <= fifty[i].upperBound && fifty[i].upperBound <= zero[i].upperBound,
            "Invalid spin interval or FW lost the baseline candidate");
    }
    MixOptions options;
    auto result = app.runMix(options);
    if (result.status != DistanceStatus::Converged) {
        std::cerr << "Spin Mix status=" << distanceStatusName(result.status) << " interval=[" << result.lowerBound
                  << ',' << result.closest.distance << "] iterations=" << result.iterations
                  << " initial=" << result.initialPairCount << " active=" << result.activePairCount << '\n';
    }
    require(
        result.status == DistanceStatus::Converged &&
            result.closest.distance - result.lowerBound <= result.distanceTolerance,
        "Spin Mix query did not establish its requested tolerance");
    checkGlobalWitness(result, a, b);
    std::cout.precision(17);
    std::cout << "Spin Mix interval: [" << result.lowerBound << ", " << result.closest.distance
              << "] iterations=" << result.iterations << " initial=" << result.initialPairCount
              << " active=" << result.activePairCount << '\n';
    auto limited = options;
    limited.maxIterations = 0;
    limited.relativeTolerance = 0;
    auto unresolved = app.runMix(limited);
    require(
        unresolved.status == DistanceStatus::IterationLimit && unresolved.closest.distance > unresolved.lowerBound,
        "Application hid an unresolved iteration-limited query");
    checkGlobalWitness(unresolved, a, b);
}

static void globalQueryTest(std::vector<TestPatch> const& patches) {
    GlobalDistanceWorkspace workspace;
    workspace.reserve(8, 8, 4096, 8);
    // Reuse the same storage through different models, streams, zero-distance
    // early returns, invalid inputs, tiny spilling queues and adaptive growth.
    // Every second call must reproduce the result after moving the retained
    // storage, with a fresh search state and valid transferred CUDA resources.
    auto reuseQuery =
        [&](ModelData a, ModelData b, GlobalDistanceOptions const& options, cudaStream_t stream = nullptr) {
            auto result = globalQuery(a, b, options, stream, &workspace);
            GlobalDistanceWorkspace moved(std::move(workspace));
            auto replay = globalQuery(a, b, options, stream, &moved);
            workspace = std::move(moved);
            require(
                result.status == replay.status && result.lowerBound == replay.lowerBound &&
                    result.closest.distance == replay.closest.distance,
                "Moved Global workspace retained stale bounds or lost CUDA resources");
            if (std::isfinite(replay.closest.distance)) {
                checkGlobalWitness(replay, a, b);
            }
            return result;
        };
    GlobalDistanceOptions options;
    options.queueCapacity = 4096;
    options.fwIterations = 0;
    options.relativeTolerance = testTolerance(Scalar(1e-8));
    Scalar expected[]{3, 0, 0, 5, 1, 3, Scalar(3e-7)};
    int test = 0;
    for (auto indices :
         {std::array{0, 1},
          std::array{0, 2},
          std::array{0, 3},
          std::array{4, 5},
          std::array{6, 7},
          std::array{10, 11},
          std::array{12, 13}}) {
        Model a({patches[indices[0]]});
        Model b({patches[indices[1]]});
        auto result = reuseQuery(a.data(), b.data(), options);
        requireConverged(result, expected[test++]);
        checkGlobalWitness(result, a.data(), b.data());
    }
    auto opposite = patches[8];
    for (auto& p : opposite.controls) {
        p.z = -1 - p.z;
    }
    Model bowlA({patches[8]});
    Model bowlB({opposite});
    auto curved = reuseQuery(bowlA.data(), bowlB.data(), options);
    requireConverged(curved, 1);
    require(curved.iterations > 0, "Curved global fixture did not exercise subdivision");
    checkGlobalWitness(curved, bowlA.data(), bowlB.data());
    {
        gpu::Stream stream(gpu::Stream::Flags::NonBlocking);
        auto streamed = reuseQuery(bowlA.data(), bowlB.data(), options, stream.get());
        requireConverged(streamed, 1);
        require(
            streamed.iterations == curved.iterations && streamed.lowerBound == curved.lowerBound &&
                streamed.closest.distance == curved.closest.distance,
            "Non-default stream returned stale global-query feedback");
        checkGlobalWitness(streamed, bowlA.data(), bowlB.data());
    }
    // The squared distance has two unequal interior local minima. Verify the
    // full global query against the smaller cubic stationary root without FW.
    Model arch({patches[patches.size() - 2]});
    Model point({patches.back()});
    Scalar low = Scalar(0.2);
    Scalar high = Scalar(0.5);
    for (int i = 0; i < 80; ++i) {
        Scalar q = (low + high) / 2;
        if (4 * q * q * q - Scalar(0.38) * q - Scalar(0.001) < 0) {
            low = q;
        }
        else {
            high = q;
        }
    }
    Scalar q = (low + high) / 2;
    Scalar global = std::sqrt(
        Scalar(0.01) * (q - Scalar(0.05)) * (q - Scalar(0.05)) + (q * q - Scalar(0.1)) * (q * q - Scalar(0.1)));
    auto nonconvex = reuseQuery(arch.data(), point.data(), options);
    requireConverged(nonconvex, global);
    checkGlobalWitness(nonconvex, arch.data(), point.data());
    {
        // Empty Local output must retain curved and nonconvex domains, whose
        // nearest points cannot be certified from just the chord triangles.
        auto auditedOptions = options;
        auditedOptions.useLocalCandidates = true;
        auto auditedBowl = reuseQuery(bowlA.data(), bowlB.data(), auditedOptions);
        requireConverged(auditedBowl, 1);
        checkGlobalWitness(auditedBowl, bowlA.data(), bowlB.data());
        auto auditedArch = reuseQuery(arch.data(), point.data(), auditedOptions);
        requireConverged(auditedArch, global);
        require(auditedArch.recoveredPairCount > 0, "Chord screening incorrectly discarded a curved, nonconvex domain");
        checkGlobalWitness(auditedArch, arch.data(), point.data());
    }
    // Loose but valid derivative bounds make the greedy BVH seed choose the
    // far decoy. An unsampled triangle in an odd-sized hierarchy is closer.
    Model source({patches[4]});
    auto decoy = affine({10, 0, 0}, {0, 0, 0}, {0, 0, 0});
    decoy.bounds = {200, 0, 0};
    Model target(
        {decoy,
         affine({1, 0, 0}, {0, 0, 0}, {0, 0, 0}),
         affine({4, 0, 0}, {0, 0, 0}, {0, 0, 0}),
         affine({8, 0, 0}, {0, 0, 0}, {0, 0, 0}),
         affine({12, 0, 0}, {0, 0, 0}, {0, 0, 0})});
    auto hidden = reuseQuery(source.data(), target.data(), options);
    requireConverged(hidden, 1);
    require(
        hidden.initialPairCount == 4 && hidden.closest.triangleB == 1,
        "Global initialization missed an unseeded triangle or an odd BVH leaf");
    checkGlobalWitness(hidden, source.data(), target.data());
    {
        auto seededOptions = options;
        seededOptions.initialGuess = {0, 0, 1, {0, 0}, {0, 0}};
        gpu::Stream stream(gpu::Stream::Flags::NonBlocking);
        auto seeded = reuseQuery(source.data(), target.data(), seededOptions, stream.get());
        requireConverged(seeded, 1);
        require(
            seeded.initialGuessAccepted && seeded.initialGuessDistance == 1 && seeded.initialUpperBound == 1 &&
                seeded.initialPairCount < hidden.initialPairCount,
            "Verified seed did not reduce initial candidate enumeration");
        checkGlobalWitness(seeded, source.data(), target.data());
        seededOptions.maxIterations = 0;
        auto unresolved = reuseQuery(source.data(), target.data(), seededOptions);
        require(
            unresolved.status == DistanceStatus::IterationLimit &&
                unresolved.lowerBound < unresolved.closest.distance && unresolved.closest.distance == 1,
            "A feasible Local seed incorrectly certified Global convergence");
        seededOptions = options;
        seededOptions.initialGuess = {0, 0, 99, {0, 0}, {0, 0}};
        auto invalidSeed = reuseQuery(source.data(), target.data(), seededOptions);
        requireConverged(invalidSeed, 1);
        require(
            !invalidSeed.initialGuessAccepted && invalidSeed.initialPairCount == hidden.initialPairCount,
            "Invalid Local seed changed Global candidate coverage");
        seededOptions.initialGuess = {0, 0, 1, {Scalar(-0.1), 0}, {0, 0}};
        auto outsideSeed = reuseQuery(source.data(), target.data(), seededOptions);
        requireConverged(outsideSeed, 1);
        require(!outsideSeed.initialGuessAccepted, "Infeasible seed parameters were accepted");
        seededOptions.initialGuess = {1234, 0, 0, {0, 0}, {0, 0}};
        auto zeroSeed = reuseQuery(source.data(), source.data(), seededOptions);
        requireConverged(zeroSeed, 0);
        require(
            zeroSeed.initialGuessAccepted && zeroSeed.initialGuessDistance == 0 && zeroSeed.initialPairCount == 0,
            "Verified zero-distance seed did not establish the nonnegative global minimum");
    }
    {
        // Reuse Local's narrow-phase pairs, rather than sampling unrelated BVH
        // partners. Tiny pages exercise pruning with each newly improved U.
        std::array<int2, 5> shortlist{{{0, 4}, {0, 1}, {-1, -1}, {0, 99}, {0, 2}}};
        gpu::Buffer<int2> deviceShortlist(shortlist.size());
        CHECK_CUDA(cudaMemcpy(deviceShortlist.data(), shortlist.data(), sizeof(shortlist), cudaMemcpyHostToDevice));
        auto seededOptions = options;
        seededOptions.initialGuess = {0, 0, 0, {0, 0}, {0, 0}}; // feasible but loose U=10
        seededOptions.localSeedPairs = deviceShortlist.data();
        seededOptions.localSeedPairCount = static_cast<int>(shortlist.size());
        seededOptions.queueCapacity = 1;
        gpu::Stream stream(gpu::Stream::Flags::NonBlocking);
        auto refinedSeed = reuseQuery(source.data(), target.data(), seededOptions, stream.get());
        requireConverged(refinedSeed, 1);
        require(
            refinedSeed.initialGuessDistance == 10 && refinedSeed.initialUpperBound == 1 &&
                refinedSeed.localSeedPairCount == 3 && refinedSeed.localSeedPrunedCount == 2 &&
                refinedSeed.localSeedEvaluatedCount == 1 && refinedSeed.initialPairCount == 1 &&
                refinedSeed.peakResidentPairCount <= 1,
            "Local shortlist was not pruned with the feasible, updated upper bound");
        checkGlobalWitness(refinedSeed, source.data(), target.data());

        // A shortlist establishes an upper bound, never full-model coverage.
        // Omitting the true nearest pair must still allow Global to find it.
        int2 decoyOnly{0, 0};
        CHECK_CUDA(cudaMemcpy(deviceShortlist.data(), &decoyOnly, sizeof(decoyOnly), cudaMemcpyHostToDevice));
        seededOptions.localSeedPairCount = 1;
        auto covered = reuseQuery(source.data(), target.data(), seededOptions);
        requireConverged(covered, 1);
        require(
            covered.initialUpperBound == 10 && covered.initialPairCount == hidden.initialPairCount &&
                covered.closest.triangleB == 1,
            "Local shortlist incorrectly replaced full Global candidate coverage");

        // With no point proposal, a valid shortlist seeds the query directly;
        // the old greedy seed would instead select the distant decoy at 10.
        int2 pairAtFour{0, 2};
        CHECK_CUDA(cudaMemcpy(deviceShortlist.data(), &pairAtFour, sizeof(pairAtFour), cudaMemcpyHostToDevice));
        seededOptions.initialGuess = {};
        auto pairSeed = reuseQuery(source.data(), target.data(), seededOptions);
        requireConverged(pairSeed, 1);
        require(
            !pairSeed.initialGuessAccepted && pairSeed.initialUpperBound == 4 && pairSeed.localSeedEvaluatedCount == 1,
            "A Local shortlist unexpectedly invoked greedy BVH seeding");
    }
    {
        // Local deliberately omits the true nearest pair. The complement audit
        // must recover it; a Local rejection is never accepted as a proof.
        auto coveredOptions = options;
        coveredOptions.initialGuess = {0, 0, 0, {0, 0}, {0, 0}}; // U=10
        coveredOptions.useLocalCandidates = true;
        coveredOptions.queueCapacity = 1;
        gpu::Buffer<uint64_t> keys(4);
        uint64_t key = (uint64_t(1) << 32) | 5; // B leaf 5 contains only triangle 2, at distance 4.
        CHECK_CUDA(cudaMemcpy(keys.data(), &key, sizeof(key), cudaMemcpyHostToDevice));
        coveredOptions.localCandidateKeys = keys.data();
        coveredOptions.localCandidateCount = 1;
        gpu::Stream stream(gpu::Stream::Flags::NonBlocking);
        auto recovered = reuseQuery(source.data(), target.data(), coveredOptions, stream.get());
        requireConverged(recovered, 1);
        require(
            recovered.localInputPairCount == 1 && recovered.reusedLocalPairCount == 1 &&
                recovered.recoveredPairCount == 3 && recovered.initialPairCount == 4 &&
                recovered.certifiedExcludedPairCount == 1 && recovered.closest.triangleB == 1 &&
                recovered.peakResidentPairCount <= 1,
            "Global trusted an unsafe Local exclusion or lost direct Local input");
        checkGlobalWitness(recovered, source.data(), target.data());

        // Unsorted, repeated and invalid keys must still define disjoint,
        // complete coverage. Capacity 2 makes a page cross the Local/audit join.
        std::array<uint64_t, 4> repeated{
            {key, (uint64_t(1) << 32) | 4, (uint64_t(1) << 32) | 4, (uint64_t(99) << 32) | 99}
        };
        CHECK_CUDA(cudaMemcpy(keys.data(), repeated.data(), sizeof(repeated), cudaMemcpyHostToDevice));
        coveredOptions.localCandidateCount = 4;
        coveredOptions.queueCapacity = 2;
        auto joined = reuseQuery(source.data(), target.data(), coveredOptions);
        requireConverged(joined, 1);
        require(
            joined.localInputPairCount == 3 && joined.reusedLocalPairCount == 3 && joined.recoveredPairCount == 1 &&
                joined.initialPairCount == 4 && joined.certifiedExcludedPairCount + joined.initialPairCount == 5,
            "Local/audit page join duplicated, dropped or misclassified regions");

        coveredOptions.localCandidateCount = 0;
        auto empty = reuseQuery(source.data(), target.data(), coveredOptions);
        requireConverged(empty, 1);
        require(
            empty.localInputPairCount == 0 && empty.reusedLocalPairCount == 0 && empty.recoveredPairCount == 4,
            "Empty Local candidates were incorrectly treated as complete exclusion");

        // The alternate gathered representation carries individual triangles.
        key = 2;
        CHECK_CUDA(cudaMemcpy(keys.data(), &key, sizeof(key), cudaMemcpyHostToDevice));
        coveredOptions.localCandidateCount = 1;
        coveredOptions.localCandidatesAreTriangles = true;
        auto gathered = reuseQuery(source.data(), target.data(), coveredOptions);
        requireConverged(gathered, 1);
        require(
            gathered.localInputPairCount == 1 && gathered.reusedLocalPairCount == 1 && gathered.recoveredPairCount == 3,
            "Gathered Local triangle pairs did not retain complete Global coverage");
    }
    {
        // OBB lower bounds stay aligned with unsorted Local triangle keys.
        // The decoy's loose curvature box cannot prune it, but cached OBB
        // distance 10 certifies exclusion at the final feasible upper U=10.
        std::array<uint64_t, 5> keys{{4, 0, 1, 3, 2}};
        std::array<float, 5> lower2{{144, 100, 1, 64, 16}};
        gpu::Buffer<uint64_t> deviceKeys(keys.size());
        gpu::Buffer<float> deviceLower(lower2.size());
        CHECK_CUDA(cudaMemcpy(deviceKeys.data(), keys.data(), sizeof(keys), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(deviceLower.data(), lower2.data(), sizeof(lower2), cudaMemcpyHostToDevice));
        auto inherited = options;
        inherited.initialGuess = {0, 0, 0, {0, 0}, {0, 0}};
        inherited.useLocalCandidates = true;
        inherited.inheritLocalPruning = true;
        inherited.localCandidateKeys = deviceKeys.data();
        inherited.localCandidateLower2 = deviceLower.data();
        inherited.localCandidateCount = 5;
        inherited.localCandidatesAreTriangles = true;
        inherited.queueCapacity = 1;
        gpu::Stream stream(gpu::Stream::Flags::NonBlocking);
        auto filtered = reuseQuery(source.data(), target.data(), inherited, stream.get());
        requireConverged(filtered, 1);
        require(
            filtered.localInputPairCount == 5 && filtered.initialPairCount == 3 && filtered.reusedLocalPairCount == 3 &&
                filtered.recoveredPairCount == 0 && filtered.localPruningInherited && !filtered.localCoverageVerified &&
                filtered.inheritedExcludedPairCount == 2,
            "Final Local upper did not filter cached OBB bounds or triggered complement recovery");
        checkGlobalWitness(filtered, source.data(), target.data());
    }
    {
        // Exercise both sides of the real capacity threshold with one surface
        // repeated as base triangles. Loose valid bounds retain every region;
        // zero expansion budget must return a covering unresolved interval.
        constexpr int threshold = 262144;
        constexpr int count = threshold + 1;
        Model decoyModel({decoy});
        gpu::Buffer<Scalar2> uvs(size_t(3) * count);
        gpu::Buffer<int> indices(count);
        gpu::Buffer<Scalar3> bounds(count);
        std::vector<Scalar2> hostUvs(size_t(3) * count);
        std::vector<int> hostIndices(count, 0);
        std::vector<Scalar3> hostBounds(count, decoy.bounds);
        for (int i = 0; i < count; ++i) {
            for (int v = 0; v < 3; ++v) {
                hostUvs[3 * size_t(i) + v] = decoy.uvs[v];
            }
        }
        CHECK_CUDA(cudaMemcpy(uvs.data(), hostUvs.data(), hostUvs.size() * sizeof(Scalar2), cudaMemcpyHostToDevice));
        CHECK_CUDA(
            cudaMemcpy(indices.data(), hostIndices.data(), hostIndices.size() * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(
            cudaMemcpy(bounds.data(), hostBounds.data(), hostBounds.size() * sizeof(Scalar3), cudaMemcpyHostToDevice));
        auto adaptive = options;
        adaptive.queueCapacity = 300000;
        adaptive.adaptiveQueueCapacity = true;
        adaptive.maxIterations = 0;
        for (int triangles : {threshold, count}) {
            ModelData repeated{
                .surfaces = decoyModel.data().surfaces,
                .surfaceCount = 1,
                .uvs = uvs.data(),
                .secondDerivativeBounds = bounds.data(),
                .triangleToSurface = indices.data(),
                .triangleCount = triangles
            };
            auto result = reuseQuery(source.data(), repeated, adaptive);
            int expectedCapacity = triangles == threshold ? threshold : adaptive.queueCapacity;
            require(
                result.status == DistanceStatus::IterationLimit && result.initialPairCount == uint64_t(triangles) &&
                    result.queueCapacity == expectedCapacity && result.peakResidentPairCount <= expectedCapacity &&
                    result.lowerBound == 0 && result.closest.distance == 10,
                "Adaptive capacity lost coverage, exceeded its budget or failed to resize scratch");
            checkGlobalWitness(result, source.data(), repeated);
        }
        adaptive.maxIterations = options.maxIterations;
        adaptive.adaptiveQueueCapacity = false;
        auto fixed = reuseQuery(source.data(), target.data(), adaptive);
        requireConverged(fixed, 1);
        require(fixed.queueCapacity == adaptive.queueCapacity, "Fixed queue capacity was adapted unexpectedly");
    }
    auto reverse = reuseQuery(target.data(), source.data(), options);
    requireConverged(reverse, 1);
    checkGlobalWitness(reverse, target.data(), source.data());
    auto limited = options;
    for (int capacity : {1, 2, 3, 4}) {
        limited.queueCapacity = capacity;
        auto streamed = reuseQuery(source.data(), target.data(), limited);
        requireConverged(streamed, 1);
        require(
            streamed.initialPairCount == 4 && streamed.closest.triangleB == 1 &&
                streamed.peakResidentPairCount <= capacity && streamed.cachedInitialPairCount <= uint64_t(capacity),
            "Streaming lost an initial candidate or exceeded resident capacity");
        if (capacity < 4) {
            require(streamed.initialBatchCount > 1, "Oversized input was not paged");
        }
        checkGlobalWitness(streamed, source.data(), target.data());
        auto reversed = reuseQuery(target.data(), source.data(), limited);
        requireConverged(reversed, 1);
        // More source-side seeds may tighten U and remove farther candidates.
        require(
            reversed.initialPairCount > 0 && reversed.initialPairCount <= 4 && reversed.closest.triangleA == 1 &&
                reversed.peakResidentPairCount <= capacity,
            "Initial paging lost a source triangle or an empty prefix range");
        checkGlobalWitness(reversed, target.data(), source.data());
    }
    {
        // More unresolved initial records than the bounded host cache can
        // hold force range replay. The closer target is in the final page.
        std::vector<TestPatch> pageTargets(7, decoy);
        pageTargets.push_back(affine({1, 0, 0}, {0, 0, 0}, {0, 0, 0}));
        Model pagedTarget(pageTargets);
        gpu::Stream stream(gpu::Stream::Flags::NonBlocking);
        auto paged = options;
        paged.queueCapacity = 2;
        auto replayed = reuseQuery(source.data(), pagedTarget.data(), paged, stream.get());
        requireConverged(replayed, 1);
        require(
            replayed.initialPairCount == 8 && replayed.initialBatchCount == 4 && replayed.replayedBatchCount > 0 &&
                replayed.cachedInitialPairCount == 2 && replayed.closest.triangleB == 7 &&
                replayed.peakResidentPairCount <= 2,
            "Initial range replay lost a later target or escaped the cache budget");
        checkGlobalWitness(replayed, source.data(), pagedTarget.data());
    }
    limited.queueCapacity = 1;
    limited.maxIterations = 0;
    auto pagedLimit = reuseQuery(source.data(), target.data(), limited);
    require(
        pagedLimit.status == DistanceStatus::IterationLimit && pagedLimit.iterations == 0 &&
            pagedLimit.initialBatchCount == 4 && pagedLimit.lowerBound <= 1 && pagedLimit.closest.distance == 1 &&
            pagedLimit.activePairCount > 0,
        "Limited paging lost a later feasible witness or an unresolved region");
    checkGlobalWitness(pagedLimit, source.data(), target.data());
    limited = options;
    limited.maxIterations = 0;
    auto iterations = reuseQuery(source.data(), target.data(), limited);
    require(
        iterations.status == DistanceStatus::IterationLimit && iterations.iterations == 0 &&
            iterations.lowerBound <= 1 && iterations.closest.distance == 1,
        "Iteration budget established false convergence");
    checkGlobalWitness(iterations, source.data(), target.data());
    limited = options;
    limited.maxSplitsPerIteration = 0;
    auto splitLimit = reuseQuery(source.data(), target.data(), limited);
    require(splitLimit.status == DistanceStatus::SplitBudgetLimit, "Zero split budget was not reported");
    checkGlobalWitness(splitLimit, source.data(), target.data());
    limited = options;
    for (int capacity : {1, 2, 3, 4, 7}) {
        limited.queueCapacity = capacity;
        auto spilled = reuseQuery(bowlA.data(), bowlB.data(), limited);
        requireConverged(spilled, 1);
        require(
            spilled.spilledPairCount > 0 && spilled.peakResidentPairCount <= capacity,
            "Full subdivision queue did not preserve its overflow within the resident budget");
        checkGlobalWitness(spilled, bowlA.data(), bowlB.data());
    }
    {
        gpu::Stream stream(gpu::Stream::Flags::NonBlocking);
        limited.queueCapacity = 2;
        auto spilled = reuseQuery(bowlA.data(), bowlB.data(), limited, stream.get());
        requireConverged(spilled, 1);
        require(
            spilled.spilledPairCount > 0 && spilled.peakResidentPairCount <= 2,
            "Non-default stream lost host spill work");
        checkGlobalWitness(spilled, bowlA.data(), bowlB.data());
    }
    limited = options;
    limited.queueCapacity = 1;
    limited.maxIterations = 1;
    auto deferred = reuseQuery(bowlA.data(), bowlB.data(), limited);
    require(
        deferred.status == DistanceStatus::IterationLimit && deferred.iterations == 1 &&
            deferred.spilledPairCount > 0 && deferred.pendingPairCount > 0 && deferred.lowerBound <= 1 &&
            deferred.closest.distance >= 1 && deferred.activePairCount > deferred.pendingPairCount,
        "Iteration limit omitted spilled regions from the global interval");
    checkGlobalWitness(deferred, bowlA.data(), bowlB.data());
    {
        // Four initial regions force paging; capacity one also spills siblings.
        // Retiring valid records by tolerance must retain their true lower
        // envelope across every restored batch rather than replace it by U.
        // The exact quadratic bounds can meet equality at the dyadic
        // minimum, legitimately returning [1,1] in double. A small, valid
        // slack on the identically-zero mixed derivative makes this case
        // exercise a nonzero tolerance envelope in both precisions.
        auto retiredPatch = patches[8];
        auto retiredOpposite = opposite;
        retiredPatch.bounds.y = retiredOpposite.bounds.y = Scalar(1) / 1024;
        Model repeatedA({retiredPatch, retiredPatch});
        Model repeatedB({retiredOpposite, retiredOpposite});
        auto retiredOptions = options;
        retiredOptions.queueCapacity = 1;
        retiredOptions.relativeTolerance = Scalar(1e-3);
        auto retired = reuseQuery(repeatedA.data(), repeatedB.data(), retiredOptions);
        requireConverged(retired, 1);
        require(
            retired.initialBatchCount == 4 && retired.spilledPairCount > 0 &&
                retired.lowerBound < retired.closest.distance,
            "Paged tolerance retirement lost its covering, nonzero-width interval");
        checkGlobalWitness(retired, repeatedA.data(), repeatedB.data());
    }
    // An invalid, unsampled target must be rejected even if a seed has distance 0.
    Model invalid({patches[4], patches[5]});
    Scalar3 bad{std::numeric_limits<Scalar>::quiet_NaN(), 0, 0};
    CHECK_CUDA(cudaMemcpy(invalid.bounds.data() + 1, &bad, sizeof(bad), cudaMemcpyHostToDevice));
    auto rejected = reuseQuery(source.data(), invalid.data(), options);
    require(
        rejected.status == DistanceStatus::InvalidInput && rejected.invalidCount == 1 &&
            std::isinf(rejected.closest.distance),
        "Unsampled invalid surface was hidden by a zero-distance seed");
    require(
        std::isinf(rejected.distanceSquared) && std::isinf(rejected.upperBound) && std::isnan(rejected.pointA.x) &&
            std::isnan(rejected.pointB.x),
        "Invalid input exposed a plausible Cartesian witness");
    auto zeroSeedOptions = options;
    zeroSeedOptions.initialGuess = {0, 0, 0, {0, 0}, {0, 0}};
    auto rejectedSeed = reuseQuery(source.data(), invalid.data(), zeroSeedOptions);
    require(
        rejectedSeed.status == DistanceStatus::InvalidInput && rejectedSeed.invalidCount == 1 &&
            !rejectedSeed.initialGuessAccepted,
        "External zero-distance seed bypassed validation of unsampled model geometry");
    requireConverged(reuseQuery(source.data(), target.data(), options), 1);
}

static void queuedRefinementTest(std::vector<TestPatch> const& patches, int capacity, int budget) {
    // Opposing quadratic bowls have minimum distance 1 at (t,s)=(1/4,1/4)
    // on both sides. Both surfaces need refinement; FW is disabled throughout.
    auto opposite = patches[8];
    for (auto& p : opposite.controls) {
        p.z = -1 - p.z;
    }
    Model model({patches[8], opposite});
    auto view = model.data();
    gpu::Stream stream(gpu::Stream::Flags::NonBlocking);
    gpu::Buffer<SurfacePatchPair> first(capacity);
    gpu::Buffer<SurfacePatchPair> second(capacity);
    gpu::Buffer<PatchPairDistanceBounds> firstBounds(capacity);
    gpu::Buffer<PatchPairDistanceBounds> secondBounds(capacity);
    gpu::Buffer<PatchPairQueueState> deviceState(1);
    size_t bytes = patchPairQueueStorageBytes(capacity);
    gpu::Buffer<std::byte> scratch(bytes);
    PatchPairQueueState state;
    SurfacePatchPair seed{root(0), root(1)};
    CHECK_CUDA(cudaMemcpyAsync(first.data(), &seed, sizeof(seed), cudaMemcpyHostToDevice, stream.get()));
    CHECK_CUDA(cudaMemcpyAsync(deviceState.data(), &state, sizeof(state), cudaMemcpyHostToDevice, stream.get()));
    evaluatePatchPairDistanceBounds(1, first.data(), view, view, firstBounds.data(), 0, stream.get());
    int count = 1;
    int depthA = 0;
    int depthB = 0;
    Scalar previousLower = 0;
    Scalar previousUpper = std::numeric_limits<Scalar>::infinity();
    Scalar initialWidth = 0;
    bool finished = false;
    for (int iteration = 0; iteration < 32; ++iteration) {
        preparePatchPairQueue(
            count,
            capacity,
            first.data(),
            firstBounds.data(),
            second.data(),
            secondBounds.data(),
            deviceState.data(),
            scratch.data(),
            bytes,
            budget,
            stream.get());
        CHECK_CUDA(cudaMemcpyAsync(&state, deviceState.data(), sizeof(state), cudaMemcpyDeviceToHost, stream.get()));
        CHECK_CUDA(cudaStreamSynchronize(stream.get()));
        require(
            state.status != PatchPairQueueStatus::InvalidBounds &&
                state.status != PatchPairQueueStatus::InvalidIncumbent,
            "Queued curved-patch bounds failed");
        require(
            state.lowerBound <= 1 + testTolerance(Scalar(1e-12)) &&
                state.best.distance >= 1 - testTolerance(Scalar(1e-12)) &&
                state.lowerBound + testTolerance(Scalar(1e-12)) >= previousLower &&
                state.best.distance <= previousUpper,
            "Queue lost the known minimum or moved its global interval outwards");
        auto a = state.best.baryA;
        auto b = state.best.baryB;
        Scalar dz = 1 + Scalar(0.5) *
                            ((a.x - Scalar(0.25)) * (a.x - Scalar(0.25)) + (a.y - Scalar(0.25)) * (a.y - Scalar(0.25)) +
                             (b.x - Scalar(0.25)) * (b.x - Scalar(0.25)) + (b.y - Scalar(0.25)) * (b.y - Scalar(0.25)));
        Scalar actual = std::sqrt((a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y) + dz * dz);
        require(
            state.best.triangleA == 0 && state.best.triangleB == 1 &&
                std::abs(state.best.distance - actual) < testTolerance(Scalar(1e-12)),
            "Queue incumbent does not identify its feasible surface points");
        require(
            state.nextCount == state.activeCount + 3 * state.splitCount && state.nextCount <= capacity,
            "Curved queue exceeded its memory budget");
        previousLower = state.lowerBound;
        previousUpper = state.best.distance;
        if (iteration == 0) {
            initialWidth = previousUpper - previousLower;
        }
        std::vector<SurfacePatchPair> active(state.activeCount);
        if (!active.empty()) {
            CHECK_CUDA(cudaMemcpy(
                active.data(), second.data(), active.size() * sizeof(SurfacePatchPair), cudaMemcpyDeviceToHost));
        }
        for (auto const& pair : active) {
            depthA = std::max(depthA, pair.a.depth);
            depthB = std::max(depthB, pair.b.depth);
        }
        bool withinRoundoff = state.best.distance - state.lowerBound <= testTolerance(Scalar(1e-10));
        if (state.status != PatchPairQueueStatus::Ready || (capacity >= 256 && budget > 0 && withinRoundoff)) {
            finished = true;
            break;
        }
        expandPatchPairQueue(
            count,
            second.data(),
            secondBounds.data(),
            first.data(),
            firstBounds.data(),
            deviceState.data(),
            stream.get());
        count = state.nextCount;
        std::vector<PatchPairDistanceBounds> before(count);
        std::vector<PatchPairDistanceBounds> after(count);
        CHECK_CUDA(cudaMemcpyAsync(
            before.data(),
            firstBounds.data(),
            before.size() * sizeof(PatchPairDistanceBounds),
            cudaMemcpyDeviceToHost,
            stream.get()));
        evaluatePatchPairDistanceBounds(count, first.data(), view, view, firstBounds.data(), 0, stream.get(), true);
        CHECK_CUDA(cudaMemcpyAsync(
            after.data(),
            firstBounds.data(),
            after.size() * sizeof(PatchPairDistanceBounds),
            cudaMemcpyDeviceToHost,
            stream.get()));
        CHECK_CUDA(cudaStreamSynchronize(stream.get()));
        for (int i = 0; i < count; ++i) {
            require(
                after[i].status == PatchPairBoundsStatus::Valid && after[i].lowerBound >= before[i].lowerBound,
                "Queue failed to evaluate a new child or discarded an inherited lower bound");
            if (before[i].status == PatchPairBoundsStatus::Valid) {
                require(
                    after[i].lowerBound == before[i].lowerBound && after[i].upperBound == before[i].upperBound &&
                        after[i].fwIterations == before[i].fwIterations,
                    "Deferred record changed during queued bound evaluation");
            }
        }
    }
    require(finished, "Queued refinement failed to reach convergence or a budget limit");
    if (capacity >= 256 && budget > 0) {
        require(
            (state.status == PatchPairQueueStatus::Empty ||
             state.best.distance - state.lowerBound <= testTolerance(Scalar(1e-10))) &&
                depthA > 0 && depthB > 0 && state.best.distance - state.lowerBound < initialWidth / 2,
            "Two-sided queued subdivision failed to close the distance interval without FW");
    }
    else {
        require(
            state.status ==
                    (budget == 0 ? PatchPairQueueStatus::SplitBudgetLimit : PatchPairQueueStatus::CapacityLimit) &&
                state.activeCount > 0 && state.best.distance > state.lowerBound,
            "Exhausted queue budget incorrectly established convergence");
    }
}

static void reuseBoundsTest(Model const& model) {
    auto view = model.data();
    gpu::Buffer<SurfacePatchPair> pairs(1);
    gpu::Buffer<PatchPairDistanceBounds> records(1);
    SurfacePatchPair pair{root(8), root(9)};
    CHECK_CUDA(cudaMemcpy(pairs.data(), &pair, sizeof(pair), cudaMemcpyHostToDevice));
    auto update = [&](PatchPairDistanceBounds record) {
        CHECK_CUDA(cudaMemcpy(records.data(), &record, sizeof(record), cudaMemcpyHostToDevice));
        evaluatePatchPairDistanceBounds(1, pairs.data(), view, view, records.data(), 0, nullptr, true);
        CHECK_CUDA(cudaMemcpy(&record, records.data(), sizeof(record), cudaMemcpyDeviceToHost));
        return record;
    };
    PatchPairDistanceBounds pending{};
    pending.status = PatchPairBoundsStatus::NeedsEvaluation;
    pending.lowerBound = 1; // Known true minimum, stronger than the initial chord bound.
    auto evaluated = update(pending);
    require(
        evaluated.status == PatchPairBoundsStatus::Valid && evaluated.lowerBound == 1,
        "Queued evaluation discarded an inherited lower-bound floor");
    evaluated.fwIterations = 37; // Distinguishes reuse from a fresh zero-budget evaluation.
    auto deferred = update(evaluated);
    require(
        deferred.fwIterations == 37 && deferred.lowerBound == evaluated.lowerBound &&
            deferred.upperBound == evaluated.upperBound,
        "Queued evaluation recomputed a deferred record");
    pending.lowerBound = 2;
    auto inconsistent = update(pending);
    require(
        inconsistent.status == PatchPairBoundsStatus::NumericalFailure && inconsistent.lowerBound == 0 &&
            std::isinf(inconsistent.upperBound),
        "Inconsistent inherited floor was treated as convergence");
    pending.lowerBound = -1;
    require(update(pending).status == PatchPairBoundsStatus::InvalidInput, "Negative inherited floor was accepted");
}

static void modelRelativeToleranceTest(std::vector<TestPatch> const& patches) {
    GlobalDistanceOptions options;
    options.queueCapacity = 64;
    options.fwIterations = 0;
    options.relativeTolerance = Scalar(1e-6);
    Scalar unitTolerance = 0;
    Scalar unitScale = 0;
    for (int exponent : {-10, 0, 10}) {
        Scalar scale = std::ldexp(Scalar(1), exponent);
        Model a({affine({0, 0, 0}, {scale, 0, 0}, {0, scale, 0})});
        Model b({affine({0, 0, 3 * scale}, {scale, 0, 0}, {0, scale, 0})});
        auto result = globalQuery(a.data(), b.data(), options);
        requireConverged(result, 3 * scale);
        double expectedScale = std::sqrt(2.0) * double(scale);
        double roundoff = 8 * std::numeric_limits<Scalar>::epsilon();
        require(
            double(result.modelScale) >= expectedScale * (1 - roundoff) &&
                double(result.modelScale) <= expectedScale * (1 + roundoff),
            "Model scale does not match the root diagonal");
        double expectedTolerance = double(options.relativeTolerance) * double(result.modelScale);
        require(
            double(result.distanceTolerance) <= expectedTolerance &&
                double(result.distanceTolerance) >= expectedTolerance * (1 - roundoff),
            "Distance tolerance is not the requested model-relative error");
        if (exponent == 0) {
            unitTolerance = result.distanceTolerance;
            unitScale = result.modelScale;
        }
    }
    // Increasing the separation must not relax an intrinsic model-size tolerance.
    Model a({patches[0]});
    Model far({affine({0, 0, 3000}, {1, 0, 0}, {0, 1, 0})});
    auto separated = globalQuery(a.data(), far.data(), options);
    requireConverged(separated, 3000);
    require(
        separated.modelScale == unitScale && separated.distanceTolerance == unitTolerance,
        "Tolerance changed with model separation instead of model size");
    Model pointA({patches[4]});
    Model pointB({patches[5]});
    auto points = globalQuery(pointA.data(), pointB.data(), options);
    requireConverged(points, 5);
    require(points.modelScale == 5, "Point-sized models did not use the joint-box fallback");
    auto coincident = globalQuery(pointA.data(), pointA.data(), options);
    requireConverged(coincident, 0);
    require(
        coincident.modelScale == 0 && coincident.distanceTolerance == 0,
        "Coincident points introduced an arbitrary absolute scale");

    // Loose but valid derivative bounds must not relax a supplied BVH-root
    // tolerance. Exercise pure Global, inherited Local, and greedy fallback.
    auto loosePatch = patches[0];
    loosePatch.bounds = {100000, 100000, 100000};
    Model loose({loosePatch});
    Model above({affine({0, 0, 3}, {1, 0, 0}, {0, 1, 0})});
    AlignedBox roots[]{{{0, 0, 0}, {3, 4, 0}}, {{0, 0, 3}, {1, 1, 3}}};
    gpu::Buffer<AlignedBox> deviceRoots(2);
    gpu::Buffer<uint64_t> key(1);
    gpu::Buffer<float> lower2(1);
    uint64_t pairKey = 0;
    float pairLower2 = 0;
    gpu::Stream stream(gpu::Stream::Flags::NonBlocking);
    CHECK_CUDA(cudaMemcpyAsync(deviceRoots.data(), roots, sizeof(roots), cudaMemcpyHostToDevice, stream.get()));
    CHECK_CUDA(cudaMemcpyAsync(key.data(), &pairKey, sizeof(pairKey), cudaMemcpyHostToDevice, stream.get()));
    CHECK_CUDA(cudaMemcpyAsync(lower2.data(), &pairLower2, sizeof(pairLower2), cudaMemcpyHostToDevice, stream.get()));
    auto rooted = options;
    rooted.modelRootA = deviceRoots.data();
    rooted.modelRootB = deviceRoots.data() + 1;
    rooted.maxIterations = 0;
    for (int mode = 0; mode < 3; ++mode) {
        rooted.initialGuess = mode == 2 ? SurfaceDistanceWitness{} : SurfaceDistanceWitness{0, 0, 0, {0, 0}, {0, 0}};
        rooted.useLocalCandidates = rooted.inheritLocalPruning = mode != 0;
        rooted.localCandidatesAreTriangles = true;
        rooted.localCandidateKeys = key.data();
        rooted.localCandidateLower2 = lower2.data();
        rooted.localCandidateCount = 1;
        auto result = globalQuery(loose.data(), above.data(), rooted, stream.get());
        double expectedTolerance = 5 * double(rooted.relativeTolerance);
        require(
            result.status == DistanceStatus::IterationLimit && result.lowerBound == 0 && result.closest.distance == 3 &&
                result.modelScale == 5 && double(result.distanceTolerance) <= expectedTolerance &&
                double(result.distanceTolerance) >=
                    expectedTolerance * (1 - 4 * std::numeric_limits<Scalar>::epsilon()),
            "Curvature padding changed the original-root tolerance or falsely established convergence");
        checkGlobalWitness(result, loose.data(), above.data());
    }
    // Invalid reference roots must not be hidden by an otherwise valid witness.
    roots[0].min.x = std::numeric_limits<float>::quiet_NaN();
    CHECK_CUDA(cudaMemcpyAsync(deviceRoots.data(), roots, sizeof(roots), cudaMemcpyHostToDevice, stream.get()));
    rooted.initialGuess = {0, 0, 0, {0, 0}, {0, 0}};
    auto invalidRoot = globalQuery(loose.data(), above.data(), rooted, stream.get());
    require(
        invalidRoot.status == DistanceStatus::NumericalFailure && !invalidRoot.initialGuessAccepted,
        "Invalid reference root was accepted");
    rooted.modelRootB = nullptr;
    bool rejected = false;
    try {
        (void)globalQuery(loose.data(), above.data(), rooted, stream.get());
    }
    catch (std::invalid_argument const&) {
        rejected = true;
    }
    require(rejected, "Only one reference root was accepted");
}

int main(int argc, char** argv) {
    try {
        require(argc == 2, "Pass the repository data directory");
        int devices = 0;
        auto status = cudaGetDeviceCount(&devices);
        if (status != cudaSuccess || devices == 0) {
            return 77;
        }
        evaluatePatchPairDistanceBounds(0, nullptr, ModelData{}, ModelData{}, nullptr);
        for (auto arguments : {std::array{-1, 0}, std::array{0, -1}, std::array{1, 0}}) {
            bool caught = false;
            try {
                evaluatePatchPairDistanceBounds(arguments[0], nullptr, ModelData{}, ModelData{}, nullptr, arguments[1]);
            }
            catch (std::invalid_argument const&) {
                caught = true;
            }
            require(caught, "Invalid host-side evaluation arguments were accepted");
        }
        auto patches = fixtures();
        Model model(patches);
        analyticTest(model, patches);
        curvedTest(model);
        nonconvexTest(model);
        powerCacheIsolationTest();
        fwPruningTest(model);
        translatedPlaneEvaluationTest();
        nearContactPrecisionTest();
        queuedRefinementTest(patches, 512, 8);
        queuedRefinementTest(patches, 4, 8);
        queuedRefinementTest(patches, 512, 0);
        reuseBoundsTest(model);
        globalQueryTest(patches);
        modelRelativeToleranceTest(patches);
        invalidTest(model);
        spinTest(argv[1]);
        std::cout << "Surface pair bounds: analytic distances, witnesses, FW retention, subdivision and spin samples "
                     "passed\n";
        return 0;
    }
    catch (std::exception const& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
