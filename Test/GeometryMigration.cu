#include "App/BrepLoader.h"
#include "App/DistanceQuery.h"
#include "Distance/LocalDistanceQuery.cuh"
#include "Distance/GlobalDistanceQuery.cuh"
#include "Type.h"
#include "App/NurbsSurface.h"
#include "PrecisionSupport.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <type_traits>
#include <utility>

static_assert(std::is_same_v<NurbsSurface, ggm::TRationalBsplineSurface<Scalar4, Scalar3>>);
static_assert(std::is_same_v<AlignedBox, ggm::TAlignedBox<float3>>);
static_assert(std::is_same_v<OrientedBox, ggm::TOrientedBox<float3>>);
static_assert(!std::is_copy_constructible_v<DistanceQueryApp>);
static_assert(!std::is_copy_assignable_v<DistanceQueryApp>);
static_assert(std::is_nothrow_destructible_v<DistanceQueryApp>);

static void require(bool condition, char const* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

static void checkCuda(cudaError_t error) {
    if (error != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(error));
    }
}

static void near(double value, double expected) {
    require(std::isfinite(value) && std::abs(value - expected) < 1e-9, "Geometry value mismatch");
}

// UV triangles in a plane with non-unit knot intervals.
static void writePlane(
    char const* filename,
    double z,
    bool incomplete = false,
    double xOffset = 0,
    double boundScale = 0,
    int triangleCount = 4,
    double yOffset = 0) {
    std::ofstream out(filename);
    out << std::setprecision(17);
    out << "Face\n+ type: NURBS\n+ tag: 0\n+ uDegree: 1\n+ vDegree: 1\n"
           "+ ctrlpts: # Writing 4 points\n";
    for (double x : {0.0, 2.0}) {
        for (double y : {0.0, 2.0}) {
            out << "    + [" << x + xOffset << ", " << y + yOffset << ", " << z << "]\n";
        }
    }
    out << "+ weights: # Writing 4 weights\n    + 1\n    + 1\n    + 1\n    + 1\n"
           "+ uKnotCnt: 4\n+ uKnots:\n    + 2\n    + 2\n    + 4\n    + 4\n"
           "+ vKnotCnt: 4\n+ vKnots:\n    + -1\n    + -1\n    + 2\n    + 2\n";
    out << "+ uvCnt: " << 3 * triangleCount << "\n+ uvs:\n";
    constexpr double2 vertices[]{{0, 0}, {2, 0}, {2, 2}, {0, 2}};
    for (int i = 0; i < triangleCount; ++i) {
        for (auto p : {vertices[i % 4], vertices[(i + 1) % 4], double2{1, 1}}) {
            out << "    + [" << 2 + p.x << ", " << -1 + 1.5 * p.y << "]\n";
        }
    }
    out << "+ obbs: # Number of OBBs should match number of triangles (" << triangleCount << ")\n";
    for (int i = 0; i < triangleCount - (incomplete ? 1 : 0); ++i) {
        double2 centers[]{{1, 0.5}, {1.5, 1}, {1, 1.5}, {0.5, 1}};
        auto center = centers[i % 4];
        out << "    + obb\n        + origin: [" << center.x + xOffset << ", " << center.y + yOffset << ", " << z
            << "]\n"
               "        + xAxis: [1, 0, 0]\n        + yAxis: [0, 1, 0]\n"
               "        + zAxis: [0, 0, 1]\n        + halfExtent: [1, 1, 0]\n";
    }
    out << "+ Points: # " << 3 * triangleCount << " points\n";
    for (int i = 0; i < triangleCount; ++i) {
        for (auto p : {vertices[i % 4], vertices[(i + 1) % 4], double2{1, 1}}) {
            out << "    + [" << p.x + xOffset << ", " << p.y + yOffset << ", " << z << "]\n";
        }
    }
    out << "+ normals: # " << 3 * triangleCount << " normals\n";
    for (int i = 0; i < 3 * triangleCount; ++i) {
        out << "    + [0, 0, 1]\n";
    }
    out << "+ secondDerivativeBounds: " << triangleCount << '\n';
    for (int i = 0; i < triangleCount; ++i) {
        double value = boundScale * i;
        out << "    + [" << value << ", " << 10 * value << ", " << 100 * value << "]\n";
    }
    require(bool(out), "Cannot write fixture");
}

static void checkTrimChordError() {
    // On the first plane the stored domain has corners (0,0), (2,0), (1,1).
    // The second plane covers [0,2] x [3,5]. Both lie at z=0.
    writePlane("chord.ibrep2", 0, false, 0, 0, 1);
    writePlane("target.ibrep2", 0, false, 0, 0, 4, 3);
    DistanceQueryApp app("chord.ibrep2", "target.ibrep2");
    auto const result = app.runMix();
    require(
        result.status == DistanceStatus::Converged && result.lowerBound <= 2 && result.upperBound >= 2 &&
            result.upperBound - result.lowerBound <= result.distanceTolerance,
        "Mix did not enclose the distance to the stored triangle");

    // Suppose the (0,0) -> (1,1) edge was originally the quadratic
    // (t, 4t - 3t^2), 0 <= t <= 1. Its highest point occurs at t=2/3.
    // IBrep2 retains just the chord. Refining that chord cannot recover the arc.
    constexpr double t = 2.0 / 3.0;
    constexpr double trimmedDistance = 3 - (4 * t - 3 * t * t);
    require(
        result.lowerBound > trimmedDistance + result.distanceTolerance,
        "The fixture must distinguish trim discretization from solver tolerance");
}

using TriangleRecord = std::array<double, 34>;

template <typename UV, typename Bounds>
static TriangleRecord
triangleRecord(float3 const* vertices, UV const* uvs, int surface, Bounds bounds, OrientedBox const* box) {
    TriangleRecord record{};
    size_t index = 0;
    auto append3 = [&](auto v) {
        record[index++] = v.x;
        record[index++] = v.y;
        record[index++] = v.z;
    };
    for (int i = 0; i < 3; ++i) {
        append3(vertices[i]);
    }
    for (int i = 0; i < 3; ++i) {
        record[index++] = Scalar(uvs[i].x);
        record[index++] = Scalar(uvs[i].y);
    }
    record[index++] = surface;
    append3(bounds);
    if (box) {
        append3(box->center);
        for (auto axis : box->axes) {
            append3(axis);
        }
        append3(box->halfExtents);
    }
    return record;
}

static void checkTriangleUpload(DistanceQueryApp const& app, bool isA, std::vector<BRepFace> const& faces) {
    auto const model = isA ? app.gpuModelA() : app.gpuModelB();
    size_t count = model.triangleCount;
    std::vector<float3> vertices(3 * count);
    std::vector<Scalar2> uvs(3 * count);
    std::vector<int> surfaceIndices(count);
    std::vector<Scalar3> bounds(count);
    std::vector<OrientedBox> boxes(count);
    checkCuda(cudaMemcpy(vertices.data(), model.vertices, vertices.size() * sizeof(float3), cudaMemcpyDeviceToHost));
    checkCuda(cudaMemcpy(uvs.data(), model.uvs, uvs.size() * sizeof(Scalar2), cudaMemcpyDeviceToHost));
    checkCuda(cudaMemcpy(surfaceIndices.data(), model.triangleToSurface, count * sizeof(int), cudaMemcpyDeviceToHost));
    checkCuda(cudaMemcpy(bounds.data(), model.secondDerivativeBounds, count * sizeof(Scalar3), cudaMemcpyDeviceToHost));
    checkCuda(cudaMemcpy(boxes.data(), model.bvs, count * sizeof(OrientedBox), cudaMemcpyDeviceToHost));
    std::vector<TriangleRecord> actual, expected;
    for (size_t t = 0; t < count; ++t) {
        actual.push_back(
            triangleRecord(vertices.data() + 3 * t, uvs.data() + 3 * t, surfaceIndices[t], bounds[t], &boxes[t]));
    }
    for (auto const& face : faces) {
        for (size_t t = 0; t < face.positions.size() / 3; ++t) {
            expected.push_back(triangleRecord(
                face.positions.data() + 3 * t,
                face.uvs.data() + 3 * t,
                face.tag,
                face.secondDerivativeBounds[t],
                &face.bvs[t]));
        }
    }
    // Compare complete records, allowing any BVH order and duplicate geometry.
    // This checks that every attribute stays attached to its original triangle.
    std::sort(actual.begin(), actual.end());
    std::sort(expected.begin(), expected.end());
    require(actual.size() == expected.size(), "GPU triangle count differs from the input model");
    for (size_t i = 0; i < actual.size(); ++i) {
        for (size_t field = 0; field < actual[i].size(); ++field) {
            if (field >= 16 && field < 19) {
                double value = expected[i][field];
                require(
                    actual[i][field] >= value &&
                        actual[i][field] - value <= 2 * std::numeric_limits<Scalar>::epsilon() * std::abs(value),
                    "GPU derivative bound was rounded down or changed excessively");
            }
            else {
                require(actual[i][field] == expected[i][field], "GPU triangle attributes do not match the input model");
            }
        }
    }
}

static void
query(DistanceQueryApp const& app, LocalDistanceResult& result, LocalCandidateCache* candidateCache = nullptr) {
    LocalDistanceOptions options;
    findLocalCandidates(app.gpuModelA(), app.gpuModelB(), result, options, candidateCache);
}

static void checkPointPair(Scalar distanceSquared, Scalar3 pointA, Scalar3 pointB) {
    require(
        std::isfinite(pointA.x) && std::isfinite(pointA.y) && std::isfinite(pointA.z) && std::isfinite(pointB.x) &&
            std::isfinite(pointB.y) && std::isfinite(pointB.z),
        "Query did not return two finite Cartesian points");
    double dx = double(pointA.x) - pointB.x;
    double dy = double(pointA.y) - pointB.y;
    double dz = double(pointA.z) - pointB.z;
    double expected = dx * dx + dy * dy + dz * dz;
    require(
        std::abs(double(distanceSquared) - expected) <=
            16 * std::numeric_limits<Scalar>::epsilon() * std::max(1.0, expected),
        "Returned distance squared does not match the point pair");
}

static void checkWorkspaceReuse() {
    writePlane("workspace-a.ibrep2", 0, false, 0, 0, 17);
    writePlane("workspace-b.ibrep2", 3, false, 0.3, 0, 19);
    DistanceQueryApp app("workspace-a.ibrep2", "workspace-b.ibrep2");
    LocalDistanceResult seedOnly{};
    query(app, seedOnly);
    findLocalCandidates(app.gpuModelA(), app.gpuModelB(), seedOnly, {}, nullptr, nullptr, false);
    require(
        seedOnly.witness.triangleA >= 0 && seedOnly.witness.triangleB >= 0 &&
            std::isfinite(seedOnly.witness.distance2) && std::isfinite(seedOnly.gpuTimeMs) &&
            std::isinf(seedOnly.distanceSquared) && std::isnan(seedOnly.pointA.x) && std::isnan(seedOnly.pointB.x),
        "Parameter-only Local handoff lost its seed or retained stale Cartesian output");
    for (int repeat = 0; repeat < 3; ++repeat) {
        for (int capacity : {1, 4, 4096}) {
            MixOptions options;
            options.queueCapacity = capacity;
            options.adaptiveQueueCapacity = false;
            auto started = std::chrono::steady_clock::now();
            auto result = app.runMix(options);
            checkPointPair(result.distanceSquared, result.pointA, result.pointB);
            require(result.upperBound == result.closest.distance, "Published upper bound is stale");
            double wall = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
            double stages = double(result.localTimeMs) + result.globalTimeMs;
            double allowance = 8 * std::numeric_limits<float>::epsilon() * std::max(1.0, wall);
            require(
                result.localTimeMs >= 0 && result.globalTimeMs >= 0 && std::isfinite(result.localGpuTimeMs) &&
                    result.localGpuTimeMs >= 0 && std::isfinite(result.globalGpuTimeMs) &&
                    result.globalGpuTimeMs >= 0 && stages <= wall + allowance &&
                    std::abs(stages - result.totalTimeMs) <= allowance,
                "Stage wall times do not form disjoint intervals inside the complete query");
            require(
                !result.localInitializationFailed && result.initialGuessAccepted && result.localPruningInherited,
                "Mix lost the local witness or candidate cover");
            require(
                result.status == DistanceStatus::Converged && std::abs(result.closest.distance - 3) < 1e-4 &&
                    result.lowerBound <= result.closest.distance &&
                    result.closest.distance - result.lowerBound <= result.distanceTolerance &&
                    result.closest.triangleA >= 0 && result.closest.triangleB >= 0,
                "Queue-capacity change reused stale search state");
        }
    }
    MixOptions larger;
    larger.queueCapacity = 262145;
    larger.adaptiveQueueCapacity = false;
    app.reserveQueryMemory(larger, (1u << 20) + 1);
    for (auto const& result : {app.runMix(larger), app.runMix()}) {
        require(
            result.status == DistanceStatus::Converged && std::abs(result.closest.distance - 3) < 1e-4 &&
                result.lowerBound <= result.closest.distance &&
                result.closest.distance - result.lowerBound <= result.distanceTolerance &&
                result.closest.triangleA >= 0 && result.closest.triangleB >= 0,
            "Workspace growth or a smaller subsequent query changed the result");
    }
    require(std::abs(app.runMix().distanceSquared - 9) < 1e-4, "Workspace growth changed the Mix distance");
    larger.queueCapacity = 0;
    bool rejected = false;
    try {
        app.reserveQueryMemory(larger);
    }
    catch (std::invalid_argument const&) {
        rejected = true;
    }
    require(rejected, "Invalid workspace reservation was accepted");
    require(std::abs(app.runMix().distanceSquared - 9) < 1e-4, "Invalid reservation invalidated the application");
}

static void checkLocalBlockReduction() {
    // Odd leaf ranges and more than 128 work slots exercise both block-wide
    // reductions and inactive slots in partially filled leaf pairs. Every real pair has
    // the same exact squared distance, so scheduling cannot affect the counts.
    writePlane("local-block-a.ibrep2", 0, false, 0, 0, 17);
    writePlane("local-block-b.ibrep2", 3, false, 0, 0, 19);
    DistanceQueryApp app("local-block-a.ibrep2", "local-block-b.ibrep2");
    LocalDistanceOptions seedOptions;
    seedOptions.seedTriangleA = 3;
    seedOptions.seedTriangleB = 5;
    LocalDistanceResult seedResult{};
    findLocalCandidates(app.gpuModelA(), app.gpuModelB(), seedResult, seedOptions);
    near(seedResult.distanceSquared, 9);
    require(
        seedResult.witness.triangleA >= 0 && seedResult.witness.triangleB >= 0,
        "Configured Local seed lost its witness");
    seedOptions.seedTriangleA = app.gpuModelA().triangleCount;
    bool invalidSeed = false;
    try {
        findLocalCandidates(app.gpuModelA(), app.gpuModelB(), seedResult, seedOptions);
    }
    catch (std::invalid_argument const&) {
        invalidSeed = true;
    }
    require(invalidSeed, "Out-of-range Local seed was not rejected");
    LocalDistanceResult result{};
    LocalCandidateCache candidateCache;
    query(app, result, &candidateCache);
    near(result.distanceSquared, 9);
    require(
        result.narrowPhaseSolvedCount == 17 * 19 && result.narrowPhasePrunedCount == 0,
        "Narrow-phase block reduction lost real pairs or counted padding lanes");
    auto const beforeMove = candidateCache.view();
    LocalCandidateCache movedCache(std::move(candidateCache));
    require(
        !candidateCache.view().leafPairKeys && candidateCache.view().leafPairCount == 0 &&
            candidateCache.view().shortlistCount == 0,
        "Moved-from Local cache exposed stale candidate counts");
    candidateCache.reserve(1, 4);
    require(
        candidateCache.view().leafPairCount == 0 && candidateCache.view().shortlistCount == 0,
        "Reserving a moved-from Local cache restored stale counts");
    candidateCache = std::move(movedCache);
    auto const candidates = candidateCache.view();
    require(
        candidates.leafPairKeys == beforeMove.leafPairKeys &&
            candidates.patchLowerBoundsSquared == beforeMove.patchLowerBoundsSquared &&
            candidates.shortlistPairs == beforeMove.shortlistPairs &&
            candidates.leafPairCount == beforeMove.leafPairCount &&
            candidates.shortlistCount == beforeMove.shortlistCount && !movedCache.view().leafPairKeys &&
            movedCache.view().leafPairCount == 0 && movedCache.view().shortlistCount == 0,
        "Moving Local cache ownership lost candidate data or exposed a stale source view");
    std::vector<float> cached(size_t(candidates.leafPairCount) * 4);
    checkCuda(cudaMemcpy(
        cached.data(), candidates.patchLowerBoundsSquared, cached.size() * sizeof(float), cudaMemcpyDeviceToHost));
    int realSlots = 0;
    for (float lower2 : cached) {
        if (lower2 < 0) {
            continue;
        }
        require(
            std::isfinite(lower2) && std::abs(lower2 - 9) < .01,
            "Cached Local OBB distance does not match the plane separation");
        ++realSlots;
    }
    require(realSlots == 17 * 19, "Cached OBB distances lost real pairs or included padding");

    // All candidates may be skipped. Deliberately change the UVs without
    // changing saved vertices: the returned distance must describe the actual
    // surface points, not the old vertex threshold. Counters must reset too.
    auto degenerateModel = app.gpuModelA();
    std::vector<Scalar2> degenerate(3 * degenerateModel.triangleCount, Scalar2{2, -1});
    gpu::Buffer<Scalar2> degenerateUvs(degenerate.size());
    degenerateUvs.copyFromHost(degenerate.data());
    // Override only the copied descriptor; the application retains its original UVs.
    degenerateModel.uvs = degenerateUvs.data();
    findLocalCandidates(degenerateModel, app.gpuModelB(), result, {}, &candidateCache);
    checkPointPair(result.distanceSquared, result.pointA, result.pointB);
    require(
        result.pointA.x == 0 && result.pointA.y == 0 && result.pointA.z == 0 && result.pointB.z == 3 &&
            result.distanceSquared >= 9 && result.distanceSquared <= 17,
        "Skipped candidates lost the evaluated seed/vertex proposal");
    require(
        result.narrowPhaseSolvedCount == 0 && result.narrowPhasePrunedCount == 0,
        "Rejected UV triangles changed the incumbent or retained stale counters");
    auto const degenerateCandidates = candidateCache.view();
    std::vector<int2> unsolved(degenerateCandidates.shortlistCount);
    checkCuda(cudaMemcpy(
        unsolved.data(), degenerateCandidates.shortlistPairs, unsolved.size() * sizeof(int2), cudaMemcpyDeviceToHost));
    require(
        !unsolved.empty() &&
            std::any_of(unsolved.begin(), unsolved.end(), [](int2 pair) { return pair.x >= 0 && pair.y >= 0; }),
        "Local shortlist lost narrow-phase inputs that never reached FW");

    // Overlapping, laterally shifted planes have distance 3 in their interiors,
    // while every saved vertex pair has a larger distance. This requires an
    // actual decrease of the shared incumbent, rather than just retaining it.
    writePlane("local-block-interior.ibrep2", 3, false, 0.3, 0, 19);
    DistanceQueryApp interior("local-block-a.ibrep2", "local-block-interior.ibrep2");
    auto const interiorA = interior.gpuModelA();
    auto const interiorB = interior.gpuModelB();
    query(interior, result, &candidateCache);
    require(
        std::abs(result.distanceSquared - 9) < 1e-4 && result.distanceSquared < 9.08,
        "Narrow-phase blocks failed to improve the vertex incumbent");
    require(
        result.witness.triangleA >= 0 && result.witness.triangleB >= 0 && result.witness.distance2 < 9.08,
        "Local did not retain the improving point pair for Global initialization");
    auto const interiorCandidates = candidateCache.view();
    require(
        interiorCandidates.shortlistCount > 1 && interiorCandidates.shortlistPairs,
        "Local did not retain per-block narrow-phase seed pairs");
    std::vector<int2> shortlist(interiorCandidates.shortlistCount);
    checkCuda(cudaMemcpy(
        shortlist.data(), interiorCandidates.shortlistPairs, shortlist.size() * sizeof(int2), cudaMemcpyDeviceToHost));
    for (auto pair : shortlist) {
        require(
            (pair.x == -1 && pair.y == -1) ||
                (pair.x >= 0 && pair.x < interiorA.triangleCount && pair.y >= 0 && pair.y < interiorB.triangleCount),
            "Local shortlist retained padding slots or invalid triangle indices");
    }
    GlobalDistanceOptions mixedOptions;
    // A deliberately false scalar must be ignored; only the coordinates seed Global.
    mixedOptions.initialGuess = {
        0, result.witness.triangleA, result.witness.triangleB, result.witness.baryA, result.witness.baryB
    };
    mixedOptions.localSeedPairs = interiorCandidates.shortlistPairs;
    mixedOptions.localSeedPairCount = interiorCandidates.shortlistCount;
    auto seeded = refineDistanceBounds(interiorA, interiorB, mixedOptions);
    require(
        seeded.initialGuessAccepted && seeded.initialGuessDistance >= 3 && seeded.initialGuessDistance < 3.001 &&
            seeded.localSeedPairCount > 0 && seeded.initialUpperBound <= seeded.initialGuessDistance &&
            seeded.localSeedPrunedCount + seeded.localSeedEvaluatedCount == seeded.localSeedPairCount,
        "Global did not verify Local's interior witness with surface evaluation");

#if CADDIST_USE_DOUBLE
    // A sub-float-ULP improvement must remain double throughout the atomic
    // updates and final result, instead of being rounded back to the float seed.
    double z = 3 - 1e-8;
    writePlane("local-block-double.ibrep2", z, false, 0, 0, 19);
    DistanceQueryApp precise("local-block-a.ibrep2", "local-block-double.ibrep2");
    query(precise, result);
    require(
        std::abs(result.distanceSquared - z * z) < 1e-12 && result.distanceSquared < 9,
        "Narrow-phase incumbent lost double precision");
#endif
}

static void checkLocalObbPruning() {
    // Three separated patches produce a two-triangle leaf spanning the gap.
    // The first leaves overlap in XY, although all four individual pairs are far
    // apart. Rotate the conservative OBBs to exercise their world-space extents.
    auto writeModel = [](char const* path, double z, std::array<double, 3> offsets) {
        std::ofstream combined(path);
        for (int i = 0; i < 3; ++i) {
            writePlane("local-obb-part.ibrep2", z, false, offsets[i], 0, 1);
            std::ifstream input("local-obb-part.ibrep2");
            std::string text{std::istreambuf_iterator<char>{input}, std::istreambuf_iterator<char>{}};
            auto replace = [&](std::string const& from, std::string const& to) {
                auto pos = text.find(from);
                require(pos != std::string::npos, "Missing field in local OBB fixture");
                text.replace(pos, from.size(), to);
            };
            replace("+ tag: 0", "+ tag: " + std::to_string(i));
            replace("+ xAxis: [1, 0, 0]", "+ xAxis: [0.6, 0.8, 0]");
            replace("+ yAxis: [0, 1, 0]", "+ yAxis: [-0.8, 0.6, 0]");
            replace("+ halfExtent: [1, 1, 0]", "+ halfExtent: [2, 2, 0]");
            combined << text;
        }
        require(bool(combined), "Cannot write local OBB model");
    };
    writeModel("local-obb-a.ibrep2", 0, {0, 100, 200});
    writeModel("local-obb-b.ibrep2", 3, {50, 150, 200});
    DistanceQueryApp app("local-obb-a.ibrep2", "local-obb-b.ibrep2");
    auto const modelA = app.gpuModelA();
    auto const modelB = app.gpuModelB();
    LocalDistanceResult coarse{}, fine{};
    // Use the same BVH with OBB pointers omitted to exercise the leaf fallback.
    auto coarseModelA = modelA;
    auto coarseModelB = modelB;
    coarseModelA.bvs = nullptr;
    coarseModelB.bvs = nullptr;
    findLocalCandidates(coarseModelA, coarseModelB, coarse);
    query(app, fine);
    near(coarse.distanceSquared, 9);
    near(fine.distanceSquared, 9);
    require(
        coarse.narrowPhaseSolvedCount >= 5 && fine.narrowPhaseSolvedCount == 1 && fine.narrowPhasePrunedCount >= 4,
        "Per-triangle OBB distances did not prune pairs hidden by merged leaf boxes");
    require(
        fine.witness.triangleA == 2 && fine.witness.triangleB == 2 && fine.witness.distance2 == 9,
        "Local lost the best broad-phase vertex witness after BVH reordering");
    auto mixed = app.runMix();
    AlignedBox rootA, rootB;
    checkCuda(cudaMemcpy(&rootA, modelA.bvh + 1, sizeof(rootA), cudaMemcpyDeviceToHost));
    checkCuda(cudaMemcpy(&rootB, modelB.bvh + 1, sizeof(rootB), cudaMemcpyDeviceToHost));
    auto diagonal = [](AlignedBox const& box) {
        double x = double(box.max.x) - box.min.x;
        double y = double(box.max.y) - box.min.y;
        double z = double(box.max.z) - box.min.z;
        return std::sqrt(x * x + y * y + z * z);
    };
    double expectedScale = std::max(diagonal(rootA), diagonal(rootB));
    require(
        mixed.distanceTolerance > 0 && std::abs(double(mixed.modelScale) - expectedScale) <=
                                           8 * std::numeric_limits<Scalar>::epsilon() * expectedScale,
        "Application tolerance did not use the original BVH roots in Mix");
    require(
        mixed.initialGuessAccepted && mixed.initialGuessDistance == 3 && mixed.closest.distance == 3 &&
            mixed.localTimeMs >= 0 && mixed.queueCapacity == 262144 && mixed.totalTimeMs >= mixed.globalTimeMs &&
            mixed.localInputPairCount > 0 &&
            mixed.reusedLocalPairCount + mixed.recoveredPairCount == mixed.initialPairCount &&
            mixed.localPruningInherited &&
            mixed.inheritedExcludedPairCount + mixed.initialPairCount ==
                uint64_t(modelA.triangleCount) * modelB.triangleCount,
        "Application did not run Local followed by a Global query with the verified witness");
    writePlane("local-invalid-uv.ibrep2", 3);
    {
        std::ifstream input("local-invalid-uv.ibrep2");
        std::string text{std::istreambuf_iterator<char>{input}, std::istreambuf_iterator<char>{}};
        auto position = text.find("    + [2, -1]", text.find("+ uvs:"));
        require(position != std::string::npos, "Missing UV in invalid-input fixture");
        text.replace(position, std::string("    + [2, -1]").size(), "    + [999, -1]");
        std::ofstream output("local-invalid-uv.ibrep2");
        output << text;
    }
    DistanceQueryApp invalid("local-obb-a.ibrep2", "local-invalid-uv.ibrep2");
    auto rejected = invalid.runMix();
    require(
        rejected.status == DistanceStatus::InvalidInput && !rejected.initialGuessAccepted,
        "Local warm start evaluated invalid UVs before Global could report invalid input");
}

static __global__ void evaluate(NurbsSurface* surface, Scalar3* results) {
    int i = threadIdx.x;
    Scalar u = 2 + Scalar(i); // lower endpoint, interior, upper endpoint
    surface->getDerivativesLessEqualTwo(u, 0.5, results + i * 6);
}

static void checkSurface() {
    Scalar3 const points[]{{0, 0, 0}, {0, 2, 0}, {2, 0, 0}, {2, 2, 0}};
    Scalar const weights[]{1, 1, 2, 2};
    Scalar const uKnots[]{2, 2, 4, 4};
    Scalar const vKnots[]{-1, -1, 2, 2};
    auto* surface = createNurbsSurface(points, 2, 2, weights, uKnots, 4, vKnots, 4);
    require(surface != nullptr, "GGM NURBS creation failed");
    Scalar3* deviceResults = nullptr;
    checkCuda(cudaMalloc(&deviceResults, 18 * sizeof(Scalar3)));
    evaluate<<<1, 3>>>(surface, deviceResults);
    Scalar3 results[18];
    checkCuda(cudaMemcpy(results, deviceResults, sizeof(results), cudaMemcpyDeviceToHost));
    auto nearRuntime = [](double actual, double expected) {
        require(
            std::isfinite(actual) &&
                std::abs(actual - expected) <= double(testTolerance(Scalar(1e-9))) * (1 + std::abs(expected)),
            "Selected-precision NURBS value mismatch");
    };
    for (int i = 0; i < 3; ++i) {
        double t = 0.5 * i;
        nearRuntime(results[i * 6].x, 4 * t / (1 + t));
        nearRuntime(results[i * 6].y, 1);
        nearRuntime(results[i * 6].z, 0);
        nearRuntime(results[i * 6 + 1].x, 2 / ((1 + t) * (1 + t)));
        nearRuntime(results[i * 6 + 2].y, 2.0 / 3.0);
        nearRuntime(results[i * 6 + 3].x, -2 / ((1 + t) * (1 + t) * (1 + t)));
        nearRuntime(ggm::norm2(results[i * 6 + 4]), 0);
        nearRuntime(ggm::norm2(results[i * 6 + 5]), 0);
    }
    NurbsSurface::destroy(surface);
    checkCuda(cudaFree(deviceResults));
}

template <typename Point>
__host__ __device__ static double boxExcess(OrientedBox const& box, Point p) {
    double3 d{p.x - box.center.x, p.y - box.center.y, p.z - box.center.z};
    double result = -std::numeric_limits<double>::infinity();
    double extents[]{box.halfExtents.x, box.halfExtents.y, box.halfExtents.z};
    for (int i = 0; i < 3; ++i) {
        auto a = box.axes[i];
        result = fmax(result, fabs(d.x * a.x + d.y * a.y + d.z * a.z) - extents[i]);
    }
    // Account for the loader's float OBB representation, especially zero-thickness planes.
    double tolerance = 64 * std::numeric_limits<float>::epsilon() * (1 + fmax(fmax(fabs(p.x), fabs(p.y)), fabs(p.z)));
    return result - tolerance;
}

constexpr int obbValidationDivisions = 64;
constexpr int obbValidationSamples = (obbValidationDivisions + 1) * (obbValidationDivisions + 2) / 2;

static __global__ void sampleObbCoverage(
    NurbsSurface const* surface,
    Scalar2 const* uvs,
    OrientedBox const* boxes,
    int count,
    double* excess) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= count * obbValidationSamples) {
        return;
    }
    int triangle = tid / obbValidationSamples;
    int rank = tid % obbValidationSamples;
    int i = 0;
    for (; i <= obbValidationDivisions; ++i) {
        int row = obbValidationDivisions + 1 - i;
        if (rank < row) {
            break;
        }
        rank -= row;
    }
    auto a = uvs[3 * triangle], b = uvs[3 * triangle + 1], c = uvs[3 * triangle + 2];
    double r = double(i) / obbValidationDivisions, s = double(rank) / obbValidationDivisions;
    Scalar3 p = surface->getPoint(a.x + r * (b.x - a.x) + s * (c.x - a.x), a.y + r * (b.y - a.y) + s * (c.y - a.y));
    if (!isfinite(p.x) || !isfinite(p.y) || !isfinite(p.z)) {
        excess[tid] = std::numeric_limits<double>::infinity();
        return;
    }
    excess[tid] = boxExcess(boxes[triangle], p);
}

static void checkObbCoverage(std::vector<BRepFace> const& faces) {
    size_t totalTriangles = 0;
    for (auto const& face : faces) {
        int count = static_cast<int>(face.positions.size() / 3);
        require(face.bvs.size() == size_t(count), "OBB count must equal the triangle count");
        for (int t = 0; t < count; ++t) {
            for (int k = 0; k < 3; ++k) {
                auto p = face.positions[3 * t + k];
                require(boxExcess(face.bvs[t], p) <= 0, "Stored triangle vertex lies outside its OBB");
            }
        }
        auto uCount = static_cast<uint32_t>(face.uknots.size()) - face.uDegree - 1;
        auto vCount = static_cast<uint32_t>(face.vknots.size()) - face.vDegree - 1;
        std::vector<Scalar3> points;
        for (auto p : face.ctrlpts) {
            points.push_back({Scalar(p.x), Scalar(p.y), Scalar(p.z)});
        }
        std::vector<Scalar> weights(face.weights.begin(), face.weights.end());
        std::vector<Scalar> ku(face.uknots.begin(), face.uknots.end());
        std::vector<Scalar> kv(face.vknots.begin(), face.vknots.end());
        std::vector<Scalar2> uvs;
        for (auto uv : face.uvs) {
            uvs.push_back({Scalar(uv.x), Scalar(uv.y)});
        }
        auto* surface = createNurbsSurface(
            points.data(),
            uCount,
            vCount,
            weights.data(),
            ku.data(),
            static_cast<uint32_t>(ku.size()),
            kv.data(),
            static_cast<uint32_t>(kv.size()));
        require(surface != nullptr, "Cannot create sample surface for OBB validation");
        Scalar2* deviceUvs = nullptr;
        OrientedBox* deviceBoxes = nullptr;
        double* deviceExcess = nullptr;
        checkCuda(cudaMalloc(&deviceUvs, uvs.size() * sizeof(Scalar2)));
        checkCuda(cudaMalloc(&deviceBoxes, face.bvs.size() * sizeof(OrientedBox)));
        size_t sampleCount = size_t(count) * obbValidationSamples;
        checkCuda(cudaMalloc(&deviceExcess, sampleCount * sizeof(double)));
        checkCuda(cudaMemcpy(deviceUvs, uvs.data(), uvs.size() * sizeof(Scalar2), cudaMemcpyHostToDevice));
        checkCuda(
            cudaMemcpy(deviceBoxes, face.bvs.data(), face.bvs.size() * sizeof(OrientedBox), cudaMemcpyHostToDevice));
        sampleObbCoverage<<<(sampleCount + 127u) / 128u, 128>>>(surface, deviceUvs, deviceBoxes, count, deviceExcess);
        std::vector<double> excess(sampleCount);
        checkCuda(cudaMemcpy(excess.data(), deviceExcess, excess.size() * sizeof(double), cudaMemcpyDeviceToHost));
        checkCuda(cudaFree(deviceUvs));
        checkCuda(cudaFree(deviceBoxes));
        checkCuda(cudaFree(deviceExcess));
        NurbsSurface::destroy(surface);
        for (size_t t = 0; t < excess.size(); ++t) {
            if (!std::isfinite(excess[t]) || excess[t] > 0) {
                throw std::runtime_error(
                    "NURBS sample outside OBB: face " + std::to_string(face.tag) + ", triangle " +
                    std::to_string(t / obbValidationSamples) + ", excess " + std::to_string(excess[t]));
            }
        }
        totalTriangles += count;
    }
    std::cout << "OBB coverage passed: " << totalTriangles << " triangles, "
              << totalTriangles * (obbValidationSamples + 3) << " surface samples and mesh vertices\n";
}

int main(int argc, char** argv) {
    try {
        require(argc == 2, "Pass the repository data directory");
        for (auto name : {"spin1.ibrep2", "spin2.ibrep2"}) {
            auto faces = loadBrepModel(std::filesystem::path(argv[1]) / name);
            require(!faces.empty(), "Empty sample model");
            for (auto const& face : faces) {
                require(face.secondDerivativeBounds.size() == face.uvs.size() / 3, "Derivative bounds count mismatch");
                require(face.bvs.size() * 3 == face.positions.size(), "OBB count mismatch");
                require(face.uvs.size() == face.positions.size(), "UV count mismatch");
                for (auto const& box : face.bvs) {
                    require(
                        box.halfExtents.x >= 0 && box.halfExtents.y >= 0 && box.halfExtents.z >= 0,
                        "Negative OBB half extent");
                    require(std::abs(ggm::norm2(box.axes[0]) - 1) < 1e-5, "Invalid OBB axis");
                }
            }
            auto sourcePath = std::filesystem::path(argv[1]) / name;
            sourcePath.replace_extension(".ibrep");
            auto sourceFaces = loadBrepGeometry(sourcePath);
            require(sourceFaces.size() == faces.size(), "Source/extended face count mismatch");
            for (size_t i = 0; i < faces.size(); ++i) {
                require(
                    sourceFaces[i].bvs.size() * 3 == sourceFaces[i].positions.size(),
                    "Source IBrep OBB count mismatch");
            }
        }
        int count = 0;
        auto status = cudaGetDeviceCount(&count);
        if (status != cudaSuccess || count == 0) {
            std::cerr << "CUDA GPU unavailable: " << cudaGetErrorString(status) << '\n';
            return 77;
        }
        checkSurface();
        checkTrimChordError();
        checkWorkspaceReuse();
        checkLocalBlockReduction();
        checkLocalObbPruning();
        for (auto name : {"spin1.ibrep2", "spin2.ibrep2"}) {
            checkObbCoverage(loadBrepModel(std::filesystem::path(argv[1]) / name));
        }
        writePlane("plane-a.ibrep2", 0);
        writePlane("plane-b.ibrep2", 3, false, 0, 1);
        auto faces = loadBrepModel("plane-b.ibrep2");
        near(faces.at(0).bvs.at(0).center.z, 3);
        near(faces.at(0).bvs.at(0).axes[1].y, 1);
        LocalDistanceResult result{};
        {
            DistanceQueryApp app("plane-a.ibrep2", "plane-b.ibrep2");
            checkTriangleUpload(app, true, loadBrepModel("plane-a.ibrep2"));
            checkTriangleUpload(app, false, faces);
            query(app, result);
            near(result.distanceSquared, 9);
        }
        // Geometry parsing preserves missing OBBs; the application must reject them.
        std::ifstream input("plane-a.ibrep2");
        std::string withoutBoxes{std::istreambuf_iterator<char>{input}, std::istreambuf_iterator<char>{}};
        auto start = withoutBoxes.find("+ obbs:");
        withoutBoxes.erase(start, withoutBoxes.find("+ Points:", start) - start);
        {
            std::ofstream output("plane-no-obbs.ibrep2");
            output << withoutBoxes;
        }
        require(loadBrepModel("plane-no-obbs.ibrep2").at(0).bvs.empty(), "Missing OBB section was not preserved");
        writePlane("plane-incomplete-obbs.ibrep2", 0, true);
        for (auto invalid : {"plane-no-obbs.ibrep2", "plane-incomplete-obbs.ibrep2"}) {
            // Also check failure after the first model has already allocated GPU surfaces.
            for (bool secondModel : {false, true}) {
                bool rejected = false;
                try {
                    DistanceQueryApp invalidApp(
                        secondModel ? "plane-a.ibrep2" : invalid, secondModel ? invalid : "plane-b.ibrep2");
                }
                catch (std::runtime_error const& error) {
                    require(
                        std::string(error.what()).find("OBB count must match triangle count") != std::string::npos,
                        "Unexpected error while rejecting invalid OBB data");
                    rejected = true;
                }
                require(rejected, "Application accepted missing or incomplete OBB data");
            }
        }
        // Moving the second plane sideways makes the closest pair lie on patch boundaries,
        // exercising FW refinement rather than only evaluating a stationary point.
        writePlane("plane-offset.ibrep2", 3, false, 3);
        DistanceQueryApp offsetApp("plane-a.ibrep2", "plane-offset.ibrep2");
        LocalDistanceResult offsetResult{};
        query(offsetApp, offsetResult);
        require(
            std::isfinite(offsetResult.distanceSquared) && std::abs(offsetResult.distanceSquared - 10) < 1e-4,
            "Boundary minimum from local FW refinement is incorrect");

        // Combine faces of different sizes, then make the larger model trigger the A/B swap.
        // BVH sorting places the far face before face 0. The nearest surface remains
        // face 0, so a stale triangle-to-surface order would produce the wrong distance.
        writePlane("plane-extra.ibrep2", 7, false, -100, 10, 8);
        {
            std::ifstream first("plane-b.ibrep2"), second("plane-extra.ibrep2");
            std::string text{std::istreambuf_iterator<char>{second}, std::istreambuf_iterator<char>{}};
            auto tag = text.find("+ tag: 0");
            text.replace(tag, std::string("+ tag: 0").size(), "+ tag: 1");
            std::ofstream combined("plane-multiface.ibrep2");
            combined << first.rdbuf() << text;
        }
        {
            DistanceQueryApp swappedApp("plane-multiface.ibrep2", "plane-a.ibrep2");
            require(
                swappedApp.gpuModelA().triangleCount == 4 && swappedApp.gpuModelB().triangleCount == 12,
                "Model swap did not occur");
            checkTriangleUpload(swappedApp, true, loadBrepModel("plane-a.ibrep2"));
            checkTriangleUpload(swappedApp, false, loadBrepModel("plane-multiface.ibrep2"));
            query(swappedApp, result);
            near(result.distanceSquared, 9);
        }
        // One root/leaf and odd triangle counts exercise exact allocations and automatic destruction.
        writePlane("plane-single.ibrep2", 0, false, 0, 0, 1);
        writePlane("plane-odd.ibrep2", 3, false, 0, 1, 3);
        {
            DistanceQueryApp app("plane-single.ibrep2", "plane-single.ibrep2");
            query(app, result);
            near(result.distanceSquared, 0);
        }
        {
            DistanceQueryApp app("plane-single.ibrep2", "plane-odd.ibrep2");
            checkTriangleUpload(app, false, loadBrepModel("plane-odd.ibrep2"));
            query(app, result);
            near(result.distanceSquared, 9);
        }
        // A constructor failing after allocating the first model must clean up partial allocations.
        bool failed = false;
        try {
            DistanceQueryApp app("plane-single.ibrep2", "missing-model.ibrep2");
        }
        catch (std::exception const&) {
            failed = true;
        }
        require(failed, "Construction with a missing model did not fail");
        {
            DistanceQueryApp app("plane-odd.ibrep2", "plane-single.ibrep2");
            query(app, result);
            near(result.distanceSquared, 9);
            // Exercise destruction during stack unwinding after successful construction.
            struct Unwind {};
            try {
                DistanceQueryApp temporary("plane-single.ibrep2", "plane-odd.ibrep2");
                throw Unwind{};
            }
            catch (Unwind const&) {
            }
            query(app, result);
            near(result.distanceSquared, 9);
        }
        // The other live instance must survive all allocations, queries and cleanup above.
        query(offsetApp, offsetResult);
        require(
            std::isfinite(offsetResult.distanceSquared) && std::abs(offsetResult.distanceSquared - 10) < 1e-4,
            "Independent query data was invalidated by another instance");
        std::cout << "Geometry migration checks passed\n";
    }
    catch (std::exception const& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
