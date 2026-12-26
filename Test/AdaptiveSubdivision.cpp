#include "Distance/PatchPairRefinement.cuh"
#include "Gpu/Utility.h"
#include "Gpu/Stream.h"
#include "Gpu/Buffer/Buffer.h"
#include "PrecisionSupport.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

static void require(bool condition, char const* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

static bool equal(Scalar2 a, Scalar2 b) {
    return a.x == b.x && a.y == b.y;
}

static bool equal(SurfacePatchDomain const& a, SurfacePatchDomain const& b) {
    return a.baseTriangleIndex == b.baseTriangleIndex && a.depth == b.depth && equal(a.bary0, b.bary0) &&
           equal(a.bary1, b.bary1) && equal(a.bary2, b.bary2);
}

static bool equal(SurfacePatchPair const& a, SurfacePatchPair const& b) {
    return equal(a.a, b.a) && equal(a.b, b.b);
}

static SurfacePatchDomain cornerDomain(int index, int depth = 0) {
    Scalar scale = std::ldexp(Scalar(1.0), -depth);
    return {index, depth, {0, 0}, {scale, 0}, {0, scale}};
}

struct Outputs {
    std::vector<SurfacePatchPair> children;
    std::vector<PatchPairSplitDecision> decisions;
};

static Outputs
run(std::vector<SurfacePatchPair> const& parents, std::vector<PatchPairRefinementMetrics> const& metrics) {
    size_t count = parents.size();
    require(count > 0 && count == metrics.size(), "Invalid test batch");
    SurfacePatchPair sentinel{cornerDomain(-100), cornerDomain(-200)};
    Outputs output{
        std::vector<SurfacePatchPair>(4 * count + 2, sentinel),
        std::vector<PatchPairSplitDecision>(count + 2, {PatchPairSplitSide::None, -100})
    };
    gpu::Stream stream(gpu::Stream::Flags::NonBlocking);
    gpu::Buffer<SurfacePatchPair> deviceParents(count);
    gpu::Buffer<PatchPairRefinementMetrics> deviceMetrics(count);
    gpu::Buffer<SurfacePatchPair> deviceChildren(output.children.size());
    gpu::Buffer<PatchPairSplitDecision> deviceDecisions(output.decisions.size());
    CHECK_CUDA(cudaMemcpyAsync(
        deviceParents.data(), parents.data(), count * sizeof(SurfacePatchPair), cudaMemcpyHostToDevice, stream.get()));
    CHECK_CUDA(cudaMemcpyAsync(
        deviceMetrics.data(),
        metrics.data(),
        count * sizeof(PatchPairRefinementMetrics),
        cudaMemcpyHostToDevice,
        stream.get()));
    CHECK_CUDA(cudaMemcpyAsync(
        deviceChildren.data(),
        output.children.data(),
        output.children.size() * sizeof(SurfacePatchPair),
        cudaMemcpyHostToDevice,
        stream.get()));
    CHECK_CUDA(cudaMemcpyAsync(
        deviceDecisions.data(),
        output.decisions.data(),
        output.decisions.size() * sizeof(PatchPairSplitDecision),
        cudaMemcpyHostToDevice,
        stream.get()));
    subdivideSurfacePatchPairs(
        static_cast<int>(count),
        deviceParents.data(),
        deviceMetrics.data(),
        deviceChildren.data() + 1,
        deviceDecisions.data() + 1,
        stream.get());
    CHECK_CUDA(cudaMemcpyAsync(
        output.children.data(),
        deviceChildren.data(),
        output.children.size() * sizeof(SurfacePatchPair),
        cudaMemcpyDeviceToHost,
        stream.get()));
    CHECK_CUDA(cudaMemcpyAsync(
        output.decisions.data(),
        deviceDecisions.data(),
        output.decisions.size() * sizeof(PatchPairSplitDecision),
        cudaMemcpyDeviceToHost,
        stream.get()));
    CHECK_CUDA(cudaStreamSynchronize(stream.get()));
    require(
        equal(output.children.front(), sentinel) && equal(output.children.back(), sentinel),
        "Subdivision wrote outside the child array");
    require(
        output.decisions.front().childCount == -100 && output.decisions.back().childCount == -100,
        "Subdivision wrote outside the decision array");
    output.children.erase(output.children.begin());
    output.children.pop_back();
    output.decisions.erase(output.decisions.begin());
    output.decisions.pop_back();
    for (size_t i = 0; i < count; ++i) {
        for (int child = output.decisions[i].childCount; child < 4; ++child) {
            require(equal(output.children[4 * i + child], sentinel), "Unused child slot was overwritten");
        }
    }
    return output;
}

static Scalar cross(Scalar2 a, Scalar2 b, Scalar2 c) {
    return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
}

static bool contains(SurfacePatchDomain const& triangle, Scalar2 p) {
    Scalar orientation = cross(triangle.bary0, triangle.bary1, triangle.bary2);
    Scalar tolerance = testTolerance(Scalar(1e-12)) * std::abs(orientation);
    Scalar sign = orientation < 0 ? -1 : 1;
    return sign * cross(triangle.bary0, triangle.bary1, p) >= -tolerance &&
           sign * cross(triangle.bary1, triangle.bary2, p) >= -tolerance &&
           sign * cross(triangle.bary2, triangle.bary0, p) >= -tolerance;
}

static Scalar2 interpolate(SurfacePatchDomain const& domain, Scalar x, Scalar y) {
    return {
        (1 - x - y) * domain.bary0.x + x * domain.bary1.x + y * domain.bary2.x,
        (1 - x - y) * domain.bary0.y + x * domain.bary1.y + y * domain.bary2.y
    };
}

// Non-unit, skewed original UV triangle, independent of the subdivision chart.
static double2 toUv(Scalar2 bary) {
    return {2 + 4 * double(bary.x) - bary.y, -4 + 2 * double(bary.x) + 12 * double(bary.y)};
}

static double deviation(SurfacePatchDomain const& domain, Scalar3 bounds) {
    auto a = toUv(domain.bary0);
    auto b = toUv(domain.bary1);
    auto c = toUv(domain.bary2);
    double du = std::max({a.x, b.x, c.x}) - std::min({a.x, b.x, c.x});
    double dv = std::max({a.y, b.y, c.y}) - std::min({a.y, b.y, c.y});
    return (bounds.x * du * du + 2 * bounds.y * du * dv + bounds.z * dv * dv) / 8;
}

static void checkCoverage(SurfacePatchDomain const& parent, SurfacePatchDomain const* children) {
    Scalar area = cross(parent.bary0, parent.bary1, parent.bary2);
    for (int i = 0; i < 4; ++i) {
        auto const& child = children[i];
        require(
            child.baseTriangleIndex == parent.baseTriangleIndex && child.depth == parent.depth + 1,
            "Subdivision lost triangle identity or depth");
        require(
            cross(child.bary0, child.bary1, child.bary2) == area / 4,
            "Children do not partition the parent area with the same winding");
        for (auto vertex : {child.bary0, child.bary1, child.bary2}) {
            require(contains(parent, vertex), "Child vertex left the parent domain");
            require(
                vertex.x >= 0 && vertex.y >= 0 && vertex.x + vertex.y <= 1,
                "Child left the original barycentric domain");
        }
        for (auto bounds : {Scalar3{3, 0, 0}, Scalar3{0, 7, 0}, Scalar3{0, 0, 5}, Scalar3{3, 7, 5}}) {
            require(
                deviation(child, bounds) <= deviation(parent, bounds) / 4 + Scalar(1e-12),
                "Midpoint subdivision did not quarter the inherited deviation bound");
        }
    }
    // Check interior and edge coverage, beyond checking just the four areas.
    for (int i = 0; i <= 24; ++i) {
        for (int j = 0; j <= 24 - i; ++j) {
            auto p = interpolate(parent, i / Scalar(24.0), j / Scalar(24.0));
            bool covered = false;
            for (int child = 0; child < 4; ++child) {
                covered |= contains(children[child], p);
            }
            require(covered, "Subdivision left a hole in the parent domain");
        }
    }
}

static void batchTest() {
    // Exercise both split directions, pass-throughs and a partial CUDA block.
    constexpr int count = 137;
    std::vector<SurfacePatchPair> parents(count);
    std::vector<PatchPairRefinementMetrics> metrics(count, {0, 10, 8, 1, 1, 100});
    std::vector<PatchPairSplitSide> expected(count, PatchPairSplitSide::A);
    for (int i = 0; i < count; ++i) {
        parents[i] = {cornerDomain(2 * i), cornerDomain(2 * i + 1)};
        switch (i % 11) {
        case 1:
            metrics[i] = {0, 10, 1, 8, 100, 1};
            expected[i] = PatchPairSplitSide::B;
            break;
        case 2:
            metrics[i] = {0, 10, 0, 0, 1, 10};
            expected[i] = PatchPairSplitSide::B;
            break;
        case 3:
            parents[i].a = cornerDomain(2 * i, 2);
            metrics[i] = {0, 10, 1, 1, 1, 1};
            expected[i] = PatchPairSplitSide::B;
            break;
        case 4:
            parents[i].a = cornerDomain(2 * i, maxSurfacePatchSubdivisionDepth);
            expected[i] = PatchPairSplitSide::B;
            break;
        case 5:
            parents[i].a = cornerDomain(2 * i, maxSurfacePatchSubdivisionDepth);
            parents[i].b = cornerDomain(2 * i + 1, maxSurfacePatchSubdivisionDepth);
            expected[i] = PatchPairSplitSide::None;
            break;
        case 6:
            metrics[i].lowerBound = 10;
            expected[i] = PatchPairSplitSide::None;
            break;
        case 7:
            metrics[i].lowerBound = 11;
            expected[i] = PatchPairSplitSide::None;
            break;
        case 8:
            std::swap(parents[i].a.bary1, parents[i].a.bary2);
            break;
        case 9:
            parents[i].b = cornerDomain(2 * i + 1, maxSurfacePatchSubdivisionDepth);
            metrics[i] = {0, 10, 1, 8, 1, 1};
            break;
        case 10:
            parents[i].a = cornerDomain(2 * i, maxSurfacePatchSubdivisionDepth - 1);
            break;
        }
    }
    auto result = run(parents, metrics);
    for (int i = 0; i < count; ++i) {
        auto decision = result.decisions[i];
        require(decision.side == expected[i], "Incorrect side selected for refinement");
        require(decision.childCount == (decision.side == PatchPairSplitSide::None ? 1 : 4), "Incorrect child count");
        if (decision.side == PatchPairSplitSide::None) {
            require(equal(result.children[4 * i], parents[i]), "Unsplit region was lost");
            continue;
        }
        SurfacePatchDomain selected[4];
        for (int child = 0; child < 4; ++child) {
            auto const& pair = result.children[4 * i + child];
            bool splitA = decision.side == PatchPairSplitSide::A;
            require(
                equal(splitA ? pair.b : pair.a, splitA ? parents[i].b : parents[i].a),
                "Subdivision changed the opposite side of the product domain");
            selected[child] = splitA ? pair.a : pair.b;
        }
        checkCoverage(decision.side == PatchPairSplitSide::A ? parents[i].a : parents[i].b, selected);
    }
}

static void repeatedRefinementTest() {
    SurfacePatchPair parent{cornerDomain(10), cornerDomain(20)};
    Scalar3 boundsA{3, 7, 5};
    Scalar3 boundsB{1, 2, 4};
    Scalar initialError = deviation(parent.a, boundsA) + deviation(parent.b, boundsB);
    for (int iteration = 0; iteration < 24; ++iteration) {
        PatchPairRefinementMetrics metrics{
            0, 1000, Scalar(deviation(parent.a, boundsA)), Scalar(deviation(parent.b, boundsB)), 1, 1
        };
        auto result = run({parent}, {metrics});
        auto side = result.decisions[0].side;
        require(
            side == (metrics.deviationA >= metrics.deviationB ? PatchPairSplitSide::A : PatchPairSplitSide::B),
            "Repeated refinement did not select the larger error contribution");
        Scalar error = metrics.deviationA + metrics.deviationB;
        for (int child = 0; child < 4; ++child) {
            auto const& next = result.children[child];
            Scalar nextError = deviation(next.a, boundsA) + deviation(next.b, boundsB);
            require(
                nextError <= Scalar(0.625) * error + Scalar(1e-12),
                "Refinement did not achieve its guaranteed product-domain error reduction");
        }
        // Follow different corner and central descendants across both sides.
        parent = result.children[iteration % 4];
    }
    require(parent.a.depth > 0 && parent.b.depth > 0, "One surface was never refined");
    require(
        deviation(parent.a, boundsA) + deviation(parent.b, boundsB) < initialError * Scalar(1e-6),
        "Repeated refinement failed to shrink the geometric error");
}

int main() {
    try {
        subdivideSurfacePatchPairs(0, nullptr, nullptr, nullptr, nullptr);
        for (int count : {-1, std::numeric_limits<int>::max() / 4 + 1}) {
            bool caught = false;
            try {
                subdivideSurfacePatchPairs(count, nullptr, nullptr, nullptr, nullptr);
            }
            catch (std::invalid_argument const&) {
                caught = true;
            }
            require(caught, "Invalid count was accepted");
        }
        int devices = 0;
        auto status = cudaGetDeviceCount(&devices);
        if (status != cudaSuccess || devices == 0) {
            std::cerr << "CUDA GPU unavailable: " << cudaGetErrorString(status) << '\n';
            return 77;
        }
        batchTest();
        repeatedRefinementTest();
        std::cout << "GPU pair subdivision: coverage, error contraction, depth limits and stream ordering passed\n";
        return 0;
    }
    catch (std::exception const& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
