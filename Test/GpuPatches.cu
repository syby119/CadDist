#include "App/GpuPatches.h"
#include "App/CadUntrimModel.h"
#include "Gpu/Utility.h"
#include "Type.h"

#include <GGM/Surface/BezierSurface.h>
#include <GGM/Surface/BsplineSurface.h>
#include <GGM/Surface/Cone.h>
#include <GGM/Surface/Cylinder.h>
#include <GGM/Surface/Plane.h>
#include <GGM/Surface/RationalBezierSurface.h>
#include <GGM/Surface/RationalBsplineSurface.h>
#include <GGM/Surface/Sphere.h>
#include <GGM/Surface/Torus.h>

#include <array>
#include <cmath>
#include <iostream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

static_assert(
    std::is_trivially_copyable_v<CPatch> && std::is_trivially_copyable_v<HPatch> &&
    std::is_trivially_copyable_v<TPatch>);
static_assert(sizeof(CPatch) == 24 && sizeof(HPatch) == 24 && sizeof(TPatch) == 64);

constexpr std::array<double, 12> identity{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};
constexpr caduntrim::AnalyticSurface frame{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, 0, 0};

static CadUntrimModel fixture() {
    CadUntrimModel model{};
    model.geometry = {{caduntrim::Kind::Plane, frame}};
    model.faces = {{0, identity}, {0, identity}};
    model.faces[1].placement[11] = 1; // Same plane placed at z = 0 and z = 1.
    // A sentinel row, a rational quadratic C, a cubic H, and a linear range shared by both types.
    model.coefficients = {
        {23, 42, 1, 0, 0, 0},
        {1, -2, 2, 2, 1, 0.5},
        {3, 0, 1, -1, 2, -0.25},
        {0, 1, 1, 1, -1, 0.75},
        {5.7545680081266015, 20.392052078516745, 1, 4.2185568457616016e-9, 6.281761883994089e-8, 0},
        {0, 1, 2, 1, 0.25, 0},
        {-2, 3, 1, 0, -0.5, 0},
        {2, -1, 2, -1, 1, 0},
        {-1, 1, 1, 2, 0, 0},
        {0, -1, 1, 1, 1, 0}
    };
    // The first two records in each family share geometry but have opposite
    // orientations. Both must evaluate the same forward map on the device.
    model.cPatches = {{0, false, {1, 3}}, {1, true, {1, 3}}, {1, false, {8, 2}}};
    caduntrim::UV apex{model.coefficients[4][0], model.coefficients[4][1]};
    model.hPatches = {{1, false, {4, 4}, apex}, {0, true, {4, 4}, apex}, {0, false, {8, 2}, {-1, 1}}};
    std::array vertices{caduntrim::UV{1, -2}, caduntrim::UV{3, 1}, caduntrim::UV{-1, 4}};
    model.tPatches = {{0, false, vertices}, {1, true, vertices}};
    return model;
}

// Independent homogeneous de Casteljau evaluation in double precision.
static caduntrim::UV reference(CadUntrimModel const& model, caduntrim::BernsteinRange range, double x, double y) {
    std::vector<std::array<double, 3>> work(range.count);
    for (size_t i = 0; i < work.size(); ++i) {
        auto const& row = model.coefficients[range.start + i];
        work[i] = {row[0] + y * row[3], row[1] + y * row[4], row[2] + y * row[5]};
    }
    for (size_t n = work.size(); n > 1; --n) {
        for (size_t i = 0; i + 1 < n; ++i) {
            for (int j = 0; j < 3; ++j) {
                work[i][j] = (1 - x) * work[i][j] + x * work[i + 1][j];
            }
        }
    }
    return {work[0][0] / work[0][2], work[0][1] / work[0][2]};
}

struct Sample {
    uint64_t surface;
    double u, v, z;
};

// Repack on the device to check the tag and address before dereferencing the pointer.
template <class Surface>
static __device__ double3 sampleSurface(uint64_t surface, double u, double v) {
    auto ptr = surfacePointer<Surface>(surface);
    if (!ptr || packSurface(ptr) != surface) {
        return {NAN, NAN, NAN};
    }
    return ptr->getPoint(u, v);
}

template <class Patch>
static __global__ void evaluate(Patch const* patches, double2 const* parameters, Sample* samples) {
    auto const& patch = patches[blockIdx.x];
    auto st = parameters[threadIdx.x];
    auto uv = patch.uv(st.x, st.y);
    static_assert(std::is_same_v<decltype(uv), double2>);
    auto z = sampleSurface<ggm::TPlane<double3>>(patch.surface, uv.x, uv.y).z;
    samples[blockIdx.x * blockDim.x + threadIdx.x] = {patch.surface, uv.x, uv.y, z};
}

template <class Patch, class Records, class Evaluate>
static auto check(char const* name, gpu::Buffer<Patch> const& patches, Records const& records, Evaluate expected) {
    if (patches.size() != records.size()) {
        throw std::runtime_error("Patch count changed during upload");
    }
    constexpr double2 points[]{{0, 0}, {1, 0}, {0, 1}, {0.25, 0}, {0, 0.75}, {0.75, 0.25}, {0.123, 0.625}};
    constexpr unsigned count = std::size(points);
    gpu::Buffer<double2> parameters(count);
    parameters.copyFromHost(points);
    gpu::Buffer<Sample> output(patches.size() * count);
    evaluate<<<static_cast<unsigned>(patches.size()), count>>>(patches.data(), parameters.data(), output.data());
    CHECK_CUDA(cudaGetLastError());
    std::vector<Sample> samples(output.size());
    output.copyToHost(samples.data());
    constexpr double tolerance = 64 * std::numeric_limits<double>::epsilon();
    for (size_t i = 0; i < records.size(); ++i) {
        auto const& patch = records[i];
        for (unsigned j = 0; j < count; ++j) {
            auto st = points[j];
            auto uv = expected(patch, st.x, st.y);
            auto result = samples[i * count + j];
            // The two fixture planes have z equal to their face index.
            if (surfaceType(result.surface) != ggm::SurfaceType::Plane || result.z != patch.face ||
                !(std::abs(result.u - uv[0]) <= tolerance && std::abs(result.v - uv[1]) <= tolerance)) {
                std::cerr << name << '[' << i << "] sample " << j << " expected (" << uv[0] << ", " << uv[1]
                          << "), got (" << result.u << ", " << result.v << ")\n";
                throw std::runtime_error("GPU patch metadata or UV mismatch");
            }
        }
    }
    return samples;
}

// Each sample uses a known point on the GGM object, independent of the UV map.
static __global__ void sampleSurfaces(TPatch const* patches, double3* result) {
    auto i = threadIdx.x;
    auto s = patches[i].surface;
    switch (surfaceType(s)) {
    case ggm::SurfaceType::Cylinder:
        result[i] = sampleSurface<ggm::TCylinder<double3>>(s, 0, 1);
        break;
    case ggm::SurfaceType::Cone:
        result[i] = sampleSurface<ggm::TCone<double3>>(s, 0, 1);
        break;
    case ggm::SurfaceType::Sphere:
        result[i] = sampleSurface<ggm::TSphere<double3>>(s, 0, 0);
        break;
    case ggm::SurfaceType::Torus:
        result[i] = sampleSurface<ggm::TTorus<double3>>(s, 0, 1.5707963267948966);
        break;
    case ggm::SurfaceType::Bezier:
        result[i] = sampleSurface<ggm::TBezierSurface<double3>>(s, 0.25, 0.5);
        break;
    case ggm::SurfaceType::RationalBezier:
        result[i] = sampleSurface<ggm::TRationalBezierSurface<Double4, double3>>(s, 0.25, 0.5);
        break;
    case ggm::SurfaceType::Bspline:
        result[i] = sampleSurface<ggm::TBsplineSurface<double3>>(s, 0.25, 0.5);
        break;
    case ggm::SurfaceType::RationalBspline:
        result[i] = sampleSurface<ggm::TRationalBsplineSurface<Double4, double3>>(s, 0.25, 0.5);
        break;
    default:
        result[i] = {NAN, NAN, NAN};
    }
}

static void checkSurfaces() {
    using namespace caduntrim;
    CadUntrimModel model{};
    std::vector<ggm::SurfaceType> types;
    std::vector<double3> expected;
    auto add = [&](Geometry geometry, ggm::SurfaceType type, double3 point) {
        auto i = static_cast<uint32_t>(model.faces.size());
        model.geometry.push_back(std::move(geometry));
        model.faces.push_back({i, identity});
        model.tPatches.push_back({i, false, {}});
        types.push_back(type);
        expected.push_back(point);
    };
    auto surface = frame;
    surface.a = 3;
    add({Kind::Cylinder, surface}, ggm::SurfaceType::Cylinder, {3, 0, 1});
    surface.b = std::atan(0.5);
    // CadUntrim and GGM both measure v along the cone's generator.
    add({Kind::Cone, surface}, ggm::SurfaceType::Cone, {3 + std::sin(surface.b), 0, std::cos(surface.b)});
    add({Kind::Sphere, surface}, ggm::SurfaceType::Sphere, {3, 0, 0});
    surface.b = 1;
    add({Kind::Torus, surface}, ggm::SurfaceType::Torus, {3, 0, 1});

    ControlNet net{};
    net.u = net.v = {1, 2, false, {}};
    // CadUntrim must preserve this offset even when float distance queries round the height to 6.
    constexpr double height = 6.0 + 0x1p-24;
    net.poles = {{{0, 0, 0}, 1}, {{2, 0, 0}, 1}, {{0, 3, 0}, 1}, {{2, 3, height}, 1}};
    for (auto kind : {Kind::BezierSurface, Kind::BSplineSurface}) {
        bool bezier = kind == Kind::BezierSurface;
        if (!bezier) {
            net.u.knots = net.v.knots = {{0, 2}, {1, 2}};
        }
        net.poles[1].weight = net.poles[3].weight = 1;
        add({kind, net}, bezier ? ggm::SurfaceType::Bezier : ggm::SurfaceType::Bspline, {0.5, 1.5, height / 8});
        net.poles[1].weight = net.poles[3].weight = 3;
        add({kind, net},
            bezier ? ggm::SurfaceType::RationalBezier : ggm::SurfaceType::RationalBspline,
            {1, 1.5, height / 4});
    }
    // At u=0.25 the last span interpolates from the last pole back to the first.
    net.u = {1, 2, true, {{-0.5, 1}, {0, 1}, {1, 1}}};
    net.poles[1].weight = net.poles[3].weight = 1;
    add({Kind::BSplineSurface, net}, ggm::SurfaceType::Bspline, {1.5, 1.5, 3 * height / 8});

    GpuPatches gpu(model);
    std::vector<TPatch> patches(types.size());
    CHECK_CUDA(cudaMemcpy(patches.data(), gpu.tPatches().data(), gpu.tPatches().sizeBytes(), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < types.size(); ++i) {
        auto s = patches[i].surface;
        if ((s >> 60) != static_cast<uint64_t>(types[i]) || surfaceType(s) != types[i] || !surfacePointer(s)) {
            throw std::runtime_error("Invalid packed surface pointer or type");
        }
    }
    gpu::Buffer<double3> output(types.size());
    sampleSurfaces<<<1, static_cast<unsigned>(types.size())>>>(gpu.tPatches().data(), output.data());
    CHECK_CUDA(cudaGetLastError());
    std::vector<double3> points(types.size());
    output.copyToHost(points.data());
    for (size_t i = 0; i < types.size(); ++i) {
        auto a = points[i];
        auto b = expected[i];
        if (!(std::abs(a.x - b.x) + std::abs(a.y - b.y) + std::abs(a.z - b.z) < 1e-12)) {
            throw std::runtime_error("Incorrect device surface at index " + std::to_string(i));
        }
    }
}

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        return 77;
    }
    try {
        auto const model = fixture();
        GpuPatches gpu{fixture()}; // Release the upload source before any kernel reads the coefficients.
        auto c = check("C", gpu.cPatches(), model.cPatches, [&](auto const& p, double s, double t) {
            return reference(model, p.coefficients, s + t, t);
        });
        auto h = check("H", gpu.hPatches(), model.hPatches, [&](auto const& p, double s, double t) {
            return reference(model, p.coefficients, t, s);
        });
        if (h[0].u == h[1].u || h[0].v == h[1].v) {
            throw std::runtime_error("H patch lost the sub-float UV offsets from P to A");
        }
        auto t = check("T", gpu.tPatches(), model.tPatches, [](auto const& p, double s, double t) {
            auto const& [tip, a, b] = p.vertices;
            return caduntrim::UV{
                (1 - s - t) * tip[0] + s * a[0] + t * b[0], (1 - s - t) * tip[1] + s * a[1] + t * b[1]
            };
        });
        if (c.front().surface != t.front().surface || h.front().surface != t.back().surface ||
            c.front().surface == h.front().surface) {
            throw std::runtime_error("Patch families must share the same device surface per face");
        }
        checkSurfaces();
    }
    catch (std::exception const& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
