#include "SecondDerivativeBounds.h"
#include "App/BrepLoader.h"
#include "Type.h"

#include <GGM/Algorithm/DerivativeBounds/SurfaceSecondDerivativeBounds.h>
#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <utility>
#ifdef _OPENMP
#include <omp.h>
#endif

// Host-only coefficient arithmetic can use extended precision without changing
// the model or its saved double values. This is particularly useful when a
// narrow knot cell differentiates almost equal extracted control points.
struct BoundsPoint3 {
    long double x, y, z;
};
struct BoundsPoint4 {
    long double x, y, z, w;
};

static double roundBoundUp(long double value) {
    double result = static_cast<double>(value);
    if (static_cast<long double>(result) < value) {
        result = std::nextafter(result, std::numeric_limits<double>::infinity());
    }
    return result;
}

static uint32_t validateKnots(std::vector<double> const& knots, uint32_t degree) {
    if (knots.size() > INT_MAX || degree == 0 || knots.size() <= size_t(degree) + 1) {
        throw std::runtime_error("Invalid degree or knot count for derivative bounds");
    }
    auto count = static_cast<uint32_t>(knots.size() - degree - 1);
    if (degree >= count || !std::is_sorted(knots.begin(), knots.end()) ||
        !std::all_of(knots.begin(), knots.end(), [](double x) { return std::isfinite(x); }) ||
        !(knots[degree] < knots[count])) {
        throw std::runtime_error("Invalid knot domain for derivative bounds");
    }
    for (uint32_t i = 0; i < count; ++i) {
        if (!(knots[i] < knots[i + degree + 1])) {
            throw std::runtime_error("Zero-support B-spline basis function");
        }
    }
    return count;
}

static double clampParameter(double value, double lower, double upper) {
    if (!std::isfinite(value)) {
        throw std::runtime_error("Nonfinite triangle UV");
    }
    return std::clamp(value, lower, upper);
}

// A surface patch only needs the derivative limits approached from its own UV
// interior. GGM's general closed-triangle query also includes an adjacent knot
// cell that touches just a boundary edge/vertex. On a very narrow outside cell
// this can add an arbitrarily large second derivative that the patch never
// traverses. Keep the original GGM Bernstein calculations, but omit those
// outside cells when continuity guarantees the same boundary surface value.
// Degenerate triangles and potentially discontinuous knots retain both sides.
template <typename Control>
static bool patchInteriorBounds(
    std::vector<Control> const& points,
    std::vector<long double> const& uKnots,
    std::vector<long double> const& vKnots,
    int p,
    int q,
    double2 a,
    double2 b,
    double2 c,
    double3& result) {
    using Scalar = long double;
    using Impl = ggm::detail::surface_derivative_bounds2::Implementation<Scalar, BoundsPoint3>;
    using Base = Impl::Base;
    long double area = (static_cast<long double>(b.x) - a.x) * (static_cast<long double>(c.y) - a.y) -
                       (static_cast<long double>(b.y) - a.y) * (static_cast<long double>(c.x) - a.x);
    Impl::Polygon triangle{{a.x, a.y}, {b.x, b.y}, {c.x, c.y}};
    auto box = Impl::bounds(triangle);
    int const uCount = int(uKnots.size()) - p - 1;
    int const vCount = int(vKnots.size()) - q - 1;
    auto continuous = [](auto const& knots, int degree, Scalar knot) {
        // A float query rounds both the UV endpoint and this equal knot to
        // exactly the same value. Do not use the one-sided simplification if
        // rounding merges neighboring knots into a discontinuity, however.
        return std::count(knots.begin(), knots.end(), knot) <= degree &&
               std::count_if(knots.begin(), knots.end(), [knot](Scalar x) { return float(x) == float(knot); }) <=
                   degree;
    };
    auto outsideAtContinuousBoundary =
        [&](Scalar lower, Scalar upper, Scalar queryLower, Scalar queryUpper, auto const& knots, int degree) {
            return area != 0 && ((upper == queryLower && continuous(knots, degree, upper)) ||
                                 (lower == queryUpper && continuous(knots, degree, lower)));
        };
    std::vector<Scalar> eu(size_t(p + 1) * (p + 1)), ev(size_t(q + 1) * (q + 1));
    auto controls = std::make_unique<Control[]>(size_t(p + 1) * (q + 1));
    Impl::ABCBounds aggregate;
    bool found = false;
    for (int u = p; u < uCount; ++u) {
        Scalar u0 = uKnots[u], u1 = uKnots[u + 1];
        if (u1 <= u0 || u1 < box.u0 || u0 > box.u1 || outsideAtContinuousBoundary(u0, u1, box.u0, box.u1, uKnots, p)) {
            continue;
        }
        for (int v = q; v < vCount; ++v) {
            Scalar v0 = vKnots[v], v1 = vKnots[v + 1];
            if (v1 <= v0 || v1 < box.v0 || v0 > box.v1 ||
                outsideAtContinuousBoundary(v0, v1, box.v0, box.v1, vKnots, q)) {
                continue;
            }
            Impl::Rect cell{u0, u1, v0, v1};
            auto intersection = Impl::clipPolygon(triangle, cell);
            if (intersection.empty()) {
                continue;
            }
            ggm::extractBezierPatch(
                points.data(), vCount, uKnots.data(), p, u, vKnots.data(), q, v, eu.data(), ev.data(), controls.get());
            Impl::TensorNet<BoundsPoint3> x(p, q);
            for (size_t i = 0; i < x.values.size(); ++i) {
                auto point = controls[i];
                if (!Base::isFiniteControlPoint(point)) {
                    return false;
                }
                x.values[i] = {point.x, point.y, point.z};
            }
            Impl::ABCBounds local;
            bool succeeded;
            if constexpr (ggm::Vec4Like<Control>) {
                Impl::TensorNet<Scalar> w(p, q);
                for (size_t i = 0; i < w.values.size(); ++i) {
                    w.values[i] = controls[i].w;
                }
                auto fields = Impl::rationalFields(std::move(x), std::move(w));
                succeeded = Impl::boundByTriangles(
                    intersection,
                    [&](auto const& part, auto& bound) {
                        return Impl::rationalTriangleBounds(fields, part, cell, bound);
                    },
                    [&](auto const& rectangle, auto& bound) {
                        return Impl::rationalTermwiseBoxBounds(fields, rectangle, cell, bound);
                    },
                    local);
            }
            else {
                auto fields = Impl::polynomialFields(x);
                succeeded = Impl::boundByTriangles(
                    intersection,
                    [&](auto const& part, auto& bound) {
                        return Impl::polynomialTriangleBounds(fields, part, cell, bound);
                    },
                    [&](auto const& rectangle, auto& bound) {
                        bound = Impl::polynomialBoxBounds(fields, rectangle, cell);
                        return bound.finite();
                    },
                    local);
            }
            if (!succeeded || !local.finite()) {
                return false;
            }
            aggregate.include(local);
            found = true;
        }
    }
    result = {roundBoundUp(aggregate.A), roundBoundUp(aggregate.B), roundBoundUp(aggregate.C)};
    return found && aggregate.finite() && std::isfinite(result.x) && std::isfinite(result.y) && std::isfinite(result.z);
}

std::vector<double3> computeSecondDerivativeBounds(BRepFace& face) {
    uint32_t uCount = validateKnots(face.uknots, face.uDegree);
    uint32_t vCount = validateKnots(face.vknots, face.vDegree);
    if (face.ctrlpts.size() != size_t(uCount) * vCount || face.weights.size() != face.ctrlpts.size()) {
        throw std::runtime_error("Invalid control point or weight counts for derivative bounds");
    }
    if (face.uvs.size() % 3 != 0 || face.uvs.size() != face.positions.size()) {
        throw std::runtime_error("Invalid triangle/UV counts for derivative bounds");
    }

    // Equal weights cancel exactly. Only build the control net used by the bounds calculation.
    bool constantWeights =
        std::all_of(face.weights.begin(), face.weights.end(), [&](double w) { return w == face.weights.front(); });
    std::vector<BoundsPoint4> homogeneous(constantWeights ? 0 : face.ctrlpts.size());
    std::vector<BoundsPoint3> polynomial(constantWeights ? face.ctrlpts.size() : 0);
    for (size_t i = 0; i < face.ctrlpts.size(); ++i) {
        auto p = face.ctrlpts[i];
        double w = face.weights[i];
        if (!std::isfinite(w) || !(w > 0) || !std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z) ||
            !std::isfinite(w * p.x) || !std::isfinite(w * p.y) || !std::isfinite(w * p.z)) {
            throw std::runtime_error("Derivative bounds require finite control points and positive finite weights");
        }
        if (constantWeights) {
            polynomial[i] = {p.x, p.y, p.z};
        }
        else {
            long double extendedWeight = w;
            homogeneous[i] = {extendedWeight * p.x, extendedWeight * p.y, extendedWeight * p.z, extendedWeight};
        }
    }
    for (auto& uv : face.uvs) {
        uv.x = clampParameter(uv.x, face.uknots[face.uDegree], face.uknots[uCount]);
        uv.y = clampParameter(uv.y, face.vknots[face.vDegree], face.vknots[vCount]);
    }

    // Extract each cell directly, including both sides of fully repeated interior knots.
    std::vector<long double> uKnots(face.uknots.begin(), face.uknots.end());
    std::vector<long double> vKnots(face.vknots.begin(), face.vknots.end());
    std::vector<double3> bounds(face.uvs.size() / 3);
    std::atomic<size_t> failedTriangle{bounds.size()};
    std::exception_ptr failure;
    std::mutex failureMutex;
#ifdef _OPENMP
    int workers = std::min(8, omp_get_max_threads());
#pragma omp parallel for schedule(dynamic, 32) num_threads(workers) if (bounds.size() > 64)
#endif
    for (std::ptrdiff_t index = 0; index < static_cast<std::ptrdiff_t>(bounds.size()); ++index) {
        auto i = static_cast<size_t>(index);
        try {
            auto a = face.uvs[3 * i];
            auto b = face.uvs[3 * i + 1];
            auto c = face.uvs[3 * i + 2];
            auto& bound = bounds[i];
            auto compute = [&](auto const& points) {
                return patchInteriorBounds(
                    points, uKnots, vKnots, int(face.uDegree), int(face.vDegree), a, b, c, bound);
            };
            if (!(constantWeights ? compute(polynomial) : compute(homogeneous))) {
                failedTriangle.store(i);
            }
        }
        catch (...) {
            std::lock_guard<std::mutex> lock(failureMutex);
            failure = std::current_exception();
        }
    }
    if (failure) {
        std::rethrow_exception(failure);
    }
    if (failedTriangle.load() != bounds.size()) {
        throw std::runtime_error(
            "GGM derivative bounds failed on face " + std::to_string(face.tag) + ", triangle " +
            std::to_string(failedTriangle.load()));
    }
    return bounds;
}

void recomputeIBrepBounds(std::filesystem::path const& input, std::filesystem::path const& output) {
    if (input.extension() != ".ibrep2" || output.extension() != ".ibrep2") {
        throw std::runtime_error("Bounds recomputation requires .ibrep2 input and output");
    }
    std::error_code error;
    if (std::filesystem::absolute(input).lexically_normal() == std::filesystem::absolute(output).lexically_normal() ||
        std::filesystem::equivalent(input, output, error)) {
        throw std::runtime_error("Use a different output path to preserve the input IBrep2");
    }
    auto faces = loadBrepModel(input);
    if (faces.empty()) {
        throw std::runtime_error("Cannot recompute bounds for an empty IBrep2");
    }
    for (auto& face : faces) {
        auto const originalUvs = face.uvs;
        face.secondDerivativeBounds = computeSecondDerivativeBounds(face);
        for (size_t i = 0; i < originalUvs.size(); ++i) {
            if (originalUvs[i].x != face.uvs[i].x || originalUvs[i].y != face.uvs[i].y) {
                throw std::runtime_error("Bounds-only recomputation cannot change saved UVs");
            }
        }
        if ((face.tag + 1) % 100 == 0 || size_t(face.tag) + 1 == faces.size()) {
            std::cerr << "Recomputed bounds for faces " << face.tag + 1 << '/' << faces.size() << '\n';
        }
    }
    std::ifstream source(input, std::ios::binary);
    std::ofstream destination(output, std::ios::binary);
    if (!source || !destination) {
        throw std::runtime_error("Cannot open bounds recomputation input/output");
    }
    destination << std::setprecision(std::numeric_limits<double>::max_digits10);
    BRepFace const* currentFace = nullptr;
    std::string line;
    size_t sections = 0;
    while (std::getline(source, line)) {
        if (line.starts_with("+ tag:")) {
            currentFace = &faces.at(std::stoul(line.substr(6)));
        }
        destination << line;
        if (!source.eof()) {
            destination << '\n';
        }
        if (line.starts_with("+ secondDerivativeBounds:")) {
            if (!currentFace) {
                throw std::runtime_error("Bounds section precedes face tag");
            }
            auto count = std::stoull(line.substr(std::string("+ secondDerivativeBounds:").size()));
            if (count != currentFace->secondDerivativeBounds.size()) {
                throw std::runtime_error("Bounds section count mismatch");
            }
            for (auto bound : currentFace->secondDerivativeBounds) {
                if (!std::getline(source, line) || !line.starts_with("    + [")) {
                    throw std::runtime_error("Truncated bounds section");
                }
                bool crlf = !line.empty() && line.back() == '\r';
                destination << "    + [" << bound.x << ", " << bound.y << ", " << bound.z << ']';
                if (!source.eof()) {
                    destination << (crlf ? "\r\n" : "\n");
                }
            }
            ++sections;
        }
    }
    destination.close();
    if (!source.eof() || !destination || sections != faces.size()) {
        throw std::runtime_error("Cannot finish bounds-only recomputation");
    }
}

void extendIBrep(std::filesystem::path const& input, std::filesystem::path const& output) {
    if (input.extension() != ".ibrep") {
        throw std::runtime_error("Converter input must have the .ibrep extension: " + input.string());
    }
    if (output.extension() != ".ibrep2") {
        throw std::runtime_error("Converter output must have the .ibrep2 extension: " + output.string());
    }
    std::error_code error;
    if (std::filesystem::absolute(input).lexically_normal() == std::filesystem::absolute(output).lexically_normal() ||
        std::filesystem::equivalent(input, output, error)) {
        throw std::runtime_error("Use a different output path to preserve the input IBrep");
    }
    auto faces = loadBrepGeometry(input);
    if (faces.empty()) {
        throw std::runtime_error("Cannot compute bounds for an empty IBrep");
    }
    std::vector<std::vector<double2>> originalUvs(faces.size());
    for (auto& face : faces) {
        originalUvs.at(face.tag) = face.uvs;
        face.secondDerivativeBounds = computeSecondDerivativeBounds(face);
        if ((face.tag + 1) % 100 == 0 || size_t(face.tag) + 1 == faces.size()) {
            std::cerr << "Computed bounds for faces " << face.tag + 1 << '/' << faces.size() << '\n';
        }
    }

    std::ifstream source(input);
    if (!source) {
        throw std::runtime_error("Cannot open input IBrep " + input.string());
    }
    std::ostringstream content;
    content << std::setprecision(std::numeric_limits<double>::max_digits10);
    size_t clampedVertices = 0;
    double maxClampU = 0, maxClampV = 0;
    BRepFace const* currentFace = nullptr;
    auto appendBounds = [&] {
        if (!currentFace) {
            return;
        }
        auto const& bounds = currentFace->secondDerivativeBounds;
        content << "+ secondDerivativeBounds: " << bounds.size() << " # ||Suu||, ||Suv||, ||Svv|| (GGM v2)\n";
        for (auto bound : bounds) {
            content << "    + [" << bound.x << ", " << bound.y << ", " << bound.z << "]\n";
        }
    };
    std::string line;
    while (std::getline(source, line)) {
        if (line.starts_with("Face")) {
            currentFace = nullptr;
        }
        if (line.starts_with("+ tag:")) {
            currentFace = &faces.at(std::stoul(line.substr(6)));
        }
        if (line.starts_with("+ secondDerivativeBounds:")) {
            auto count = std::stoull(line.substr(std::string("+ secondDerivativeBounds:").size()));
            if (!currentFace || count != currentFace->secondDerivativeBounds.size()) {
                throw std::runtime_error("Existing secondDerivativeBounds count must match the triangle count");
            }
            for (size_t i = 0; i < count; ++i) {
                if (!std::getline(source, line) || !line.starts_with("    + [")) {
                    throw std::runtime_error("Truncated existing secondDerivativeBounds section");
                }
            }
            continue;
        }
        content << line << '\n';
        if (line.starts_with("+ uvs:") && currentFace) {
            for (size_t i = 0; i < currentFace->uvs.size(); ++i) {
                if (!std::getline(source, line)) {
                    throw std::runtime_error("Truncated UV section");
                }
                auto uv = currentFace->uvs[i];
                auto original = originalUvs[currentFace->tag][i];
                if (uv.x == original.x && uv.y == original.y) {
                    content << line << '\n';
                }
                else {
                    ++clampedVertices;
                    maxClampU = std::max(maxClampU, std::abs(uv.x - original.x));
                    maxClampV = std::max(maxClampV, std::abs(uv.y - original.y));
                    // Save corrected endpoints so the loader need not normalize or recompute anything.
                    content << "    + [" << uv.x << ", " << uv.y << "]\n";
                }
            }
        }
        else if (line.starts_with("+ normals:") && currentFace) {
            for (size_t i = 0; i < currentFace->normals.size(); ++i) {
                if (!std::getline(source, line)) {
                    throw std::runtime_error("Truncated normals section");
                }
                content << line << '\n';
            }
            appendBounds();
        }
    }
    std::ofstream destination(output);
    if (!destination || !(destination << content.str())) {
        throw std::runtime_error("Cannot write output IBrep " + output.string());
    }
    destination.close();
    if (!destination) {
        throw std::runtime_error("Cannot finish output IBrep " + output.string());
    }
    std::cerr << std::setprecision(17) << "UV clamp: vertices=" << clampedVertices << " max_u=" << maxClampU
              << " max_v=" << maxClampV << '\n';
}
