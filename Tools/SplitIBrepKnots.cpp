// Offline, coverage-preserving subdivision along knot lines.
#include "App/BrepLoader.h"
#include "SecondDerivativeBounds.h"
#include <GGM/Algorithm/Subdivide/BsplineBezierExtraction.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using Polygon = std::vector<double2>;
using Triangle = std::array<double2, 3>;
static long double maxAreaError = 0, maxRelativeAreaError = 0;
static size_t unsplittableRetained = 0;
static long double area(double2 a, double2 b, double2 c) {
    return (static_cast<long double>(b.x) - a.x) * (static_cast<long double>(c.y) - a.y) -
           (static_cast<long double>(b.y) - a.y) * (static_cast<long double>(c.x) - a.x);
}
static bool equal(double2 a, double2 b) {
    return a.x == b.x && a.y == b.y;
}
static void append(Polygon& p, double2 q) {
    if (p.empty() || !equal(p.back(), q)) {
        p.push_back(q);
    }
}
static void clean(Polygon& p) {
    if (p.size() > 1 && equal(p.front(), p.back())) {
        p.pop_back();
    }
    bool changed = true;
    while (p.size() > 3 && changed) {
        changed = false;
        for (size_t i = 0; i < p.size(); ++i) {
            auto a = p[(i + p.size() - 1) % p.size()], b = p[i], c = p[(i + 1) % p.size()];
            if (area(a, b, c) == 0 && b.x >= std::min(a.x, c.x) && b.x <= std::max(a.x, c.x) &&
                b.y >= std::min(a.y, c.y) && b.y <= std::max(a.y, c.y)) {
                p.erase(p.begin() + i);
                changed = true;
                break;
            }
        }
    }
}
static std::vector<Polygon> split(std::vector<Polygon> polygons, int axis, double knot) {
    std::vector<Polygon> next;
    auto coordinate = [axis](double2 p) { return axis == 0 ? p.x : p.y; };
    for (auto& p : polygons) {
        auto limits =
            std::minmax_element(p.begin(), p.end(), [&](auto a, auto b) { return coordinate(a) < coordinate(b); });
        if (!(coordinate(*limits.first) < knot && coordinate(*limits.second) > knot)) {
            next.push_back(std::move(p));
            continue;
        }
        Polygon left, right;
        auto previous = p.back();
        for (auto current : p) {
            double a = coordinate(previous), b = coordinate(current);
            if ((a < knot && b > knot) || (a > knot && b < knot)) {
                long double t = (static_cast<long double>(knot) - a) / (static_cast<long double>(b) - a);
                double2 cross{
                    double(
                        static_cast<long double>(previous.x) + t * (static_cast<long double>(current.x) - previous.x)),
                    double(
                        static_cast<long double>(previous.y) + t * (static_cast<long double>(current.y) - previous.y))
                };
                if (axis == 0) {
                    cross.x = knot;
                }
                else {
                    cross.y = knot;
                }
                // The exact same stored intersection is used on both sides.
                append(left, cross);
                append(right, cross);
            }
            if (b <= knot) {
                append(left, current);
            }
            if (b >= knot) {
                append(right, current);
            }
            previous = current;
        }
        clean(left);
        clean(right);
        if (left.size() < 3 || right.size() < 3) {
            throw std::range_error("A nonzero knot split collapsed under storage precision");
        }
        next.push_back(std::move(left));
        next.push_back(std::move(right));
    }
    return next;
}
static std::vector<Triangle> children(BRepFace const& f, size_t t) {
    Triangle original{f.uvs[3 * t], f.uvs[3 * t + 1], f.uvs[3 * t + 2]};
    // Line/point domains are explicitly retained rather than dropped by an area threshold.
    if (area(original[0], original[1], original[2]) == 0) {
        return {original};
    }
    std::vector<Polygon> polygons{{original.begin(), original.end()}};
    for (int axis = 0; axis < 2; ++axis) {
        auto const& knots = axis == 0 ? f.uknots : f.vknots;
        double previous = std::numeric_limits<double>::quiet_NaN();
        for (double knot : knots) {
            if (knot != previous) {
                try {
                    polygons = split(std::move(polygons), axis, knot);
                }
                catch (std::range_error const&) {
                    ++unsplittableRetained;
                    return {original};
                }
            }
            previous = knot;
        }
    }
    std::vector<Triangle> result;
    long double childArea = 0;
    for (auto const& p : polygons) {
        for (size_t i = 1; i + 1 < p.size(); ++i) {
            long double a = area(p[0], p[i], p[i + 1]);
            if (a == 0) {
                continue; // A collinear fan edge is covered by adjacent closed triangles.
            }
            result.push_back({p[0], p[i], p[i + 1]});
            childArea += a;
        }
    }
    long double originalArea = area(original[0], original[1], original[2]);
    long double error = std::abs(childArea - originalArea);
    long double coordinateScale = 1, diameter = 0;
    for (auto p : original) {
        coordinateScale = std::max(
            {coordinateScale, std::abs(static_cast<long double>(p.x)), std::abs(static_cast<long double>(p.y))});
        diameter = std::max(
            {diameter,
             std::abs(static_cast<long double>(p.x) - original[0].x),
             std::abs(static_cast<long double>(p.y) - original[0].y)});
    }
    // Intersections are formed in long double then stored as double. The area
    // check accounts for those coordinate ULPs instead of imposing an absolute
    // minimum area that would erase narrow but nonzero regions.
    long double allowance =
        128 * std::numeric_limits<double>::epsilon() * coordinateScale * diameter * std::max(size_t(1), result.size());
    maxAreaError = std::max(maxAreaError, error);
    maxRelativeAreaError = std::max(maxRelativeAreaError, error / std::abs(originalArea));
    if (result.empty() || error > allowance) {
        throw std::runtime_error("Knot subdivision failed its signed-area coverage check");
    }
    return result;
}

struct HPoint {
    long double x, y, z, w;
};
using Net = std::vector<HPoint>;
static Net derivative(Net const& source, int p, int q, bool u, long double width) {
    int n = u ? p : q, dp = u ? p - 1 : p, dq = u ? q : q - 1;
    Net result(size_t(dp + 1) * (dq + 1));
    for (int i = 0; i <= dp; ++i) {
        for (int j = 0; j <= dq; ++j) {
            auto a = source[size_t(i) * (q + 1) + j];
            auto b = source[size_t(i + (u ? 1 : 0)) * (q + 1) + j + (u ? 0 : 1)];
            long double factor = n / width;
            result[size_t(i) * (dq + 1) + j] = {
                (b.x - a.x) * factor, (b.y - a.y) * factor, (b.z - a.z) * factor, (b.w - a.w) * factor
            };
        }
    }
    return result;
}
static HPoint point(Net const& net, int p, int q, long double u, long double v) {
    std::vector<HPoint> rows(p + 1), work(q + 1);
    auto blend = [](HPoint a, HPoint b, long double t) {
        return HPoint{a.x + t * (b.x - a.x), a.y + t * (b.y - a.y), a.z + t * (b.z - a.z), a.w + t * (b.w - a.w)};
    };
    for (int i = 0; i <= p; ++i) {
        for (int j = 0; j <= q; ++j) {
            work[j] = net[size_t(i) * (q + 1) + j];
        }
        for (int level = q; level > 0; --level) {
            for (int j = 0; j < level; ++j) {
                work[j] = blend(work[j], work[j + 1], v);
            }
        }
        rows[i] = work[0];
    }
    for (int level = p; level > 0; --level) {
        for (int i = 0; i < level; ++i) {
            rows[i] = blend(rows[i], rows[i + 1], u);
        }
    }
    return rows[0];
}
struct Patch {
    int p, q;
    long double u0, v0, du, dv;
    Net h, hu, hv;
    Patch(Net controls, int pu, int pv, long double ua, long double ub, long double va, long double vb)
        : p(pu)
        , q(pv)
        , u0(ua)
        , v0(va)
        , du(ub - ua)
        , dv(vb - va)
        , h(std::move(controls))
        , hu(derivative(h, p, q, true, du))
        , hv(derivative(h, p, q, false, dv)) {}
    std::pair<float3, float3> evaluate(double2 uv) const {
        long double u = (static_cast<long double>(uv.x) - u0) / du, v = (static_cast<long double>(uv.y) - v0) / dv;
        auto a = point(h, p, q, u, v), b = point(hu, p - 1, q, u, v), c = point(hv, p, q - 1, u, v);
        long double x = a.x / a.w, y = a.y / a.w, z = a.z / a.w;
        long double ux = (b.x - b.w * x) / a.w, uy = (b.y - b.w * y) / a.w, uz = (b.z - b.w * z) / a.w;
        long double vx = (c.x - c.w * x) / a.w, vy = (c.y - c.w * y) / a.w, vz = (c.z - c.w * z) / a.w;
        long double nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
        long double length = std::sqrt(nx * nx + ny * ny + nz * nz);
        if (length > 0) {
            nx /= length;
            ny /= length;
            nz /= length;
        }
        else {
            nx = ny = nz = 0;
        }
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
            throw std::runtime_error("Nonfinite surface vertex");
        }
        return {{float(x), float(y), float(z)}, {float(nx), float(ny), float(nz)}};
    }
};
struct Evaluator {
    BRepFace const& f;
    int nu, nv;
    std::vector<std::unique_ptr<Patch>> patches;
    explicit Evaluator(BRepFace const& face)
        : f(face)
        , nu(f.uknots.size() - f.uDegree - 1)
        , nv(f.vknots.size() - f.vDegree - 1)
        , patches(size_t(nu) * nv) {
        std::vector<long double> ku(f.uknots.begin(), f.uknots.end()), kv(f.vknots.begin(), f.vknots.end());
        Net source(f.ctrlpts.size());
        for (size_t i = 0; i < source.size(); ++i) {
            auto p = f.ctrlpts[i];
            long double w = f.weights[i];
            source[i] = {w * p.x, w * p.y, w * p.z, w};
        }
        std::vector<long double> eu((f.uDegree + 1) * (f.uDegree + 1)), ev((f.vDegree + 1) * (f.vDegree + 1));
        for (int u = f.uDegree; u < nu; ++u) {
            for (int v = f.vDegree; v < nv; ++v) {
                if (ku[u + 1] <= ku[u] || kv[v + 1] <= kv[v]) {
                    continue;
                }
                Net controls((f.uDegree + 1) * (f.vDegree + 1));
                ggm::extractBezierPatch(
                    source.data(),
                    nv,
                    ku.data(),
                    f.uDegree,
                    u,
                    kv.data(),
                    f.vDegree,
                    v,
                    eu.data(),
                    ev.data(),
                    controls.data());
                patches[size_t(u) * nv + v] = std::make_unique<Patch>(
                    std::move(controls), f.uDegree, f.vDegree, ku[u], ku[u + 1], kv[v], kv[v + 1]);
            }
        }
    }
    std::pair<float3, float3> evaluate(double2 uv) const {
        auto span = [](auto const& k, int degree, int count, double x) {
            if (x >= k[count]) {
                return count - 1;
            }
            return std::max(
                degree, int(std::upper_bound(k.begin() + degree, k.begin() + count + 1, x) - k.begin()) - 1);
        };
        int u = span(f.uknots, f.uDegree, nu, uv.x), v = span(f.vknots, f.vDegree, nv, uv.y);
        return patches[size_t(u) * nv + v]->evaluate(uv);
    }
};

static void vector(std::ostream& out, char const* field, float3 p) {
    out << "        + " << field << ": [" << p.x << ", " << p.y << ", " << p.z << "]\n";
}
static void boxes(std::ostream& out, BRepFace const& f) {
    out << "+ obbs: # Number of OBBs should match number of triangles (" << f.bvs.size() << ")\n";
    for (auto const& b : f.bvs) {
        out << "    + obb\n";
        vector(out, "origin", b.center);
        vector(out, "xAxis", b.axes[0]);
        vector(out, "yAxis", b.axes[1]);
        vector(out, "zAxis", b.axes[2]);
        vector(out, "halfExtent", b.halfExtents);
    }
}
static void write(
    std::string const& input,
    std::string const& output,
    std::vector<BRepFace> const& fs,
    std::vector<size_t> const& oldCounts) {
    std::ifstream in(input, std::ios::binary);
    std::ofstream out(output, std::ios::binary);
    out << std::setprecision(17);
    if (!in || !out) {
        throw std::runtime_error("Cannot open knot-split input/output");
    }
    std::string line;
    BRepFace const* f = nullptr;
    size_t oldCount = 0;
    auto skip = [&](size_t n) {
        for (size_t i = 0; i < n; ++i) {
            if (!std::getline(in, line)) {
                throw std::runtime_error("Truncated input section");
            }
        }
    };
    while (std::getline(in, line)) {
        if (line.starts_with("+ tag:")) {
            size_t tag = std::stoul(line.substr(6));
            f = &fs.at(tag);
            oldCount = oldCounts.at(tag);
        }
        if (f && line.starts_with("+ uvCnt:")) {
            out << "+ uvCnt: " << f->uvs.size() << " # Knot-cell subdivision\n";
        }
        else if (f && line.starts_with("+ uvs:")) {
            out << "+ uvs:\n";
            skip(3 * oldCount);
            for (auto p : f->uvs) {
                out << "    + [" << p.x << ", " << p.y << "]\n";
            }
        }
        else if (f && line.starts_with("+ obbs:")) {
            while (std::getline(in, line) && !line.starts_with("+ Points:")) {
            }
            if (!in) {
                throw std::runtime_error("Missing Points after OBB section");
            }
            boxes(out, *f);
            out << "+ Points: # " << f->positions.size() << " points\n";
            skip(3 * oldCount);
            for (auto p : f->positions) {
                out << "    + [" << p.x << ", " << p.y << ", " << p.z << "]\n";
            }
        }
        else if (f && line.starts_with("+ Points:")) {
            boxes(out, *f);
            out << "+ Points: # " << f->positions.size() << " points\n";
            skip(3 * oldCount);
            for (auto p : f->positions) {
                out << "    + [" << p.x << ", " << p.y << ", " << p.z << "]\n";
            }
        }
        else if (f && line.starts_with("+ normals:")) {
            out << "+ normals: # " << f->normals.size() << " normals\n";
            skip(3 * oldCount);
            for (auto p : f->normals) {
                out << "    + [" << p.x << ", " << p.y << ", " << p.z << "]\n";
            }
        }
        else if (f && line.starts_with("+ secondDerivativeBounds:")) {
            out << "+ secondDerivativeBounds: " << f->secondDerivativeBounds.size()
                << " # Knot-local GGM v2, extended precision\n";
            skip(oldCount);
            for (auto b : f->secondDerivativeBounds) {
                out << "    + [" << b.x << ", " << b.y << ", " << b.z << "]\n";
            }
        }
        else {
            out << line << '\n';
        }
    }
    out.close();
    if (!in.eof() || !out) {
        throw std::runtime_error("Knot-split output failed");
    }
}

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--self-test") {
            BRepFace f{};
            f.uknots = {0, 0, .5, 1, 1};
            f.vknots = f.uknots;
            for (auto t : std::vector<Triangle>{
                     {double2{0, 0}, double2{1, 0}, double2{0, 1}},
                     {double2{0, 1}, double2{1, 0}, double2{0, 0}},
                     {double2{.5, 0}, double2{.5, 1}, double2{.5, .5}},
                     {double2{.5, .5}, double2{.5, .5}, double2{.5, .5}}
                 }) {
                f.uvs.assign(t.begin(), t.end());
                auto parts = children(f, 0);
                for (int i = 0; i <= 16; ++i) {
                    for (int j = 0; i + j <= 16; ++j) {
                        double r = double(i) / 16, s = double(j) / 16;
                        double2 p{
                            t[0].x + r * (t[1].x - t[0].x) + s * (t[2].x - t[0].x),
                            t[0].y + r * (t[1].y - t[0].y) + s * (t[2].y - t[0].y)
                        };
                        bool covered = false;
                        for (auto c : parts) {
                            long double a = area(c[0], c[1], c[2]);
                            if (a == 0) {
                                covered =
                                    covered || (p.x >= std::min({c[0].x, c[1].x, c[2].x}) &&
                                                p.x <= std::max({c[0].x, c[1].x, c[2].x}) &&
                                                p.y >= std::min({c[0].y, c[1].y, c[2].y}) &&
                                                p.y <= std::max({c[0].y, c[1].y, c[2].y}) && area(c[0], c[1], p) == 0);
                            }
                            else {
                                long double sign = a > 0 ? 1 : -1;
                                covered = covered || (sign * area(c[0], c[1], p) >= -1e-18L &&
                                                      sign * area(c[1], c[2], p) >= -1e-18L &&
                                                      sign * area(c[2], c[0], p) >= -1e-18L);
                            }
                        }
                        if (!covered) {
                            throw std::runtime_error("Subdivision left a sampled domain hole");
                        }
                    }
                }
            }
            f.uknots = {0, 0, 1, 2, 2};
            f.vknots = {0, 0, .5, 1, 1};
            f.uvs = {{1, 0}, {std::nextafter(1.0, 2.0), 0}, {1, 1}};
            auto narrow = children(f, 0);
            if (narrow.empty()) {
                throw std::runtime_error("A nonzero ULP-width triangle was discarded");
            }
            std::cout << "Knot subdivision coverage, winding, segment, point and ULP-width checks passed\n";
            return 0;
        }
        bool countOnly = argc == 3 && std::string(argv[1]) == "--count";
        if (argc != 3) {
            throw std::runtime_error("Usage: splitIBrepKnots <input.ibrep2> <output.ibrep2> | --count <input.ibrep2>");
        }
        std::string input = argv[countOnly ? 2 : 1];
        if (!countOnly && (std::filesystem::path(argv[2]).extension() != ".ibrep2" ||
                           std::filesystem::absolute(input).lexically_normal() ==
                               std::filesystem::absolute(argv[2]).lexically_normal())) {
            throw std::runtime_error("Use a separate .ibrep2 output path");
        }
        auto fs = loadBrepModel(input);
        std::vector<size_t> oldCounts(fs.size());
        size_t oldTotal = 0, newTotal = 0, splitParents = 0, degenerate = 0, maxChildren = 0;
        double maxObbExcess = -INFINITY;
        for (auto& f : fs) {
            size_t count = f.uvs.size() / 3;
            oldCounts.at(f.tag) = count;
            oldTotal += count;
            if (f.bvs.size() != count) {
                throw std::runtime_error("Every input triangle must have an OBB");
            }
            BRepFace next = f;
            next.uvs.clear();
            next.positions.clear();
            next.normals.clear();
            next.bvs.clear();
            std::unique_ptr<Evaluator> evaluator;
            if (!countOnly) {
                evaluator = std::make_unique<Evaluator>(f);
            }
            for (size_t t = 0; t < count; ++t) {
                auto parts = children(f, t);
                newTotal += parts.size();
                maxChildren = std::max(maxChildren, parts.size());
                splitParents += parts.size() > 1;
                if (area(f.uvs[3 * t], f.uvs[3 * t + 1], f.uvs[3 * t + 2]) == 0) {
                    ++degenerate;
                }
                if (countOnly) {
                    continue;
                }
                for (auto const& part : parts) {
                    next.bvs.push_back(f.bvs[t]);
                    for (auto uv : part) {
                        auto [p, n] = evaluator->evaluate(uv);
                        next.uvs.push_back(uv);
                        next.positions.push_back(p);
                        next.normals.push_back(n);
                        auto const& b = f.bvs[t];
                        double d[]{double(p.x) - b.center.x, double(p.y) - b.center.y, double(p.z) - b.center.z};
                        double e[]{b.halfExtents.x, b.halfExtents.y, b.halfExtents.z};
                        for (int k = 0; k < 3; ++k) {
                            auto a = b.axes[k];
                            double excess = std::abs(d[0] * a.x + d[1] * a.y + d[2] * a.z) - e[k];
                            maxObbExcess = std::max(maxObbExcess, excess);
                        }
                    }
                }
            }
            if (!countOnly) {
                if (maxObbExcess > 0) {
                    throw std::runtime_error("A recomputed surface vertex lies outside its inherited OBB");
                }
                next.secondDerivativeBounds = computeSecondDerivativeBounds(next);
                f = std::move(next);
                if ((f.tag + 1) % 100 == 0 || f.tag + 1 == fs.size()) {
                    std::cerr << "Split and bounded faces " << f.tag + 1 << '/' << fs.size()
                              << " triangles=" << newTotal << '\n';
                }
            }
        }
        if (!countOnly) {
            write(input, argv[2], fs, oldCounts);
        }
        std::cout << std::setprecision(17) << "{\"old_triangles\":" << oldTotal << ",\"new_triangles\":" << newTotal
                  << ",\"split_parents\":" << splitParents << ",\"degenerate_originals_retained\":" << degenerate
                  << ",\"unrepresentable_splits_retained\":" << unsplittableRetained
                  << ",\"max_children\":" << maxChildren << ",\"max_signed_area_error\":" << maxAreaError
                  << ",\"max_relative_signed_area_error\":" << maxRelativeAreaError;
        if (!countOnly) {
            std::cout << ",\"max_vertex_obb_excess\":" << maxObbExcess;
        }
        std::cout << "}\n";
    }
    catch (std::exception const& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
