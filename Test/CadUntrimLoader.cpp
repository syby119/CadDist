#include "App/CadUntrimLoader.h"

#include <algorithm>
#include <bit>
#include <fstream>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>

namespace {

using Sections = std::array<std::string, 9>;
enum Section { Faces, GeometryIndex, Q, R, C, H, T, Rows, Payload };

void require(bool condition, char const* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

// Encode the wire format independently of the loader and native struct layout.
std::string scalar(auto value) {
    auto bytes = std::bit_cast<std::array<char, sizeof(value)>>(value);
    if constexpr (std::endian::native == std::endian::big) {
        std::reverse(bytes.begin(), bytes.end());
    }
    return {bytes.data(), bytes.size()};
}

template <class Number>
std::string pack(std::initializer_list<Number> values) {
    std::string bytes;
    for (Number value : values) {
        bytes += scalar(value);
    }
    return bytes;
}

std::string archive(Sections const& sections) {
    constexpr uint64_t strides[]{104, 16, 48, 40, 56, 56, 56, 48, 1};
    std::string bytes = "CADUTPCH" + pack<uint32_t>({1, 9});
    uint64_t offset = 160;
    for (size_t i = 0; i < sections.size(); ++i) {
        require(sections[i].size() % strides[i] == 0, "Invalid fixture record size");
        bytes += scalar(offset) + scalar(sections[i].size() / strides[i]);
        offset += sections[i].size();
    }
    for (auto const& section : sections) {
        bytes += section;
    }
    return bytes;
}

Sections fixture() {
    Sections s;
    auto geometry = [&](uint32_t kind, std::string const& data, uint32_t flags = 0) {
        s[GeometryIndex] += pack<uint32_t>({kind, flags}) + scalar(uint64_t(s[Payload].size()));
        s[Payload] += data;
    };
    // Rational quadratic/linear surface. U varies fastest within each V row.
    auto net = pack<uint32_t>({2, 1, 4, 2, 3, 2});
    auto knot = [](double x, uint32_t m) { return scalar(x) + pack<uint32_t>({m, 0}); };
    net += knot(0, 3) + knot(0.25, 1) + knot(1, 3);
    net += knot(0, 2) + knot(1, 2);
    for (double v : {0.0, 1.0}) {
        for (double u : {0.0, 1.0, 2.0, 3.0}) {
            net += pack<double>({u, v, u * v, 1 + u / 8});
        }
    }
    geometry(17, net);
    geometry(1, pack<double>({0, 0, 1, 0}));
    geometry(2, pack<double>({1, 2, 0, 1, -1, 0, 0.5}));
    auto curve = pack<uint32_t>({2, 0, 4, 1, 3, 0});
    curve += knot(0, 2) + knot(0.5, 2) + knot(1, 2);
    curve += pack<double>({0, 0, 1, 1, 0, 0.75, 1, 1, 1, 0, 1, 0.75});
    geometry(7, curve, 1);
    geometry(12, pack<double>({1, 2, 3, 1, 0, 0, 0, 1, 0, 0, 0, 1, 4.5}));

    auto identity = pack<double>({1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0});
    s[Faces] = pack<uint32_t>({0, 0}) + identity;
    s[Faces] += pack<uint32_t>({0, 0}) + pack<double>({0, -1, 0, 5, 1, 0, 0, -4, 0, 0, 1, 3});
    s[Faces] += pack<uint32_t>({4, 0}) + identity;
    s[C] = pack<uint32_t>({0, 1, 0, 2, 1, 2}) + pack<double>({0, 1, 2, -0.75});
    s[H] = pack<uint32_t>({1, 0, 2, 2, 3, 0}) + pack<double>({0.25, 0.5, 0.875, -0.125});
    s[T] = pack<uint32_t>({2, 1}) + pack<double>({0, 0, 0.5, 0, 0, 1});
    s[Rows] = pack<double>({0, 0, 1, -1, 1, 0, 1, 0, 1, -0.75, 0.5, 0.12500000001});
    s[Rows] += pack<double>({0.25, 0.5, 1, 0.75, -0.5, 0, 0, 1, 1, 0.125, -0.25, 0});
    return s;
}

void checkModel(CadUntrimModel const& m) {
    using namespace caduntrim;
    auto const& f = m.faces;
    require(f.size() == 3 && m.geometry.size() == 5, "Face and geometry counts");
    require(f[0].surface == 0 && f[1].surface == 0 && f[2].surface == 4, "Shared surface references");
    std::array<double, 12> placement{0, -1, 0, 5, 1, 0, 0, -4, 0, 0, 1, 3};
    require(f[1].placement == placement && f[0].placement[3] == 0, "Independent row-major placements");
    auto const& net = std::get<ControlNet>(m.geometry[0].data);
    require(
        m.geometry[0].kind == Kind::BSplineSurface && net.u.degree == 2 && net.v.degree == 1 && net.u.poleCount == 4 &&
            net.v.poleCount == 2 && !net.u.periodic && !net.v.periodic,
        "Spline axes");
    require(
        net.u.knots.size() == 3 && net.u.knots[0].multiplicity == 3 && net.u.knots[1].value == 0.25 &&
            net.u.knots[1].multiplicity == 1 && net.v.knots.size() == 2 && net.v.knots[1].multiplicity == 2,
        "Distinct knots and multiplicities");
    auto const& p = net.poles;
    require(p.size() == 8 && p[6].position == Point{2, 1, 2} && p[6].weight == 1.25, "Euclidean poles and weights");
    auto const& circle = std::get<AnalyticCurve>(m.geometry[2].data);
    auto const& curve = std::get<ControlNet>(m.geometry[3].data);
    require(
        curve.u.periodic && curve.u.poleCount == 4 && curve.v.knots.empty() &&
            curve.poles.at(1).position == Point{1, 0, 0} && curve.poles.at(1).weight == 0.75,
        "Periodic pcurve");
    auto const& cylinder = std::get<AnalyticSurface>(m.geometry[4].data);
    require(
        m.geometry[1].kind == Kind::Line && m.geometry[2].kind == Kind::Circle && circle.origin == UV{1, 2} &&
            circle.xAxis == UV{0, 1} && circle.yAxis == UV{-1, 0} && circle.a == 0.5,
        "Analytic curves");
    require(
        m.geometry[4].kind == Kind::Cylinder && cylinder.origin == Point{1, 2, 3} && cylinder.a == 4.5,
        "Analytic surface");

    require(m.cPatches.size() == 1 && m.hPatches.size() == 1 && m.tPatches.size() == 1, "Patch counts");
    auto const& c = m.cPatches[0];
    auto const& h = m.hPatches[0];
    auto const& t = m.tPatches[0];
    require(
        c.face == 0 && c.reversed && c.first.curve == 1 && c.first.start == 0 && c.first.end == 1 &&
            c.second.curve == 2 && c.second.start == 2 && c.second.end == -0.75,
        "Directed C sides");
    require(
        h.face == 1 && !h.reversed && h.apex == UV{0.25, 0.5} && h.boundary.curve == 3 && h.boundary.start == 0.875 &&
            h.boundary.end == -0.125,
        "H apex and directed boundary");
    require(t.face == 2 && t.reversed && t.vertices == std::array{UV{0, 0}, UV{0.5, 0}, UV{0, 1}}, "T vertex order");
    require(c.coefficients.start == 0 && c.coefficients.count == 2, "C coefficient range");
    require(h.coefficients.start == 2 && h.coefficients.count == 2, "H coefficient range");
    require(m.coefficients.size() == 4, "Bernstein table length");
    require(m.coefficients[1] == BernsteinRow{1, 0, 1, -0.75, 0.5, 0.12500000001}, "C coefficients");
    require(m.coefficients[3] == BernsteinRow{0, 1, 1, 0.125, -0.25, 0}, "H coefficients");
}

} // namespace

int main() {
    namespace fs = std::filesystem;
    auto path = fs::temp_directory_path() / ("caddist-" + std::to_string(std::random_device{}()) + ".cadut");
    auto write = [&](std::string const& bytes) {
        std::ofstream out;
        out.exceptions(std::ios::badbit | std::ios::failbit);
        out.open(path, std::ios::binary);
        out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        out.close();
    };
    auto reject = [&](std::string const& bytes, char const* message) {
        write(bytes);
        try {
            loadCadUntrimModel(path);
        }
        catch (std::runtime_error const&) {
            return;
        }
        throw std::runtime_error(message);
    };
    try {
        auto const original = fixture();
        auto const bytes = archive(original);
        write(bytes);
        checkModel(loadCadUntrimModel(path));
        reject(bytes.substr(0, bytes.size() - 1), "Truncated payload accepted");
        reject(bytes.substr(0, 159), "Truncated directory accepted");
        reject(std::string(bytes).replace(0, 1, "!"), "Invalid magic accepted");
        reject(std::string(bytes).replace(8, 4, scalar(uint32_t{2})), "Unsupported version accepted");
        reject(std::string(bytes).replace(16, 8, scalar(UINT64_MAX)), "Invalid section offset accepted");
        reject(std::string(bytes).replace(24, 8, scalar(UINT64_MAX)), "Overflowing section count accepted");

        auto corrupt = [&](Section section, size_t offset, auto value, char const* message) {
            auto copy = original;
            copy[section].replace(offset, sizeof(value), scalar(value));
            reject(archive(copy), message);
        };
        corrupt(GeometryIndex, 0, 99u, "Unknown geometry accepted");
        corrupt(GeometryIndex, 4, 4u, "Invalid spline flags accepted");
        corrupt(GeometryIndex, 24, UINT64_MAX, "Invalid geometry offset accepted");
        corrupt(GeometryIndex, 3 * 16 + 4, 2u, "V periodicity on a pcurve accepted");
        corrupt(Payload, 32, 2u, "Inconsistent knot multiplicities accepted");
        corrupt(Payload, 24 + 5 * 16 + 24, 0.0, "Nonpositive weight accepted");
        corrupt(Faces, 0, 1u, "Curve used as a surface");
        corrupt(C, 16, 0u, "Surface used as a curve");
        corrupt(C, 8, UINT32_MAX, "Overflowing coefficient range accepted");
        corrupt(H, 12, 0u, "Empty coefficient range accepted");
        corrupt(H, 40, -0.125, "Empty parameter interval accepted");
        corrupt(T, 0, 3u, "Invalid face accepted");
        corrupt(T, 4, 2u, "Invalid orientation accepted");
        corrupt(Rows, 16, std::numeric_limits<double>::infinity(), "Infinite coefficient accepted");
        auto quad = original;
        quad[Q] = pack<uint32_t>({0, 1, 2, 0}) + pack<double>({0, 1, 0, 1});
        reject(archive(quad), "Q patch accepted");
        quad[Q].clear();
        quad[R] = pack<uint32_t>({0, 0}) + pack<double>({0, 1, 0, 1});
        reject(archive(quad), "R patch accepted");
        fs::remove(path);
    }
    catch (std::exception const& e) {
        std::error_code ignored;
        fs::remove(path, ignored);
        std::cerr << e.what() << '\n';
        return 1;
    }
}
