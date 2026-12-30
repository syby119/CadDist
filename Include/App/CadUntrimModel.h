#pragma once

#include <array>
#include <cstdint>
#include <variant>
#include <vector>

namespace caduntrim {

using UV = std::array<double, 2>;
using Point = std::array<double, 3>;

// CADUTPCH v1 geometry tags. Curves and surfaces share one index space.
enum class Kind : uint32_t {
    Line = 1,
    Circle,
    Ellipse,
    Parabola,
    Hyperbola,
    BezierCurve,
    BSplineCurve,
    Plane = 11,
    Cylinder,
    Cone,
    Sphere,
    Torus,
    BezierSurface,
    BSplineSurface
};

struct AnalyticCurve {
    UV origin, xAxis, yAxis; // xAxis is the direction for a line.
    double a, b;             // Radius, focal length, or the two semi-axes.
};

struct AnalyticSurface {
    Point origin, xAxis, yAxis, zAxis;
    double a, b; // Radius, (reference radius, semi-angle), or (major radius, minor radius).
};

struct Knot {
    double value;
    uint32_t multiplicity;
};

struct SplineAxis {
    uint32_t degree, poleCount;
    bool periodic;
    std::vector<Knot> knots; // Distinct values. Empty for Bezier and unused axes.
};

struct Pole {
    Point position; // Euclidean, with z = 0 for pcurves.
    double weight;
};

struct ControlNet {
    SplineAxis u, v;
    std::vector<Pole> poles; // Index = vIndex * u.poleCount + uIndex.
};

struct Geometry {
    Kind kind;
    std::variant<AnalyticCurve, AnalyticSurface, ControlNet> data;
};

struct Face {
    uint32_t surface;
    std::array<double, 12> placement; // Row-major 3x4, applied after surface evaluation.
};

// File records preserve the directed boundary curves and the original double
// coefficients. Their indices are resolved when building the GPU patches.
struct Side {
    uint32_t curve;
    double start, end;
};

using BernsteinRow = std::array<double, 6>; // X, Y, W, Dx, Dy, Dw

struct BernsteinRange {
    uint32_t start, count; // Offset and length in rows.
};

struct CPatchRecord {
    uint32_t face;
    bool reversed;
    BernsteinRange coefficients;
    Side first, second;
};

struct HPatchRecord {
    uint32_t face;
    bool reversed;
    BernsteinRange coefficients;
    UV apex;
    Side boundary;
};

struct TPatchRecord {
    uint32_t face;
    bool reversed;
    std::array<UV, 3> vertices; // P, A, B in forward order.
};

} // namespace caduntrim

struct CadUntrimModel {
    std::vector<caduntrim::Face> faces;
    std::vector<caduntrim::Geometry> geometry;
    std::vector<caduntrim::CPatchRecord> cPatches;
    std::vector<caduntrim::HPatchRecord> hPatches;
    std::vector<caduntrim::TPatchRecord> tPatches;
    std::vector<caduntrim::BernsteinRow> coefficients;
};
