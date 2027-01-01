#include "NurbsSurface.h"
#include "App/BrepFace.h"

#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

std::pair<uint32_t, uint32_t> BRepFace::getControlPointCounts() const {
    auto count = [this](std::vector<double> const& knots, uint32_t degree) {
        if (knots.size() <= size_t(degree) + 1 || knots.size() > std::numeric_limits<uint32_t>::max()) {
            throw std::runtime_error("Invalid knot counts for face " + std::to_string(tag));
        }
        return static_cast<uint32_t>(knots.size()) - degree - 1;
    };
    uint32_t uCount = count(uknots, uDegree);
    uint32_t vCount = count(vknots, vDegree);
    if (ctrlpts.size() != size_t(uCount) * vCount || ctrlpts.size() > std::numeric_limits<uint32_t>::max() ||
        weights.size() != ctrlpts.size()) {
        throw std::runtime_error("Invalid control point or weight counts for face " + std::to_string(tag));
    }
    return {uCount, vCount};
}

NurbsSurface makeNurbsSurface(BRepFace const& face) {
    auto [uCount, vCount] = face.getControlPointCounts();
    // GGM copies the arrays and computes the power coefficients in the query precision.
#if CADDIST_USE_DOUBLE
    auto const& points = face.ctrlpts;
    auto const& weights = face.weights;
    auto const& uKnots = face.uknots;
    auto const& vKnots = face.vknots;
#else
    std::vector<Scalar3> points;
    points.reserve(face.ctrlpts.size());
    for (auto p : face.ctrlpts) {
        points.push_back({Scalar(p.x), Scalar(p.y), Scalar(p.z)});
    }
    auto toScalars = [](std::vector<double> const& values) {
        std::vector<Scalar> result;
        result.reserve(values.size());
        for (double value : values) {
            result.push_back(static_cast<Scalar>(value));
        }
        return result;
    };
    auto weights = toScalars(face.weights);
    auto uKnots = toScalars(face.uknots);
    auto vKnots = toScalars(face.vknots);
#endif
    return {points.data(), weights.data(), uKnots.data(), vKnots.data(), uCount, vCount, face.uDegree, face.vDegree};
}
