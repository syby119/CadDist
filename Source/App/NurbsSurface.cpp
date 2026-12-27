#include "NurbsSurface.h"
#include "App/BrepFace.h"
#include "Gpu/Utility.h"
#include "Gpu/Buffer/Buffer.h"

#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

NurbsSurface* createNurbsSurface(BRepFace const& face) {
    auto knotCount = [&](std::vector<double> const& knots, uint32_t degree) {
        if (knots.size() <= size_t(degree) + 1 || knots.size() > std::numeric_limits<uint32_t>::max()) {
            throw std::runtime_error("Invalid knot counts for face " + std::to_string(face.tag));
        }
        return static_cast<uint32_t>(knots.size());
    };
    uint32_t uKnotCount = knotCount(face.uknots, face.uDegree);
    uint32_t vKnotCount = knotCount(face.vknots, face.vDegree);
    uint32_t uCount = uKnotCount - face.uDegree - 1;
    uint32_t vCount = vKnotCount - face.vDegree - 1;
    if (face.ctrlpts.size() != size_t(uCount) * vCount || face.weights.size() != face.ctrlpts.size()) {
        throw std::runtime_error("Invalid control point or weight counts for face " + std::to_string(face.tag));
    }

    // IBrep stores doubles. Only float queries need rounded upload buffers.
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
    return createNurbsSurface(
        points.data(), uCount, vCount, weights.data(), uKnots.data(), uKnotCount, vKnots.data(), vKnotCount);
}

NurbsSurface* createNurbsSurface(
    Scalar3 const* controlPoints,
    uint32_t uCount,
    uint32_t vCount,
    Scalar const* weights,
    Scalar const* uKnots,
    uint32_t uKnotCount,
    Scalar const* vKnots,
    uint32_t vKnotCount) {
    auto* surface =
        NurbsSurface::create(controlPoints, uCount, vCount, weights, uKnots, uKnotCount, vKnots, vKnotCount);
#if !CADDIST_USE_DOUBLE
    if (!surface) {
        return nullptr;
    }
    try {
        std::vector<Double4> points(size_t(uCount) * vCount);
        for (size_t i = 0; i < points.size(); ++i) {
            // Match the selected-precision homogeneous control points exactly.
            Scalar w = weights[i];
            points[i] = {
                double(w * controlPoints[i].x),
                double(w * controlPoints[i].y),
                double(w * controlPoints[i].z),
                double(w)
            };
        }
        std::vector<double> ku(uKnots, uKnots + uKnotCount);
        std::vector<double> kv(vKnots, vKnots + vKnotCount);
        size_t pu = uKnotCount - uCount - 1;
        size_t pv = vKnotCount - vCount - 1;
        size_t count = (pu + 1) * (pv + 1) * (uCount - pu) * (vCount - pv);
        auto coefficients = gpu::Buffer<Double4>::adopt(
            ggm::calcBsplineCoefficientMatrices(
                points.data(), uCount, vCount, ku.data(), uKnotCount, kv.data(), vKnotCount),
            count);
        if (!coefficients) {
            throw std::runtime_error("Cannot construct NURBS coefficient cache");
        }
        std::vector<Double4> hostCoefficients(count);
        std::vector<Scalar4> selected(count);
        coefficients.copyToHost(hostCoefficients.data());
        for (size_t i = 0; i < count; ++i) {
            auto c = hostCoefficients[i];
            selected[i] = {Scalar(c.x), Scalar(c.y), Scalar(c.z), Scalar(c.w)};
        }
        NurbsSurface host;
        CHECK_CUDA(cudaMemcpy(&host, surface, sizeof(host), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(host.coefs, selected.data(), count * sizeof(Scalar4), cudaMemcpyHostToDevice));
    }
    catch (...) {
        NurbsSurface::destroy(surface);
        throw;
    }
#endif
    return surface;
}
