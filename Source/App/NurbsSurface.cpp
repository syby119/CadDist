#include "NurbsSurface.h"
#include "Gpu/Utility.h"
#include "Gpu/Buffer/Buffer.h"

#include <vector>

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
        std::vector<double4> points(size_t(uCount) * vCount);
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
        auto coefficients = gpu::Buffer<double4>::adopt(
            ggm::calcBsplineCoefficientMatrices(
                points.data(), uCount, vCount, ku.data(), uKnotCount, kv.data(), vKnotCount),
            count);
        if (!coefficients) {
            throw std::runtime_error("Cannot construct NURBS coefficient cache");
        }
        std::vector<double4> hostCoefficients(count);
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
