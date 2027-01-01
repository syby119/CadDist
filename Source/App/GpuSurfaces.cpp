#include "App/GpuPatches.h"
#include "App/CadUntrimModel.h"
#include "Type.h"

#include <GGM/Common/DeviceGeometry.h>
#include <GGM/Surface/BezierSurface.h>
#include <GGM/Surface/BsplineSurface.h>
#include <GGM/Surface/Cone.h>
#include <GGM/Surface/Cylinder.h>
#include <GGM/Surface/Plane.h>
#include <GGM/Surface/RationalBezierSurface.h>
#include <GGM/Surface/RationalBsplineSurface.h>
#include <GGM/Surface/Sphere.h>
#include <GGM/Surface/Torus.h>

#include <algorithm>
#include <stdexcept>

namespace {
using namespace caduntrim;

// Bake the face placement into the frame or poles once. Translation only applies to points.
double3 transform(Face const& face, Point const& p, double w) {
    auto const& m = face.placement;
    auto row = [&](int i) { return m[i] * p[0] + m[i + 1] * p[1] + m[i + 2] * p[2] + m[i + 3] * w; };
    return {row(0), row(4), row(8)};
}

std::vector<double> expandKnots(SplineAxis const& axis) {
    std::vector<double> knots;
    for (auto const& knot : axis.knots) {
        knots.insert(knots.end(), knot.multiplicity, knot.value);
    }
    if (!axis.periodic) {
        return knots;
    }

    // Extend the independent OCCT period on both sides of the seam.
    auto seam = axis.knots.front().multiplicity;
    auto pad = axis.degree + 1 - seam;
    if (pad > axis.poleCount) {
        throw std::invalid_argument("Invalid periodic spline seam");
    }
    double period = knots.back() - knots.front();
    std::vector<double> extended;
    extended.reserve(knots.size() + 2 * pad);
    for (uint32_t i = axis.poleCount - pad; i < axis.poleCount; ++i) {
        extended.push_back(knots[i] - period);
    }
    extended.insert(extended.end(), knots.begin(), knots.end());
    for (uint32_t i = 0; i < pad; ++i) {
        extended.push_back(knots[seam + i] + period);
    }
    return extended;
}

uint64_t uploadSpline(Face const& face, Geometry const& geometry, auto const& upload) {
    auto const& net = std::get<ControlNet>(geometry.data);
    bool rational = std::any_of(net.poles.begin(), net.poles.end(), [](auto const& p) { return p.weight != 1; });
    auto u = expandKnots(net.u);
    auto v = expandKnots(net.v);
    auto nu = u.empty() ? net.u.poleCount : static_cast<uint32_t>(u.size() - net.u.degree - 1);
    auto nv = v.empty() ? net.v.poleCount : static_cast<uint32_t>(v.size() - net.v.degree - 1);

    // CadUntrim stores U first, GGM stores V first. Repeat the leading poles across periodic seams.
    std::vector<double3> points(size_t(nu) * nv);
    std::vector<double> weights(rational ? points.size() : 0);
    for (uint32_t i = 0; i < nu; ++i) {
        for (uint32_t j = 0; j < nv; ++j) {
            auto const& pole = net.poles.at(size_t(j % net.v.poleCount) * net.u.poleCount + i % net.u.poleCount);
            size_t index = size_t(i) * nv + j;
            points[index] = transform(face, pole.position, 1);
            if (rational) {
                weights[index] = pole.weight;
            }
        }
    }
    if (geometry.kind == Kind::BezierSurface) {
        if (rational) {
            using Surface = ggm::TRationalBezierSurface<Double4, double3>;
            return upload(Surface{points.data(), weights.data(), net.u.degree, net.v.degree});
        }
        using Surface = ggm::TBezierSurface<double3>;
        return upload(Surface{points.data(), net.u.degree, net.v.degree});
    }
    if (rational) {
        using Surface = ggm::TRationalBsplineSurface<Double4, double3>;
        return upload(Surface{points.data(), weights.data(), u.data(), v.data(), nu, nv, net.u.degree, net.v.degree});
    }
    using Surface = ggm::TBsplineSurface<double3>;
    return upload(Surface{points.data(), u.data(), v.data(), nu, nv, net.u.degree, net.v.degree});
}

uint64_t uploadSurface(Face const& face, Geometry const& geometry, auto const& upload) {
    if (geometry.kind == Kind::BezierSurface || geometry.kind == Kind::BSplineSurface) {
        return uploadSpline(face, geometry, upload);
    }
    auto const& s = std::get<AnalyticSurface>(geometry.data);
    ggm::TCoordinateSystem<double3> frame{
        transform(face, s.origin, 1),
        transform(face, s.xAxis, 0),
        transform(face, s.yAxis, 0),
        transform(face, s.zAxis, 0)
    };
    switch (geometry.kind) {
    case Kind::Plane:
        return upload(ggm::TPlane<double3>{frame});
    case Kind::Cylinder:
        return upload(ggm::TCylinder<double3>{frame, s.a});
    case Kind::Cone:
        return upload(ggm::TCone<double3>{frame, s.a, s.b});
    case Kind::Sphere:
        return upload(ggm::TSphere<double3>{frame, s.a});
    case Kind::Torus:
        return upload(ggm::TTorus<double3>{frame, s.b, s.a});
    default:
        throw std::invalid_argument("Invalid patch support surface");
    }
}
} // namespace

std::vector<uint64_t> GpuPatches::uploadSurfaces(CadUntrimModel const& model) {
    auto upload = [this]<class T>(T const& surface) {
        auto device = surface.toDevice();
        if (!device) {
            throw std::runtime_error("Failed to upload GGM surface");
        }
        auto tagged = packSurface(device.get());
        m_surfaces.push_back(
            OwnedSurface{device.release(), [](void* p) { ggm::DeviceDeleter<T>{}(static_cast<T*>(p)); }});
        return tagged;
    };

    m_surfaces.reserve(model.faces.size());
    std::vector<uint64_t> surfaces;
    surfaces.reserve(model.faces.size());
    for (auto const& face : model.faces) {
        surfaces.push_back(uploadSurface(face, model.geometry.at(face.surface), upload));
    }
    return surfaces;
}
