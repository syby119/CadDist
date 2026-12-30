#pragma once

#include "Type.h"

#include <memory>

struct BRepFace;

struct NurbsSurfaceDeleter {
    void operator()(NurbsSurface* surface) const noexcept {
        NurbsSurface::destroy(surface);
    }
};

using OwnedNurbsSurface = std::unique_ptr<NurbsSurface, NurbsSurfaceDeleter>;

// Validate the file dimensions and convert the face to the query precision.
NurbsSurface* createNurbsSurface(BRepFace const& face);

// Creates a GPU surface in the selected precision. In float mode, construct
// the power-basis cache in double on the host before rounding it to float.
// This avoids cancellation while forming coefficients; GPU storage, point
// evaluation and derivatives still use Scalar. Release with NurbsSurface::destroy.
NurbsSurface* createNurbsSurface(
    Scalar3 const* controlPoints,
    uint32_t uCount,
    uint32_t vCount,
    Scalar const* weights,
    Scalar const* uKnots,
    uint32_t uKnotCount,
    Scalar const* vKnots,
    uint32_t vKnotCount);
