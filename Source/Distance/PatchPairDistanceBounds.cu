#include "DirectedRounding.cuh"
#include "PatchPairRefinement.cuh"
#include "SurfacePatchBounds.cuh"
#include "PatchPairQueue.cuh"
#include "Gpu/Utility.h"

#include <cmath>
#include <cstdlib>
#include <limits>
#include <malloc.h>
#include <stdexcept>

static __device__ bool finite(Scalar2 p) {
    return ::isfinite(p.x) && ::isfinite(p.y);
}

static __device__ bool finite(Scalar3 p) {
    return ::isfinite(p.x) && ::isfinite(p.y) && ::isfinite(p.z);
}

static __device__ Scalar clamp01(Scalar x) {
    return ::fmax(Scalar(0.0), ::fmin(Scalar(1.0), x));
}

static __device__ bool validBary(Scalar2 p) {
    return finite(p) && p.x >= 0 && p.y >= 0 && p.x + p.y <= 1;
}

static __device__ Scalar3 weights(Scalar u, Scalar v) {
    u = clamp01(u);
    v = clamp01(v);
    Scalar sum = u + v;
    if (sum > 1) {
        u /= sum;
        v = 1 - u;
    }
    v = ::fmin(v, 1 - u);
    return {1 - u - v, u, v};
}

static __device__ Scalar3 vertexWeight(int vertex) {
    return {
        vertex == 0 ? Scalar(1.0) : Scalar(0.0),
        vertex == 1 ? Scalar(1.0) : Scalar(0.0),
        vertex == 2 ? Scalar(1.0) : Scalar(0.0)
    };
}

static __device__ Scalar3 edgeWeight(int edge, Scalar t) {
    if (edge == 0) {
        return {1 - t, t, 0};
    }
    if (edge == 1) {
        return {0, 1 - t, t};
    }
    return {t, 0, 1 - t};
}

static __device__ Scalar3 blend(Scalar3 const* points, Scalar3 w) {
    return {
        w.x * points[0].x + w.y * points[1].x + w.z * points[2].x,
        w.x * points[0].y + w.y * points[1].y + w.z * points[2].y,
        w.x * points[0].z + w.y * points[1].z + w.z * points[2].z
    };
}

static __device__ Scalar normUp(Scalar3 p) {
    Scalar sum = addRoundedUp(multiplyRoundedUp(p.x, p.x), multiplyRoundedUp(p.y, p.y));
    return sqrtRoundedUp(addRoundedUp(sum, multiplyRoundedUp(p.z, p.z)));
}

static __device__ Scalar distanceUp(Scalar3 a, Scalar3 b) {
    return normUp(
        {::fmax(::fabs(subtractRoundedDown(a.x, b.x)), ::fabs(subtractRoundedUp(a.x, b.x))),
         ::fmax(::fabs(subtractRoundedDown(a.y, b.y)), ::fabs(subtractRoundedUp(a.y, b.y))),
         ::fmax(::fabs(subtractRoundedDown(a.z, b.z)), ::fabs(subtractRoundedUp(a.z, b.z)))});
}

// Interpolate differences so that a constant homogeneous coordinate stays
// constant. Summing basis * world coordinates can move even a flat plane,
// producing incompatible chord bounds and interior witnesses.
static __device__ void
deBoorControls(Scalar4* points, Scalar const* knots, uint32_t span, uint32_t degree, Scalar parameter) {
    for (uint32_t level = 1; level <= degree; ++level) {
        for (uint32_t j = degree; j >= level; --j) {
            Scalar left = knots[span - degree + j];
            Scalar right = knots[span + 1 + j - level];
            Scalar alpha = right > left ? (parameter - left) / (right - left) : Scalar(0);
            auto a = points[j - 1];
            auto b = points[j];
            points[j] = {
                a.x + alpha * (b.x - a.x),
                a.y + alpha * (b.y - a.y),
                a.z + alpha * (b.z - a.z),
                a.w + alpha * (b.w - a.w)
            };
        }
    }
}

// Use the original homogeneous controls for bounds and final FW candidates.
// The power-basis cache remains the inexpensive evaluator inside FW.
static __device__ Scalar3 deBoorPoint(NurbsSurface const& surface, Scalar2 uv) {
    uint32_t pu = surface.getUDegree();
    uint32_t pv = surface.getVDegree();
    uint32_t uSpan = ggm::findKnotSpanIndex(surface.uCtrlptCnt, pu, surface.uKnots, uv.x);
    uint32_t vSpan = ggm::findKnotSpanIndex(surface.vCtrlptCnt, pv, surface.vKnots, uv.y);
    auto* rows = static_cast<Scalar4*>(alloca((size_t(pu) + pv + 2) * sizeof(Scalar4)));
    auto* columns = rows + pu + 1;
    for (uint32_t i = 0; i <= pu; ++i) {
        for (uint32_t j = 0; j <= pv; ++j) {
            columns[j] = surface.ctrlpts[size_t(uSpan - pu + i) * surface.vCtrlptCnt + vSpan - pv + j];
        }
        deBoorControls(columns, surface.vKnots, vSpan, pv, uv.y);
        rows[i] = columns[pv];
    }
    deBoorControls(rows, surface.uKnots, uSpan, pu, uv.x);
    auto point = rows[pu];
    return {point.x / point.w, point.y / point.w, point.z / point.w};
}

// File-local because only this evaluator consumes the deviation bound.
// Taylor's barycentric remainder is bounded by
// (Buu*du^2 + 2*Buv*du*dv + Bvv*dv^2)/8. Saved bounds must be valid on the
// entire smooth UV triangle. Upward rounding covers this arithmetic only.
static __device__ Scalar getNurbsTriangleDeviationBound(Scalar2 a, Scalar2 b, Scalar2 c, Scalar3 bounds) {
    Scalar du = subtractRoundedUp(::fmax(a.x, ::fmax(b.x, c.x)), ::fmin(a.x, ::fmin(b.x, c.x)));
    Scalar dv = subtractRoundedUp(::fmax(a.y, ::fmax(b.y, c.y)), ::fmin(a.y, ::fmin(b.y, c.y)));
    Scalar uu = multiplyRoundedUp(bounds.x, multiplyRoundedUp(du, du));
    Scalar uv = multiplyRoundedUp(Scalar(2.0), multiplyRoundedUp(bounds.y, multiplyRoundedUp(du, dv)));
    Scalar vv = multiplyRoundedUp(bounds.z, multiplyRoundedUp(dv, dv));
    return multiplyRoundedUp(Scalar(0.125), addRoundedUp(addRoundedUp(uu, uv), vv));
}

struct SurfacePatchView {
    NurbsSurface const* surface;
    SurfacePatchDomain domain;
    Scalar2 baseUvs[3];
    Scalar2 uvs[3];
    Scalar3 points[3];
};

static __device__ Scalar2 baseBary(SurfacePatchView const& patch, Scalar3 w) {
    auto const& d = patch.domain;
    auto result = weights(
        w.x * d.bary0.x + w.y * d.bary1.x + w.z * d.bary2.x, w.x * d.bary0.y + w.y * d.bary1.y + w.z * d.bary2.y);
    return {result.y, result.z};
}

static __device__ Scalar2 toUv(SurfacePatchView const& patch, Scalar2 bary) {
    auto w = weights(bary.x, bary.y);
    auto a = patch.baseUvs[0];
    auto b = patch.baseUvs[1];
    auto c = patch.baseUvs[2];
    Scalar u = a.x + w.y * (b.x - a.x) + w.z * (c.x - a.x);
    Scalar v = a.y + w.y * (b.y - a.y) + w.z * (c.y - a.y);
    // Cover rounding at knot-domain endpoints without extrapolating the surface.
    return {
        ::fmax(::fmin(a.x, ::fmin(b.x, c.x)), ::fmin(::fmax(a.x, ::fmax(b.x, c.x)), u)),
        ::fmax(::fmin(a.y, ::fmin(b.y, c.y)), ::fmin(::fmax(a.y, ::fmax(b.y, c.y)), v))
    };
}

static __device__ Scalar3 surfacePoint(SurfacePatchView const& patch, Scalar3 w) {
    auto uv = toUv(patch, baseBary(patch, w));
    return patch.surface->getPoint(uv.x, uv.y);
}

static __global__ void surfaceWitnessKernel(
    SurfaceDistanceWitness proposal,
    int countA,
    int surfacesCountA,
    Scalar2 const* uvsA,
    int const* indicesA,
    NurbsSurface* const* surfacesA,
    int countB,
    int surfacesCountB,
    Scalar2 const* uvsB,
    int const* indicesB,
    NurbsSurface* const* surfacesB,
    SurfaceDistanceWitness* output) {
    *output = SurfaceDistanceWitness{};
    if (proposal.triangleA < 0 || proposal.triangleA >= countA || proposal.triangleB < 0 ||
        proposal.triangleB >= countB || !validBary(proposal.baryA) || !validBary(proposal.baryB)) {
        return;
    }
    int sa = indicesA[proposal.triangleA], sb = indicesB[proposal.triangleB];
    if (sa < 0 || sa >= surfacesCountA || sb < 0 || sb >= surfacesCountB || !surfacesA[sa] || !surfacesB[sb]) {
        return;
    }
    SurfacePatchView a{}, b{};
    a.surface = surfacesA[sa];
    b.surface = surfacesB[sb];
    for (int i = 0; i < 3; ++i) {
        a.baseUvs[i] = uvsA[3 * size_t(proposal.triangleA) + i];
        b.baseUvs[i] = uvsB[3 * size_t(proposal.triangleB) + i];
        if (!finite(a.baseUvs[i]) || !finite(b.baseUvs[i])) {
            return;
        }
    }
    auto pa = deBoorPoint(*a.surface, toUv(a, proposal.baryA));
    auto pb = deBoorPoint(*b.surface, toUv(b, proposal.baryB));
    Scalar distance = distanceUp(pa, pb);
    if (!finite(pa) || !finite(pb) || !::isfinite(distance)) {
        return;
    }
    proposal.distance = distance;
    proposal.distanceSquared = ggm::norm2(ggm::minus(pa, pb));
    proposal.pointA = pa;
    proposal.pointB = pb;
    *output = proposal;
}

static __device__ PatchPairBoundsStatus loadPatch(
    SurfacePatchDomain const& domain,
    int numTriangles,
    int numSurfaces,
    Scalar2 const* uvs,
    int const* triangleToSurface,
    Scalar3 const* bounds,
    NurbsSurface* const* surfaces,
    SurfacePatchView& patch,
    Scalar& deviation,
    Scalar& diameter) {
    int index = domain.baseTriangleIndex;
    if (index < 0 || index >= numTriangles || domain.depth < 0 || domain.depth > maxSurfacePatchSubdivisionDepth ||
        !validBary(domain.bary0) || !validBary(domain.bary1) || !validBary(domain.bary2)) {
        return PatchPairBoundsStatus::InvalidInput;
    }
    int surfaceIndex = triangleToSurface[index];
    auto bound = bounds[index];
    if (surfaceIndex < 0 || surfaceIndex >= numSurfaces || !surfaces[surfaceIndex] || !finite(bound) || bound.x < 0 ||
        bound.y < 0 || bound.z < 0) {
        return PatchPairBoundsStatus::InvalidInput;
    }
    patch.surface = surfaces[surfaceIndex];
    patch.domain = domain;
    for (int i = 0; i < 3; ++i) {
        patch.baseUvs[i] = uvs[3 * size_t(index) + i];
        if (!finite(patch.baseUvs[i])) {
            return PatchPairBoundsStatus::InvalidInput;
        }
        auto const* s = patch.surface;
        uint32_t uDegree = s->uKnotCnt - s->uCtrlptCnt - 1;
        uint32_t vDegree = s->vKnotCnt - s->vCtrlptCnt - 1;
        auto uv = patch.baseUvs[i];
        if (uv.x < s->uKnots[uDegree] || uv.x > s->uKnots[s->uCtrlptCnt] || uv.y < s->vKnots[vDegree] ||
            uv.y > s->vKnots[s->vCtrlptCnt]) {
            return PatchPairBoundsStatus::InvalidInput;
        }
    }
    for (int i = 0; i < 3; ++i) {
        patch.uvs[i] = toUv(patch, baseBary(patch, vertexWeight(i)));
        patch.points[i] = deBoorPoint(*patch.surface, patch.uvs[i]);
        if (!finite(patch.points[i])) {
            return PatchPairBoundsStatus::NumericalFailure;
        }
    }
    deviation = getNurbsTriangleDeviationBound(patch.uvs[0], patch.uvs[1], patch.uvs[2], bound);
    diameter = ::fmax(
        distanceUp(patch.points[0], patch.points[1]),
        ::fmax(distanceUp(patch.points[1], patch.points[2]), distanceUp(patch.points[2], patch.points[0])));
    return ::isfinite(deviation) && ::isfinite(diameter) ? PatchPairBoundsStatus::Valid
                                                         : PatchPairBoundsStatus::NumericalFailure;
}

static __global__ void surfaceBoxesKernel(
    int count,
    int numSurfaces,
    Scalar2 const* uvs,
    int const* triangleToSurface,
    Scalar3 const* bounds,
    NurbsSurface* const* surfaces,
    SurfacePatchBox* boxes,
    SurfacePatchGeometry* geometry) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(count)) {
        return;
    }
    SurfacePatchDomain domain{static_cast<int>(i), 0, {0, 0}, {1, 0}, {0, 1}};
    SurfacePatchView patch;
    Scalar deviation;
    Scalar diameter;
    SurfacePatchBox box;
    box.status =
        loadPatch(domain, count, numSurfaces, uvs, triangleToSurface, bounds, surfaces, patch, deviation, diameter);
    if (box.status == PatchPairBoundsStatus::Valid) {
        auto a = patch.points[0];
        auto b = patch.points[1];
        auto c = patch.points[2];
        box.min = {
            subtractRoundedDown(::fmin(a.x, ::fmin(b.x, c.x)), deviation),
            subtractRoundedDown(::fmin(a.y, ::fmin(b.y, c.y)), deviation),
            subtractRoundedDown(::fmin(a.z, ::fmin(b.z, c.z)), deviation)
        };
        box.max = {
            addRoundedUp(::fmax(a.x, ::fmax(b.x, c.x)), deviation),
            addRoundedUp(::fmax(a.y, ::fmax(b.y, c.y)), deviation),
            addRoundedUp(::fmax(a.z, ::fmax(b.z, c.z)), deviation)
        };
        if (!finite(box.min) || !finite(box.max)) {
            box.status = PatchPairBoundsStatus::NumericalFailure;
        }
    }
    if (box.status != PatchPairBoundsStatus::Valid) {
        Scalar infinity = std::numeric_limits<Scalar>::infinity();
        box.min = {-infinity, -infinity, -infinity};
        box.max = {infinity, infinity, infinity};
    }
    boxes[i] = box;
    if (geometry && box.status == PatchPairBoundsStatus::Valid) {
        geometry[i] = {{patch.points[0], patch.points[1], patch.points[2]}, deviation};
    }
}

struct ChordTriangleWitness {
    Scalar3 a;
    Scalar3 b;
    Scalar distance2;
};

static __device__ void
consider(Scalar3 const* a, Scalar3 const* b, Scalar3 wa, Scalar3 wb, ChordTriangleWitness& best) {
    wa = weights(wa.y, wa.z);
    wb = weights(wb.y, wb.z);
    Scalar distance2 = ggm::norm2(ggm::minus(blend(a, wa), blend(b, wb)));
    if (distance2 < best.distance2) {
        best = {wa, wb, distance2};
    }
}

static __device__ bool projectedWeights(Scalar3 p, Scalar3 const* triangle, Scalar3& w) {
    auto ab = ggm::minus(triangle[1], triangle[0]);
    auto ac = ggm::minus(triangle[2], triangle[0]);
    auto normal = ggm::cross(ab, ac);
    Scalar normal2 = ggm::norm2(normal);
    if (!(normal2 > 0) || !::isfinite(normal2)) {
        return false;
    }
    auto ap = ggm::minus(p, triangle[0]);
    Scalar u = ggm::dot(ggm::cross(ap, ac), normal) / normal2;
    Scalar v = ggm::dot(ggm::cross(ab, ap), normal) / normal2;
    if (u < 0 || v < 0 || u + v > 1 || !::isfinite(u + v)) {
        return false;
    }
    w = weights(u, v);
    return true;
}

static __device__ void pointFaceCandidates(Scalar3 const* a, Scalar3 const* b, bool swap, ChordTriangleWitness& best) {
    for (int i = 0; i < 3; ++i) {
        Scalar3 projected;
        if (projectedWeights(a[i], b, projected)) {
            if (swap) {
                consider(b, a, projected, vertexWeight(i), best);
            }
            else {
                consider(a, b, vertexWeight(i), projected, best);
            }
        }
    }
}

static __device__ void edgeFaceCandidates(Scalar3 const* a, Scalar3 const* b, bool swap, ChordTriangleWitness& best) {
    auto normal = ggm::cross(ggm::minus(b[1], b[0]), ggm::minus(b[2], b[0]));
    for (int edge = 0; edge < 3; ++edge) {
        int next = (edge + 1) % 3;
        Scalar d0 = ggm::dot(ggm::minus(a[edge], b[0]), normal);
        Scalar d1 = ggm::dot(ggm::minus(a[next], b[0]), normal);
        Scalar denominator = d0 - d1;
        if (denominator == 0) {
            continue; // Coplanar overlap is covered by other features.
        }
        Scalar t = d0 / denominator;
        if (!(t >= 0 && t <= 1)) {
            continue;
        }
        auto w = edgeWeight(edge, t);
        Scalar3 projected;
        if (projectedWeights(blend(a, w), b, projected)) {
            if (swap) {
                consider(b, a, projected, w, best);
            }
            else {
                consider(a, b, w, projected, best);
            }
        }
    }
}

static __device__ ChordTriangleWitness planarWitness(Scalar3 const* a, Scalar3 const* b) {
    ChordTriangleWitness best{{1, 0, 0}, {1, 0, 0}, std::numeric_limits<Scalar>::infinity()};
    for (int i = 0; i < 3; ++i) {
        auto v = ggm::minus(a[(i + 1) % 3], a[i]);
        Scalar v2 = ggm::norm2(v);
        for (int j = 0; j < 3; ++j) {
            auto w = ggm::minus(b[(j + 1) % 3], b[j]);
            auto r = ggm::minus(b[j], a[i]);
            Scalar w2 = ggm::norm2(w);
            Scalar vw = ggm::dot(v, w);
            Scalar vr = ggm::dot(v, r);
            Scalar wr = ggm::dot(w, r);
            auto vxw = ggm::cross(v, w);
            Scalar denominator = ggm::norm2(vxw);
            Scalar s = denominator > 0 ? clamp01(ggm::dot(ggm::cross(r, w), vxw) / denominator) : 0;
            Scalar t = w2 > 0 ? (s * vw - wr) / w2 : 0;
            if (t <= 0) {
                t = 0;
                s = v2 > 0 ? clamp01(vr / v2) : 0;
            }
            else if (t >= 1) {
                t = 1;
                s = v2 > 0 ? clamp01((vr + vw) / v2) : 0;
            }
            consider(a, b, edgeWeight(i, s), edgeWeight(j, t), best);
        }
    }
    pointFaceCandidates(a, b, false, best);
    pointFaceCandidates(b, a, true, best);
    edgeFaceCandidates(a, b, false, best);
    edgeFaceCandidates(b, a, true, best);
    return best;
}

// Interval dot product relative to a common origin. The axis is an arbitrary
// finite vector: it need not be the exact nearest-point direction. This makes
// the dual lower bound safe even when the primal closest-feature solve errs.
static __device__ void projection(Scalar3 p, Scalar3 origin, Scalar3 axis, Scalar& low, Scalar& high) {
    Scalar values[]{p.x, p.y, p.z};
    Scalar origins[]{origin.x, origin.y, origin.z};
    Scalar axes[]{axis.x, axis.y, axis.z};
    low = 0;
    high = 0;
    for (int i = 0; i < 3; ++i) {
        Scalar lo = subtractRoundedDown(values[i], origins[i]);
        Scalar hi = subtractRoundedUp(values[i], origins[i]);
        Scalar k = axes[i];
        low = addRoundedDown(low, multiplyRoundedDown(k, k < 0 ? hi : lo));
        high = addRoundedUp(high, multiplyRoundedUp(k, k < 0 ? lo : hi));
    }
}

static __device__ Scalar separation(Scalar3 const* a, Scalar3 const* b, Scalar3 axis) {
    Scalar scale = ::fmax(::fabs(axis.x), ::fmax(::fabs(axis.y), ::fabs(axis.z)));
    if (!(scale > 0) || !::isfinite(scale)) {
        return 0;
    }
    axis = {axis.x / scale, axis.y / scale, axis.z / scale};
    Scalar minA = std::numeric_limits<Scalar>::infinity();
    Scalar minB = minA;
    Scalar maxA = -minA;
    Scalar maxB = -minA;
    for (int i = 0; i < 3; ++i) {
        Scalar low;
        Scalar high;
        projection(a[i], a[0], axis, low, high);
        minA = ::fmin(minA, low);
        maxA = ::fmax(maxA, high);
        projection(b[i], a[0], axis, low, high);
        minB = ::fmin(minB, low);
        maxB = ::fmax(maxB, high);
    }
    Scalar gap = ::fmax(Scalar(0.0), ::fmax(subtractRoundedDown(minB, maxA), subtractRoundedDown(minA, maxB)));
    return divideRoundedDown(gap, normUp(axis));
}

static __device__ Scalar planarLowerBound(Scalar3 const* a, Scalar3 const* b, ChordTriangleWitness const& witness) {
    Scalar best = separation(a, b, ggm::minus(blend(b, witness.b), blend(a, witness.a)));
    best = ::fmax(best, separation(a, b, ggm::cross(ggm::minus(a[1], a[0]), ggm::minus(a[2], a[0]))));
    best = ::fmax(best, separation(a, b, ggm::cross(ggm::minus(b[1], b[0]), ggm::minus(b[2], b[0]))));
    best = ::fmax(best, separation(a, b, {1, 0, 0}));
    best = ::fmax(best, separation(a, b, {0, 1, 0}));
    return ::fmax(best, separation(a, b, {0, 0, 1}));
}

static __device__ int fwVertex(SurfacePatchView const& patch, Scalar3 const* derivatives, Scalar3 diff) {
    Scalar2 gradient{ggm::dot(diff, derivatives[1]), ggm::dot(diff, derivatives[2])};
    Scalar best = std::numeric_limits<Scalar>::infinity();
    int vertex = 0;
    for (int i = 0; i < 3; ++i) {
        Scalar score = gradient.x * (patch.uvs[i].x - patch.uvs[0].x) + gradient.y * (patch.uvs[i].y - patch.uvs[0].y);
        if (score < best) {
            best = score;
            vertex = i;
        }
    }
    return vertex;
}

static __device__ bool
improve(Scalar3 pa, Scalar3 pb, Scalar3 wa, Scalar3 wb, Scalar& bestDistance2, Scalar3& bestA, Scalar3& bestB) {
    // This score only selects a candidate. Published bounds use basis points
    // and directed distance arithmetic after the search has finished.
    Scalar candidate = ggm::norm2(ggm::minus(pa, pb));
    if (!finite(pa) || !finite(pb) || !::isfinite(candidate)) {
        return false;
    }
    if (candidate < bestDistance2) {
        bestDistance2 = candidate;
        bestA = wa;
        bestB = wb;
    }
    return true;
}

static __device__ bool feasibleUpperBound(
    SurfacePatchView const& a,
    SurfacePatchView const& b,
    ChordTriangleWitness const& planar,
    int budget,
    PatchPairDistanceBounds& result) {
    Scalar3 bestA = planar.a;
    Scalar3 bestB = planar.b;
    Scalar approximateDistance2 = std::numeric_limits<Scalar>::infinity();
    if (!improve(surfacePoint(a, bestA), surfacePoint(b, bestB), bestA, bestB, approximateDistance2, bestA, bestB)) {
        return false;
    }
    // Cached control-point evaluations supply seeds and a fallback feasible distance.
    Scalar vertexUpper = std::numeric_limits<Scalar>::infinity();
    Scalar3 vertexA{};
    Scalar3 vertexB{};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            Scalar candidate = distanceUp(a.points[i], b.points[j]);
            if (candidate < vertexUpper) {
                vertexUpper = candidate;
                vertexA = vertexWeight(i);
                vertexB = vertexWeight(j);
            }
            improve(a.points[i], b.points[j], vertexWeight(i), vertexWeight(j), approximateDistance2, bestA, bestB);
        }
    }
    Scalar3 currentA = bestA;
    Scalar3 currentB = bestB;
    for (int iteration = 0; iteration < budget; ++iteration) {
        auto uvA = toUv(a, baseBary(a, currentA));
        auto uvB = toUv(b, baseBary(b, currentB));
        Scalar3 da[3];
        Scalar3 db[3];
        a.surface->getDerivativesLessEqualOne(uvA.x, uvA.y, da);
        b.surface->getDerivativesLessEqualOne(uvB.x, uvB.y, db);
        if (!finite(da[0]) || !finite(da[1]) || !finite(da[2]) || !finite(db[0]) || !finite(db[1]) || !finite(db[2])) {
            break;
        }
        // The combined derivative evaluation already computed these points.
        // Score the current iterate here instead of evaluating it again after
        // the previous FW step.
        if (!improve(da[0], db[0], currentA, currentB, approximateDistance2, bestA, bestB)) {
            break;
        }
        auto diff = ggm::minus(da[0], db[0]);
        auto nextA = vertexWeight(fwVertex(a, da, diff));
        auto nextB = vertexWeight(fwVertex(b, db, ggm::mul(diff, -Scalar(1.0))));
        Scalar step = Scalar(2.0) / (iteration + Scalar(2.0));
        currentA = weights((1 - step) * currentA.y + step * nextA.y, (1 - step) * currentA.z + step * nextA.z);
        currentB = weights((1 - step) * currentB.y + step * nextB.y, (1 - step) * currentB.z + step * nextB.z);
        ++result.fwIterations;
    }
    // The last updated iterate has not entered the next derivative evaluation.
    if (result.fwIterations > 0) {
        improve(
            surfacePoint(a, currentA),
            surfacePoint(b, currentB),
            currentA,
            currentB,
            approximateDistance2,
            bestA,
            bestB);
    }
    result.witnessA = baseBary(a, bestA);
    result.witnessB = baseBary(b, bestB);
    // Approximate distances choose the candidate but never become pruning bounds.
    auto pa = deBoorPoint(*a.surface, toUv(a, result.witnessA));
    auto pb = deBoorPoint(*b.surface, toUv(b, result.witnessB));
    result.upperBound = distanceUp(pa, pb);
    if (!finite(pa) || !finite(pb) || !::isfinite(result.upperBound)) {
        return false;
    }
    if (vertexUpper < result.upperBound) {
        result.upperBound = vertexUpper;
        result.witnessA = baseBary(a, vertexA);
        result.witnessB = baseBary(b, vertexB);
    }
    return true;
}

static __global__ void evaluateBoundsKernel(
    int count,
    SurfacePatchPair const* pairs,
    int numTrianglesA,
    int numSurfacesA,
    Scalar2 const* uvsA,
    int const* triangleToSurfaceA,
    Scalar3 const* boundsA,
    NurbsSurface* const* surfacesA,
    int numTrianglesB,
    int numSurfacesB,
    Scalar2 const* uvsB,
    int const* triangleToSurfaceB,
    Scalar3 const* boundsB,
    NurbsSurface* const* surfacesB,
    PatchPairDistanceBounds* results,
    int budget,
    bool reuseQueueBounds,
    Scalar globalUpperBound) {
    size_t index = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= size_t(count)) {
        return;
    }
    PatchPairDistanceBounds result{};
    result.upperBound = std::numeric_limits<Scalar>::infinity();
    Scalar inheritedLower = 0;
    if (reuseQueueBounds) {
        auto const previous = results[index];
        if (previous.status == PatchPairBoundsStatus::Valid ||
            previous.status == PatchPairBoundsStatus::PrecisionLimit) {
            return;
        }
        if (previous.status == PatchPairBoundsStatus::NeedsEvaluation && ::isfinite(previous.lowerBound) &&
            previous.lowerBound >= 0) {
            inheritedLower = previous.lowerBound;
        }
        else {
            result.status = previous.status == PatchPairBoundsStatus::NumericalFailure
                                ? PatchPairBoundsStatus::NumericalFailure
                                : PatchPairBoundsStatus::InvalidInput;
            results[index] = result;
            return;
        }
    }
    SurfacePatchView a;
    SurfacePatchView b;
    result.status = loadPatch(
        pairs[index].a,
        numTrianglesA,
        numSurfacesA,
        uvsA,
        triangleToSurfaceA,
        boundsA,
        surfacesA,
        a,
        result.deviationA,
        result.chordDiameterA);
    if (result.status == PatchPairBoundsStatus::Valid) {
        result.status = loadPatch(
            pairs[index].b,
            numTrianglesB,
            numSurfacesB,
            uvsB,
            triangleToSurfaceB,
            boundsB,
            surfacesB,
            b,
            result.deviationB,
            result.chordDiameterB);
    }
    if (result.status == PatchPairBoundsStatus::Valid) {
        auto planar = planarWitness(a.points, b.points);
        result.chordLowerBound = planarLowerBound(a.points, b.points, planar);
        result.chordUpperBound = distanceUp(blend(a.points, planar.a), blend(b.points, planar.b));
        Scalar error = addRoundedUp(result.deviationA, result.deviationB);
        result.lowerBound = ::fmax(Scalar(0.0), subtractRoundedDown(result.chordLowerBound, error));
        result.lowerBound = ::fmax(result.lowerBound, inheritedLower);
        // A region already excluded by the incumbent needs no local search.
        // Still return a control-evaluated feasible witness and retain its lower
        // bound so normal queue validation and pruning remain unchanged.
        int searchBudget = result.lowerBound >= globalUpperBound ? 0 : budget;
        if (!::isfinite(result.chordUpperBound) || !feasibleUpperBound(a, b, planar, searchBudget, result)) {
            result.status = PatchPairBoundsStatus::NumericalFailure;
        }
        else if (result.lowerBound > result.upperBound) {
            result.status = PatchPairBoundsStatus::NumericalFailure;
#if !CADDIST_USE_DOUBLE
            // A small contradiction at float resolution is unresolved, never
            // repaired into a converged interval. Retain only the feasible U.
            Scalar scale = 1;
            for (int vertex = 0; vertex < 3; ++vertex) {
                auto pa = a.points[vertex];
                auto pb = b.points[vertex];
                scale = ::fmax(scale, ::fmax(::fabs(pa.x), ::fmax(::fabs(pa.y), ::fabs(pa.z))));
                scale = ::fmax(scale, ::fmax(::fabs(pb.x), ::fmax(::fabs(pb.y), ::fabs(pb.z))));
            }
            Scalar allowance = 128 * std::numeric_limits<Scalar>::epsilon() * scale;
            if (result.lowerBound - result.upperBound <= allowance) {
                result.lowerBound = 0;
                result.status = PatchPairBoundsStatus::PrecisionLimit;
            }
#endif
        }
    }
    if (result.status != PatchPairBoundsStatus::Valid && result.status != PatchPairBoundsStatus::PrecisionLimit) {
        result.lowerBound = 0;
        result.upperBound = std::numeric_limits<Scalar>::infinity();
    }
    results[index] = result;
}

static __global__ void cachedBoundsKernel(
    int count,
    SurfacePatchPair const* pairs,
    SurfacePatchGeometry const* geometryA,
    SurfacePatchGeometry const* geometryB,
    PatchPairDistanceBounds* bounds) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(count)) {
        return;
    }
    auto const& a = geometryA[pairs[i].a.baseTriangleIndex];
    auto const& b = geometryB[pairs[i].b.baseTriangleIndex];
    PatchPairDistanceBounds result{};
    auto planar = planarWitness(a.points, b.points);
    result.chordLowerBound = planarLowerBound(a.points, b.points, planar);
    result.chordUpperBound = distanceUp(blend(a.points, planar.a), blend(b.points, planar.b));
    result.deviationA = a.deviation;
    result.deviationB = b.deviation;
    result.lowerBound = ::fmax(
        bounds[i].lowerBound,
        ::fmax(Scalar(0), subtractRoundedDown(result.chordLowerBound, addRoundedUp(a.deviation, b.deviation))));
    result.upperBound = std::numeric_limits<Scalar>::infinity();
    for (int va = 0; va < 3; ++va) {
        result.chordDiameterA = ::fmax(result.chordDiameterA, distanceUp(a.points[va], a.points[(va + 1) % 3]));
        result.chordDiameterB = ::fmax(result.chordDiameterB, distanceUp(b.points[va], b.points[(va + 1) % 3]));
        for (int vb = 0; vb < 3; ++vb) {
            Scalar upper = distanceUp(a.points[va], b.points[vb]);
            if (upper < result.upperBound) {
                result.upperBound = upper;
                result.witnessA = {va == 1 ? Scalar(1) : Scalar(0), va == 2 ? Scalar(1) : Scalar(0)};
                result.witnessB = {vb == 1 ? Scalar(1) : Scalar(0), vb == 2 ? Scalar(1) : Scalar(0)};
            }
        }
    }
    result.status = PatchPairBoundsStatus::Valid;
    if (!::isfinite(result.upperBound) || !::isfinite(result.lowerBound) || !::isfinite(result.chordUpperBound)) {
        result.status = PatchPairBoundsStatus::NumericalFailure;
    }
    else if (result.lowerBound > result.upperBound) {
        result.status = PatchPairBoundsStatus::NumericalFailure;
#if !CADDIST_USE_DOUBLE
        Scalar scale = 1;
        for (int vertex = 0; vertex < 3; ++vertex) {
            auto pa = a.points[vertex], pb = b.points[vertex];
            scale = ::fmax(scale, ::fmax(::fabs(pa.x), ::fmax(::fabs(pa.y), ::fabs(pa.z))));
            scale = ::fmax(scale, ::fmax(::fabs(pb.x), ::fmax(::fabs(pb.y), ::fabs(pb.z))));
        }
        if (result.lowerBound - result.upperBound <= 128 * std::numeric_limits<Scalar>::epsilon() * scale) {
            result.lowerBound = 0;
            result.status = PatchPairBoundsStatus::PrecisionLimit;
        }
#endif
    }
    if (result.status == PatchPairBoundsStatus::NumericalFailure) {
        result.lowerBound = 0;
        result.upperBound = std::numeric_limits<Scalar>::infinity();
    }
    bounds[i] = result;
}

void evaluateCachedPatchPairBounds(
    int count,
    SurfacePatchPair const* pairs,
    SurfacePatchGeometry const* geometryA,
    SurfacePatchGeometry const* geometryB,
    PatchPairDistanceBounds* bounds,
    cudaStream_t stream) {
    if (count < 0 || (count > 0 && (!pairs || !geometryA || !geometryB || !bounds))) {
        throw std::invalid_argument("Invalid cached root-pair bounds input");
    }
    if (count == 0) {
        return;
    }
    cachedBoundsKernel<<<divUp(count, 128), 128, 0, stream>>>(count, pairs, geometryA, geometryB, bounds);
}

void reevaluateSurfaceDistanceWitness(
    SurfaceDistanceWitness proposal,
    ModelData const& modelA,
    ModelData const& modelB,
    SurfaceDistanceWitness* output,
    cudaStream_t stream) {
    auto countA = modelA.triangleCount;
    auto surfacesCountA = modelA.surfaceCount;
    auto uvsA = modelA.uvs;
    auto indicesA = modelA.triangleToSurface;
    auto surfacesA = modelA.surfaces;
    auto countB = modelB.triangleCount;
    auto surfacesCountB = modelB.surfaceCount;
    auto uvsB = modelB.uvs;
    auto indicesB = modelB.triangleToSurface;
    auto surfacesB = modelB.surfaces;

    surfaceWitnessKernel<<<1, 1, 0, stream>>>(
        proposal,
        countA,
        surfacesCountA,
        uvsA,
        indicesA,
        surfacesA,
        countB,
        surfacesCountB,
        uvsB,
        indicesB,
        surfacesB,
        output);
}

void evaluateSurfacePatchBoxes(
    ModelData const& model,
    SurfacePatchBox* boxes,
    cudaStream_t stream,
    SurfacePatchGeometry* geometry) {
    auto count = model.triangleCount;
    auto numSurfaces = model.surfaceCount;
    auto uvs = model.uvs;
    auto triangleToSurface = model.triangleToSurface;
    auto secondDerivativeBounds = model.secondDerivativeBounds;
    auto surfaces = model.surfaces;

    if (count < 0) {
        throw std::invalid_argument("Invalid surface triangle box count");
    }
    if (count == 0) {
        return;
    }
    if (numSurfaces <= 0 || !uvs || !triangleToSurface || !secondDerivativeBounds || !surfaces || !boxes) {
        throw std::invalid_argument("Missing surface triangle box input");
    }
    surfaceBoxesKernel<<<divUp(count, 128), 128, 0, stream>>>(
        count, numSurfaces, uvs, triangleToSurface, secondDerivativeBounds, surfaces, boxes, geometry);
}

void evaluatePatchPairDistanceBounds(
    int count,
    SurfacePatchPair const* pairs,
    ModelData const& modelA,
    ModelData const& modelB,
    PatchPairDistanceBounds* results,
    int fwIterations,
    cudaStream_t stream,
    bool reuseQueueBounds,
    Scalar globalUpperBound) {
    auto numTrianglesA = modelA.triangleCount;
    auto numSurfacesA = modelA.surfaceCount;
    auto uvsA = modelA.uvs;
    auto triangleToSurfaceA = modelA.triangleToSurface;
    auto secondDerivativeBoundsA = modelA.secondDerivativeBounds;
    auto surfacesA = modelA.surfaces;
    auto numTrianglesB = modelB.triangleCount;
    auto numSurfacesB = modelB.surfaceCount;
    auto uvsB = modelB.uvs;
    auto triangleToSurfaceB = modelB.triangleToSurface;
    auto secondDerivativeBoundsB = modelB.secondDerivativeBounds;
    auto surfacesB = modelB.surfaces;

    if (count < 0 || fwIterations < 0 || std::isnan(globalUpperBound) || globalUpperBound < 0) {
        throw std::invalid_argument("Invalid pair bound evaluation budget, count or incumbent");
    }
    if (count == 0) {
        return;
    }
    if (numTrianglesA <= 0 || numSurfacesA <= 0 || numTrianglesB <= 0 || numSurfacesB <= 0 || !pairs || !uvsA ||
        !triangleToSurfaceA || !secondDerivativeBoundsA || !surfacesA || !uvsB || !triangleToSurfaceB ||
        !secondDerivativeBoundsB || !surfacesB || !results) {
        throw std::invalid_argument("Missing triangle pair bound evaluation input");
    }
    evaluateBoundsKernel<<<divUp(count, 128), 128, 0, stream>>>(
        count,
        pairs,
        numTrianglesA,
        numSurfacesA,
        uvsA,
        triangleToSurfaceA,
        secondDerivativeBoundsA,
        surfacesA,
        numTrianglesB,
        numSurfacesB,
        uvsB,
        triangleToSurfaceB,
        secondDerivativeBoundsB,
        surfacesB,
        results,
        fwIterations,
        reuseQueueBounds,
        globalUpperBound);
}
