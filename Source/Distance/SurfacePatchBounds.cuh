#pragma once

#include "PatchPairRefinement.cuh"

struct SurfacePatchBox {
    Scalar3 min;
    Scalar3 max;
    PatchPairBoundsStatus status;
};

struct SurfacePatchGeometry {
    Scalar3 points[3];
    Scalar deviation;
};

// Initial root pairs only. Uses cached de Boor vertices and deviations to compute
// regional lower bounds and feasible vertex upper bounds, without reevaluating
// NURBS. Existing inherited lower bounds are retained. Output is queue-ready.
void evaluateCachedPatchPairBounds(
    int count,
    SurfacePatchPair const* pairs,
    SurfacePatchGeometry const* geometryA,
    SurfacePatchGeometry const* geometryB,
    PatchPairDistanceBounds* bounds,
    cudaStream_t stream = nullptr);

// Bounds each complete base triangle using de Boor surface vertex evaluations
// padded by its second-derivative deviation bound. Arrays use BVH order.
// Invalid records are unbounded and carry an error status. The caller must
// check every status before using the boxes for pruning. Asynchronous on stream.
void evaluateSurfacePatchBoxes(
    ModelData const& model,
    SurfacePatchBox* boxes,
    cudaStream_t stream = nullptr,
    SurfacePatchGeometry* geometry = nullptr);
