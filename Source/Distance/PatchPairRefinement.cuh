#pragma once

#include "Type.h"

#include <limits>

// Barycentric coordinates stay dyadic under midpoint subdivision. Capping the
// depth keeps the midpoint arithmetic exact for domains descended from the
// initial triangle ((0,0), (1,0), (0,1)).
inline constexpr int maxSurfacePatchSubdivisionDepth = std::numeric_limits<Scalar>::digits;

// A triangular parameter subdomain of one original curved patch.
struct SurfacePatchDomain {
    // Index in the BVH-ordered input triangle arrays, inherited by all children.
    int baseTriangleIndex;
    int depth;

    // Each pair stores (lambda1, lambda2) relative to the original UV triangle;
    // lambda0 = 1 - lambda1 - lambda2. These are not absolute UV coordinates.
    Scalar2 bary0;
    Scalar2 bary1;
    Scalar2 bary2;
};

// A distance-search region formed by one subdomain from each model.
struct SurfacePatchPair {
    SurfacePatchDomain a;
    SurfacePatchDomain b;
};

struct PatchPairRefinementMetrics {
    // All quantities are distances, not squared distances. The lower bound is
    // regional; the upper bound is the best feasible distance for both models.
    Scalar lowerBound;
    Scalar globalUpperBound;

    Scalar deviationA;
    Scalar deviationB;

    // Diameters of the triangles formed by exact surface vertex evaluations.
    Scalar chordDiameterA;
    Scalar chordDiameterB;
};

enum class PatchPairSplitSide : int { None, A, B };

struct PatchPairSplitDecision {
    PatchPairSplitSide side;
    int childCount;
};

// Device arrays must not overlap. Allocate 4*count output pairs and count
// decisions. Parent i writes its valid outputs to children[4*i .. 4*i+n),
// where n is decisions[i].childCount (1 or 4). Unused output slots are untouched.
// A prunable or precision-limited parent is copied once with side=None, so this
// stage never drops a region. Culling and compaction are separate later stages.
// Domains must be initial dyadic triangles or descendants of such triangles;
// metrics must be finite and nonnegative. The launch is asynchronous on stream.
void subdivideSurfacePatchPairs(
    int count,
    SurfacePatchPair const* parents,
    PatchPairRefinementMetrics const* metrics,
    SurfacePatchPair* children,
    PatchPairSplitDecision* decisions,
    cudaStream_t stream = nullptr);

enum class PatchPairBoundsStatus : int { Valid, InvalidInput, NumericalFailure, NeedsEvaluation, PrecisionLimit };

// Distance bounds and feasible witnesses for a curved patch-pair region.
struct PatchPairDistanceBounds {
    // Regional Euclidean distances, not squared distances.
    Scalar lowerBound;
    Scalar upperBound;

    // Dual and primal planar distances; their gap records planar solver error.
    Scalar chordLowerBound;
    Scalar chordUpperBound;

    Scalar deviationA;
    Scalar deviationB;

    Scalar chordDiameterA;
    Scalar chordDiameterB;

    // Best feasible surface points, in the original triangles' barycentric
    // charts (lambda1, lambda2), matching SurfacePatchDomain's coordinate convention.
    Scalar2 witnessA;
    Scalar2 witnessB;

    int fwIterations;
    PatchPairBoundsStatus status;
};

// All arrays are on the device and triangle arrays use the same BVH order.
// UVs contain three vertices per base triangle; bounds and surface indices
// contain one entry per base triangle. Outputs contain count records.
// Surfaces must be smooth on each domain and saved derivative bounds valid.
// FW supplies feasible upper-bound candidates; its stopping behavior never proves
// convergence. FW iterations use the power cache; only the selected candidate
// is reevaluated with de Boor on the homogeneous controls before publishing its distance.
// Chord vertices and surface boxes also use de Boor evaluation outside FW.
// A supplied globalUpperBound suppresses FW for regions whose lower bound
// already reaches it; those records still return a feasible zero-budget witness.
// Invalid records have lower=0, upper=infinity and must not be
// pruned. Directed rounding protects the planar distance arithmetic, but NURBS
// evaluation and saved bounds retain their existing floating-point contract.
// The launch is asynchronous on stream. Input and output arrays must not overlap.
// With reuseQueueBounds=true, results is also input: valid deferred records are
// reused, and NeedsEvaluation records are recomputed with their inherited lower
// bound as a floor. Other error states remain unresolved. The default overwrites
// every output without reading it, so uninitialized output storage is allowed.
void evaluatePatchPairDistanceBounds(
    int count,
    SurfacePatchPair const* pairs,
    ModelData const& modelA,
    ModelData const& modelB,
    PatchPairDistanceBounds* results,
    int fwIterations = 50,
    cudaStream_t stream = nullptr,
    bool reuseQueueBounds = false,
    Scalar globalUpperBound = std::numeric_limits<Scalar>::infinity());
