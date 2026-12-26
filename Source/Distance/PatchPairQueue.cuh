#pragma once

#include "PatchPairRefinement.cuh"
#include "Query/SurfaceDistanceWitness.h"

#include <cstddef>

// Validates a proposal and reevaluates its two points with de Boor on homogeneous controls.
// Only the triangle IDs and barycentric coordinates are read from the proposal.
// Returns Cartesian points, their squared separation and an upward-rounded
// Euclidean distance. An invalid proposal returns the empty witness.
// The output is on the device; model arrays must be valid and use BVH order.
void reevaluateSurfaceDistanceWitness(
    SurfaceDistanceWitness proposal,
    ModelData const& modelA,
    ModelData const& modelB,
    SurfaceDistanceWitness* output,
    cudaStream_t stream = nullptr);

enum class PatchPairQueueStatus : int {
    Ready,
    Empty,
    CapacityLimit,
    SplitBudgetLimit,
    PrecisionLimit,
    InvalidBounds,
    InvalidIncumbent
};

struct PatchPairQueueState {
    // Preserved across rounds, including when the winning region is pruned.
    SurfaceDistanceWitness best{};
    // Covers this call's active and retired regions, capped by the incumbent.
    Scalar lowerBound = 0;
    // Minimum real lower bound of valid records removed by this call. Callers
    // using a positive tolerance must retain this envelope across later calls.
    Scalar retiredLowerBound = std::numeric_limits<Scalar>::infinity();
    int toleranceRetiredCount = 0;

    int inputCount = 0;
    int capacity = 0;

    int activeCount = 0;
    int refinableCount = 0;
    int stalledCount = 0;
    int invalidCount = 0;
    int precisionCount = 0;

    int splitCount = 0;
    int nextCount = 0;

    PatchPairQueueStatus status = PatchPairQueueStatus::Empty;
};

// Includes sorting arrays and the maximum temporary storage required by CUB
// ArgMin, Min and radix SortPairs. Use device storage and reuse it by round.
size_t patchPairQueueStorageBytes(int count);

// Input/output arrays and storage must not overlap. Allocate count input
// records and at least count output records. capacity must be >= count.
// state is on the device; initialize it once from PatchPairQueueState{}.
// Its best field is an optional previously established feasible solution for
// the same models. All other fields are overwritten every round.
//
// Valid active records are compacted and sorted by (refinable first, lower
// bound ascending). Equal keys preserve input order. Invalid and precision-
// limited regions remain in the queue; the global lower bound includes them.
// With distanceTolerance=0 only lower >= best.distance is pruned. A positive
// tolerance also retires valid records whose conservatively rounded gap fits
// that tolerance. Their real lower bounds remain in retiredLowerBound and
// lowerBound; they are never replaced by the incumbent. Invalid and precision-
// limited records cannot be retired by tolerance.
// The selected prefix has K=min(refinableCount, (capacity-activeCount)/3,
// maxSplits), so nextCount=activeCount+3*K never exceeds capacity.
// Error states select no tasks and must not be treated as convergence.
// All kernels and CUB operations run asynchronously on stream.
void preparePatchPairQueue(
    int count,
    int capacity,
    SurfacePatchPair const* pairs,
    PatchPairDistanceBounds const* bounds,
    SurfacePatchPair* sortedPairs,
    PatchPairDistanceBounds* sortedBounds,
    PatchPairQueueState* state,
    void* storage,
    size_t storageBytes,
    int maxSplits = std::numeric_limits<int>::max(),
    cudaStream_t stream = nullptr,
    Scalar distanceTolerance = 0);

// count and state must come from the preceding prepare call on the same stream.
// Output arrays have state.capacity entries and must not overlap the inputs.
// The first K sorted tasks produce four children each; all other active tasks
// are copied once. No capacity truncation or atomic output reservation occurs.
// New child bounds hold the inherited lower bound and NeedsEvaluation status;
// deferred bounds stay attached to their original region. Evaluate the output
// with evaluatePatchPairDistanceBounds(..., reuseQueueBounds=true) before preparing
// another round. The valid output prefix has state.nextCount entries.
void expandPatchPairQueue(
    int count,
    SurfacePatchPair const* sortedPairs,
    PatchPairDistanceBounds const* sortedBounds,
    SurfacePatchPair* nextPairs,
    PatchPairDistanceBounds* nextBounds,
    PatchPairQueueState const* state,
    cudaStream_t stream = nullptr);
