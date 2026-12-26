#pragma once

#include "SurfaceDistanceWitness.h"

#include <cmath>
#include <cstdint>
#include <limits>

enum class DistanceStatus : int {
    Converged,
    IterationLimit,
    CapacityLimit,
    SplitBudgetLimit,
    PrecisionLimit,
    InvalidInput,
    NumericalFailure
};

inline char const* distanceStatusName(DistanceStatus status) noexcept {
    switch (status) {
    case DistanceStatus::Converged:
        return "Converged";
    case DistanceStatus::IterationLimit:
        return "IterationLimit";
    case DistanceStatus::CapacityLimit:
        return "CapacityLimit";
    case DistanceStatus::SplitBudgetLimit:
        return "SplitBudgetLimit";
    case DistanceStatus::PrecisionLimit:
        return "PrecisionLimit";
    case DistanceStatus::InvalidInput:
        return "InvalidInput";
    case DistanceStatus::NumericalFailure:
        return "NumericalFailure";
    }

    return "Unknown";
}

// The interval covers the saved UV triangles on the NURBS surfaces.
// IBrep2 does not encode the original trim curves.
struct MixResult {
    // Squared separation of the returned surface points. The point pair is
    // unordered with respect to the original input files.
    Scalar distanceSquared = std::numeric_limits<Scalar>::infinity();
    Scalar3 pointA{NAN, NAN, NAN};
    Scalar3 pointB{NAN, NAN, NAN};

    // Certified interval endpoints use distance units, not squared distance.
    Scalar lowerBound = 0;
    Scalar upperBound = std::numeric_limits<Scalar>::infinity();

    // Internal patch-coordinate provenance, retained for diagnostics.
    SurfaceDistanceWitness closest{};

    Scalar modelScale = 0;
    Scalar distanceTolerance = 0;

    // Initial candidates are counted in 64 bits and generated in bounded pages.
    uint64_t initialPairCount = 0;
    // Remaining represented tasks include resident, saved and implicit work.
    uint64_t activePairCount = 0;
    // First-pass initial pages, followed by regenerated unresolved pages.
    uint64_t initialBatchCount = 0;
    uint64_t replayedBatchCount = 0;
    // Bounded initial host cache; at most queueCapacity compact records.
    uint64_t cachedInitialPairCount = 0;
    // Cumulative adaptive records saved to the host, and current deferred work.
    uint64_t spilledPairCount = 0;
    uint64_t pendingPairCount = 0;

    // Queue occupancy excludes the four-child scratch buffer for tiny capacities.
    int peakResidentPairCount = 0;

    int iterations = 0;
    int queueCapacity = 0;
    int invalidCount = 0;
    int precisionCount = 0;

    bool initialGuessAccepted = false;
    Scalar initialGuessDistance = std::numeric_limits<Scalar>::infinity();
    Scalar initialUpperBound = std::numeric_limits<Scalar>::infinity();

    // Kept for existing benchmark readers. Mix never submits a separate shortlist.
    uint64_t localSeedPairCount = 0;
    uint64_t localSeedPrunedCount = 0;
    uint64_t localSeedEvaluatedCount = 0;

    uint64_t localInputPairCount = 0;
    uint64_t reusedLocalPairCount = 0;
    uint64_t recoveredPairCount = 0; // Legacy complement counter, always zero for Mix.
    uint64_t certifiedExcludedPairCount = 0;
    bool localCoverageVerified = false;
    bool localPruningInherited = false;
    uint64_t inheritedExcludedPairCount = 0;

    // CPU steady-clock milliseconds. Mix fills Local and adds the two disjoint
    // stage intervals; application logging and dispatch are outside their sum.
    float localTimeMs = 0;
    float globalTimeMs = 0;
    // CUDA-event intervals are separate diagnostics and must not be added to
    // CPU wall-clock intervals, including on virtualized CUDA hosts.
    float localGpuTimeMs = 0;
    float globalGpuTimeMs = 0;
    bool localInitializationFailed = false;

    float totalTimeMs = 0;
    DistanceStatus status = DistanceStatus::InvalidInput;
};
