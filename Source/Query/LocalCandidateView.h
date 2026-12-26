#pragma once

// Device arrays borrowed from the last BVTT frontier. They remain valid until
// the workspace is reserved, queried again or destroyed.
struct LocalCandidateView {
    int const* nodeIndicesA = nullptr;
    int const* nodeIndicesB = nullptr;
    int leafPairCount = 0;

    // Leaf pair i uses slots 4*i + offsetA + 2*offsetB. Padding is -1.
    float const* patchLowerBoundsSquared = nullptr;
};
