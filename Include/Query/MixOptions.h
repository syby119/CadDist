#pragma once

#include "Type.h"

#include <limits>

struct MixOptions {
    // Maximum distance error divided by the larger model root-box diagonal.
    Scalar relativeTolerance = Scalar(1e-6);

    // Maximum resident GPU tasks. Adaptive mode starts with min(262144, limit)
    // and uses this limit when the initial candidate count exceeds that size.
    int queueCapacity = 2621440;
    bool adaptiveQueueCapacity = true;
    // Total subdivision expansion waves across all resident and resumed batches.
    int maxIterations = 1000;
    int maxSplitsPerIteration = std::numeric_limits<int>::max();
    int fwIterations = 50;
};
