#pragma once

#include "BernsteinMap.h"

// Two curved sides from a common tip. Reversal swaps s and t, preserving s+t.
struct CPatch {
    BernsteinMap map;
    uint32_t face;
    bool reversed;

    __host__ __device__ double2 uv(double s, double t) const noexcept {
        return map.evaluate(s + t, reversed ? s : t);
    }
};
