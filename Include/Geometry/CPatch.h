#pragma once

#include "BernsteinMap.h"
#include "PatchCommon.h"

// Two curved sides from a common tip. The Bernstein parameter is s+t.
struct CPatch {
    BernsteinMap map;
    uint64_t surface;

    __host__ __device__ double2 uv(double s, double t) const noexcept {
        return map.evaluate(s + t, t);
    }
};
