#pragma once

#include "BernsteinMap.h"
#include "PatchCommon.h"

// One curved edge opposite the apex. Parameter t selects the Bernstein
// basis and s advances along the linear direction.
struct HPatch {
    BernsteinMap map;
    uint64_t surface;

    __host__ __device__ double2 uv(double s, double t) const noexcept {
        return map.evaluate(t, s);
    }
};
