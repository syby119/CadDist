#pragma once

#include "BernsteinMap.h"

// One curved edge opposite the apex. In forward order t selects the
// Bernstein basis and s advances along the linear direction.
struct HPatch {
    BernsteinMap map;
    uint32_t face;
    bool reversed;

    __host__ __device__ double2 uv(double s, double t) const noexcept {
        return reversed ? map.evaluate(s, t) : map.evaluate(t, s);
    }
};
