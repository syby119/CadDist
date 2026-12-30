#pragma once

#include <cuda_runtime.h>
#include <cstdint>

// Three straight UV edges with vertices in forward (P, A, B) order.
struct TPatch {
    double2 vertices[3];
    uint32_t face;
    bool reversed;

    __host__ __device__ double2 uv(double s, double t) const noexcept {
        double p = 1 - (s + t);
        double a = reversed ? t : s;
        double b = reversed ? s : t;
        return {
            p * vertices[0].x + a * vertices[1].x + b * vertices[2].x,
            p * vertices[0].y + a * vertices[1].y + b * vertices[2].y
        };
    }
};
