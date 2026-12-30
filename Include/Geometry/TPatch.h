#pragma once

#include <cuda_runtime.h>
#include <cstdint>

// Three straight UV edges with vertices in forward (P, A, B) order.
struct TPatch {
    double2 vertices[3];
    uint32_t face;

    __host__ __device__ double2 uv(double s, double t) const noexcept {
        double p = 1 - (s + t);
        return {
            p * vertices[0].x + s * vertices[1].x + t * vertices[2].x,
            p * vertices[0].y + s * vertices[1].y + t * vertices[2].y
        };
    }
};
