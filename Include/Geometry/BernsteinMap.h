#pragma once

#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

// A non-owning view of one homogeneous UV map. The rows must be accessible
// in the address space where evaluate() runs.
struct BernsteinMap {
    struct Row {
        double3 base;  // X, Y, W
        double3 delta; // Dx, Dy, Dw
    };

    Row const* rows;
    uint32_t count;

    __host__ __device__ double2 evaluate(double x, double y) const noexcept {
        if (!rows || !count || !(x >= 0 && x <= 1)) {
            return {NAN, NAN};
        }

        double3 sum{};
        auto add = [&](uint32_t i, double weight) {
            auto const& row = rows[i];
            sum.x += weight * ::fma(y, row.delta.x, row.base.x);
            sum.y += weight * ::fma(y, row.delta.y, row.base.y);
            sum.z += weight * ::fma(y, row.delta.z, row.base.z);
        };

        // Start at the largest Bernstein basis value. Its common scale cancels
        // on projection, so both recurrences use bounded weights and O(1) space.
        uint32_t peak = x == 1 ? count - 1 : static_cast<uint32_t>(x * count);
        add(peak, 1);
        if (x > 0 && x < 1) {
            double weight = 1;
            for (uint32_t i = peak; i > 0; --i) {
                weight *= ((1 - x) * i) / (x * (count - i));
                add(i - 1, weight);
            }
            weight = 1;
            for (uint32_t i = peak + 1; i < count; ++i) {
                weight *= (x * (count - i)) / ((1 - x) * i);
                add(i, weight);
            }
        }
        return {sum.x / sum.z, sum.y / sum.z};
    }
};
