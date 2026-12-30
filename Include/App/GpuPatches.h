#pragma once

#include "Geometry/CPatch.h"
#include "Geometry/HPatch.h"
#include "Geometry/TPatch.h"
#include "Gpu/Buffer/Buffer.h"

struct CadUntrimModel;

// Owns the device UV maps and their shared coefficient allocation. Keep this
// object alive until all kernels using its patch arrays have completed.
class GpuPatches {
public:
    explicit GpuPatches(CadUntrimModel const& model);

    gpu::Buffer<CPatch> const& cPatches() const noexcept {
        return m_cPatches;
    }

    gpu::Buffer<HPatch> const& hPatches() const noexcept {
        return m_hPatches;
    }

    gpu::Buffer<TPatch> const& tPatches() const noexcept {
        return m_tPatches;
    }

private:
    gpu::Buffer<BernsteinMap::Row> m_coefficients;
    gpu::Buffer<CPatch> m_cPatches;
    gpu::Buffer<HPatch> m_hPatches;
    gpu::Buffer<TPatch> m_tPatches;
};
