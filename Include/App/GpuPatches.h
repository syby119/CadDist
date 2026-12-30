#pragma once

#include "Geometry/CPatch.h"
#include "Geometry/HPatch.h"
#include "Geometry/TPatch.h"
#include "Gpu/Buffer/Buffer.h"

struct CadUntrimModel;

// Device maps use forward coordinates for both face orientations. Swapping
// s and t preserves the reference triangle and its image for distance queries.
// Keep this owner alive until all kernels using its patch arrays have completed.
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
