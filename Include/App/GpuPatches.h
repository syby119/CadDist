#pragma once

#include "Geometry/CPatch.h"
#include "Geometry/HPatch.h"
#include "Geometry/TPatch.h"
#include "Gpu/Buffer/Buffer.h"

#include <memory>
#include <vector>

struct CadUntrimModel;

// Device maps use forward coordinates for both face orientations. Swapping
// s and t preserves the reference triangle and its image for distance queries.
// The tagged pointers and Bernstein rows stay valid for the lifetime of this owner.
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
    std::vector<uint64_t> uploadSurfaces(CadUntrimModel const& model);

    // Host ownership only. Each GGM type supplies its own device allocation deleter.
    using OwnedSurface = std::unique_ptr<void, void (*)(void*)>;
    std::vector<OwnedSurface> m_surfaces;
    gpu::Buffer<BernsteinMap::Row> m_coefficients;
    gpu::Buffer<CPatch> m_cPatches;
    gpu::Buffer<HPatch> m_hPatches;
    gpu::Buffer<TPatch> m_tPatches;
};
