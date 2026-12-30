#pragma once

#include <cuda_runtime.h>
#include <GGM/Common/SurfaceType.h>
#include <cstdint>

// All three patch families use bits 63..60 for the type and 59..0 for the device pointer.
// Only pointers that fit in 60 bits can be packed.
template <class Surface>
__host__ __device__ uint64_t packSurface(Surface const* ptr) noexcept {
    constexpr ggm::SurfaceType type = Surface::type;
    return (static_cast<uint64_t>(type) << 60) | reinterpret_cast<uint64_t>(ptr);
}

__host__ __device__ constexpr ggm::SurfaceType surfaceType(uint64_t surface) noexcept {
    return static_cast<ggm::SurfaceType>(surface >> 60);
}

// Use the type selected by surfaceType(), or omit T to get the untyped address.
template <class T = void>
__host__ __device__ T const* surfacePointer(uint64_t surface) noexcept {
    return reinterpret_cast<T const*>(surface & 0x0FFF'FFFF'FFFF'FFFFULL);
}
