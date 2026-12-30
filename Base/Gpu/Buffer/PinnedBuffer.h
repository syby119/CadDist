#pragma once

#include "Gpu/Buffer/BasicBuffer.h"

namespace gpu {

template <typename T, size_t Extent = std::dynamic_extent>
using PinnedBuffer = detail::BasicBuffer<T, Extent, cudaMemoryTypeHost>;

} // namespace gpu
