#pragma once

#include "Gpu/Buffer/BasicBuffer.h"

namespace gpu {

template <typename T, size_t Extent = std::dynamic_extent>
using Buffer = detail::BasicBuffer<T, Extent, cudaMemoryTypeDevice>;

} // namespace gpu
