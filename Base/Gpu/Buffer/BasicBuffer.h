#pragma once

#include <cstddef>
#include <limits>
#include <span>
#include <stdexcept>
#include <utility>

#include "Gpu/Buffer/BufferStorage.h"
#include "Gpu/Utility.h"

namespace gpu::detail {

// Device and pinned host memory share ownership and extent rules. Only
// pinned host buffers can queue asynchronous copies to and from the GPU.
template <typename T, size_t Extent, cudaMemoryType Memory>
class BasicBuffer {
    static_assert(Memory == cudaMemoryTypeDevice || Memory == cudaMemoryTypeHost);
    static constexpr bool pinned = Memory == cudaMemoryTypeHost;
    using Storage = BufferStorage<T, Extent>;

public:
    static constexpr size_t extent = Extent;

    BasicBuffer() noexcept
        requires(Extent == std::dynamic_extent)
    = default;

    BasicBuffer() noexcept(Extent == 0)
        requires(Extent != std::dynamic_extent)
        : m_storage{allocate(Extent)} {}

    explicit BasicBuffer(size_t count)
        requires(Extent == std::dynamic_extent)
        : m_storage{allocate(count), count} {}

    BasicBuffer(BasicBuffer&& other) noexcept
        : m_storage{std::exchange(other.m_storage, {})} {}

    ~BasicBuffer() noexcept {
        if (m_storage.data) {
            if constexpr (pinned) {
                LOG_CUDA(cudaFreeHost(m_storage.data));
            }
            else {
                LOG_CUDA(cudaFree(m_storage.data));
            }
        }
    }

    BasicBuffer& operator=(BasicBuffer&& other) noexcept {
        if (this != &other) {
            BasicBuffer temporary(std::move(other));
            swap(temporary);
        }

        return *this;
    }

    explicit operator bool() const noexcept {
        return m_storage.data != nullptr;
    }

    T* data() noexcept {
        return m_storage.data;
    }

    T const* data() const noexcept {
        return m_storage.data;
    }

    constexpr size_t size() const noexcept {
        return m_storage.size();
    }

    constexpr size_t sizeBytes() const noexcept {
        return size() * sizeof(T);
    }

    constexpr bool empty() const noexcept {
        return size() == 0;
    }

    void reallocate(size_t count)
        requires(Extent == std::dynamic_extent)
    {
        if (count != size()) {
            BasicBuffer temporary(count);
            swap(temporary);
        }
    }

    // Scratch storage keeps its allocation for smaller requests. Like
    // reallocate(), growing discards the old contents.
    void reserve(size_t count)
        requires(Extent == std::dynamic_extent)
    {
        if (count > size()) {
            reallocate(count);
        }
    }

    void copyFromHost(T const* src) {
        copyFromHost(std::span<T const>(src, size()));
    }

    void copyFromHost(std::span<T const> src) {
        CHECK_CUDA(
            cudaMemcpy(data(), src.data(), src.size_bytes(), pinned ? cudaMemcpyHostToHost : cudaMemcpyHostToDevice));
    }

    void copyToHost(T* dst) {
        copyToHost(std::span<T>(dst, size()));
    }

    void copyToHost(std::span<T> dst) {
        CHECK_CUDA(
            cudaMemcpy(dst.data(), data(), dst.size_bytes(), pinned ? cudaMemcpyHostToHost : cudaMemcpyDeviceToHost));
    }

    // Both allocations must outlive the queued transfer.
    void copyFromDeviceAsync(T const* src, cudaStream_t stream = nullptr)
        requires(pinned)
    {
        copyFromDeviceAsync(std::span<T const>(src, size()), stream);
    }

    void copyFromDeviceAsync(std::span<T const> src, cudaStream_t stream = nullptr)
        requires(pinned)
    {
        CHECK_CUDA(cudaMemcpyAsync(data(), src.data(), src.size_bytes(), cudaMemcpyDeviceToHost, stream));
    }

    void copyToDeviceAsync(T* dst, cudaStream_t stream = nullptr)
        requires(pinned)
    {
        copyToDeviceAsync(std::span<T>(dst, size()), stream);
    }

    void copyToDeviceAsync(std::span<T> dst, cudaStream_t stream = nullptr)
        requires(pinned)
    {
        CHECK_CUDA(cudaMemcpyAsync(dst.data(), data(), dst.size_bytes(), cudaMemcpyHostToDevice, stream));
    }

    static BasicBuffer adopt(T* ptr, size_t count) noexcept
        requires(Extent == std::dynamic_extent)
    {
        return BasicBuffer{Storage{ptr, count}};
    }

    static BasicBuffer adopt(T* ptr) noexcept
        requires(Extent != std::dynamic_extent)
    {
        return BasicBuffer{Storage{ptr}};
    }

    T* release() noexcept {
        return std::exchange(m_storage, {}).data;
    }

    void swap(BasicBuffer& other) noexcept {
        std::swap(m_storage, other.m_storage);
    }

    friend void swap(BasicBuffer& a, BasicBuffer& b) noexcept {
        a.swap(b);
    }

private:
    explicit BasicBuffer(Storage storage) noexcept
        : m_storage{storage} {}

    static T* allocate(size_t count) {
        if (count == 0) {
            return nullptr;
        }

        if (count > std::numeric_limits<size_t>::max() / sizeof(T)) {
            throw std::length_error(
                pinned ? "CUDA pinned buffer size overflows size_t" : "CUDA buffer size overflows size_t");
        }

        T* ptr{};
        if constexpr (pinned) {
            CHECK_CUDA(cudaMallocHost(&ptr, count * sizeof(T)));
        }
        else {
            CHECK_CUDA(cudaMalloc(&ptr, count * sizeof(T)));
        }
        return ptr;
    }

private:
    Storage m_storage{};
};

} // namespace gpu::detail
