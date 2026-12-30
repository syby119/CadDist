#include "Gpu/Timer.h"
#include "Gpu/Stream.h"
#include "Gpu/Buffer/Buffer.h"
#include "Gpu/Buffer/PinnedBuffer.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

static_assert(!std::is_copy_constructible_v<gpu::Timer>);
static_assert(!std::is_copy_assignable_v<gpu::Timer>);
static_assert(std::is_nothrow_move_constructible_v<gpu::Timer>);
static_assert(std::is_nothrow_move_assignable_v<gpu::Timer>);
static_assert(std::is_nothrow_destructible_v<gpu::Timer>);
static_assert(!std::is_copy_constructible_v<gpu::Stream>);
static_assert(std::is_nothrow_move_constructible_v<gpu::Stream>);
static_assert(std::is_nothrow_move_assignable_v<gpu::Stream>);
static_assert(!std::is_copy_constructible_v<gpu::Event>);
static_assert(std::is_nothrow_move_constructible_v<gpu::Event>);
static_assert(std::is_nothrow_move_assignable_v<gpu::Event>);
static_assert(!std::is_copy_constructible_v<gpu::Buffer<int>>);
static_assert(std::is_nothrow_move_constructible_v<gpu::Buffer<int>>);
static_assert(std::is_nothrow_move_assignable_v<gpu::Buffer<int>>);
static_assert(!std::is_copy_constructible_v<gpu::PinnedBuffer<int>>);
static_assert(std::is_nothrow_move_constructible_v<gpu::PinnedBuffer<int>>);
static_assert(std::is_nothrow_move_assignable_v<gpu::PinnedBuffer<int>>);
static_assert(gpu::Buffer<int>::extent == std::dynamic_extent);
static_assert(gpu::Buffer<int, 4>::extent == 4);
static_assert(gpu::PinnedBuffer<int, 4>::extent == 4);
static_assert(!std::is_constructible_v<gpu::Buffer<int, 4>, size_t>);
static_assert(!std::is_constructible_v<gpu::PinnedBuffer<int, 4>, size_t>);
static_assert(std::is_same_v<decltype(std::declval<gpu::Buffer<int> const&>().data()), int const*>);
static_assert(divUp(0, 128) == 0);
static_assert(divUp(256, 128) == 2);
static_assert(divUp(257, 128) == 3);
static_assert(divUp(std::numeric_limits<uint64_t>::max(), uint64_t{2}) == (uint64_t{1} << 63));
static_assert(std::is_same_v<decltype(divUp(uint64_t{257}, 128u)), uint64_t>);

static void require(bool condition, char const* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

static __global__ void increment(int* value) {
    ++*value;
}

static void checkBuffers() {
    std::array<int, 4> input{3, 5, 7, 11};
    std::array<int, 4> output{};
    gpu::Buffer<int> device(input.size());
    device.copyFromHost(std::span<int const>(input));
    device.copyToHost(std::span<int>(output));
    require(output == input && device.sizeBytes() == sizeof(input), "Device buffer copy failed");

    int* original = device.data();
    device.reserve(2);
    device.copyToHost(output.data());
    require(
        device.data() == original && device.size() == input.size() && output == input,
        "Retaining device capacity changed storage or contents");
    gpu::Buffer<int> moved(std::move(device));
    require(device.empty() && !device && moved.data() == original, "Device buffer move lost ownership");
    gpu::Buffer<int> assigned(1);
    assigned = std::move(moved);
    require(moved.empty() && assigned.data() == original, "Device buffer move assignment failed");
    auto adopted = gpu::Buffer<int>::adopt(assigned.release(), input.size());
    require(assigned.empty() && adopted.data() == original, "Device buffer release/adopt failed");
    adopted.copyToHost(output.data());
    require(output == input, "Ownership transfer changed device contents");
    adopted.reserve(8);
    require(adopted.size() == 8, "Device buffer growth failed");
    adopted.reallocate(4);
    require(adopted.size() == 4, "Device buffer reallocation failed");
    adopted.reallocate(0);
    require(adopted.empty() && !adopted, "Device buffer zero-size reallocation failed");

    gpu::Buffer<int, 4> fixed;
    fixed.copyFromHost(input.data());
    gpu::Buffer<int, 4> fixedMoved(std::move(fixed));
    require(fixed.empty() && fixedMoved.size() == 4, "Fixed device buffer move failed");
    auto fixedAdopted = gpu::Buffer<int, 4>::adopt(fixedMoved.release());
    fixedAdopted.copyToHost(output.data());
    require(fixedMoved.empty() && output == input, "Fixed device buffer release/adopt failed");
    gpu::Buffer<int, 0> zero;
    gpu::PinnedBuffer<int, 0> pinnedZero;
    require(zero.empty() && pinnedZero.empty(), "Zero-extent buffers allocated storage");

    gpu::PinnedBuffer<int, 4> upload;
    gpu::PinnedBuffer<int, 4> download;
    upload.copyFromHost(std::span<int const>(input));
    gpu::Stream stream(gpu::Stream::Flags::NonBlocking);
    upload.copyToDeviceAsync(std::span<int>(fixedAdopted.data(), fixedAdopted.size()), stream.get());
    increment<<<1, 1, 0, stream.get()>>>(fixedAdopted.data());
    download.copyFromDeviceAsync(std::span<int const>(fixedAdopted.data(), fixedAdopted.size()), stream.get());
    gpu::Event complete(gpu::Event::Flags::DisableTiming);
    complete.record(stream.get());
    complete.synchronize();
    download.copyToHost(std::span<int>(output));
    ++input[0];
    require(complete.isComplete() && output == input, "Pinned asynchronous transfer lost stream ordering");

    gpu::PinnedBuffer<int> pinned(4);
    pinned.copyFromHost(input.data());
    int* pinnedPointer = pinned.data();
    pinned.reserve(2);
    pinned.copyToHost(output.data());
    require(
        pinned.data() == pinnedPointer && pinned.size() == input.size() && output == input,
        "Retaining pinned capacity changed storage or contents");
    cudaPointerAttributes attributes{};
    CHECK_CUDA(cudaPointerGetAttributes(&attributes, pinned.data()));
    require(attributes.type == cudaMemoryTypeHost, "Pinned storage uses the wrong allocator");
    gpu::PinnedBuffer<int> pinnedMoved(std::move(pinned));
    gpu::PinnedBuffer<int> pinnedAssigned(1);
    pinnedAssigned = std::move(pinnedMoved);
    auto pinnedAdopted = gpu::PinnedBuffer<int>::adopt(pinnedAssigned.release(), 4);
    pinnedAdopted.copyToHost(output.data());
    require(
        pinned.empty() && pinnedMoved.empty() && pinnedAssigned.empty() && pinnedAdopted.data() == pinnedPointer &&
            output == input,
        "Pinned ownership transfer failed");
    pinnedAdopted.reserve(8);
    require(pinnedAdopted.size() == 8, "Pinned buffer growth failed");
    pinnedAdopted.reallocate(0);
    require(pinnedAdopted.empty(), "Pinned buffer zero-size reallocation failed");

    bool rejected = false;
    try {
        gpu::Buffer<int> oversized(std::numeric_limits<size_t>::max() / sizeof(int) + 1);
    }
    catch (std::length_error const&) {
        rejected = true;
    }
    require(rejected, "Device buffer accepted an overflowing allocation");
    rejected = false;
    try {
        gpu::PinnedBuffer<int> oversized(std::numeric_limits<size_t>::max() / sizeof(int) + 1);
    }
    catch (std::length_error const&) {
        rejected = true;
    }
    require(rejected, "Pinned buffer accepted an overflowing allocation");
}

static void checkStreamAndEventMoves() {
    gpu::Stream original(gpu::Stream::Flags::NonBlocking);
    cudaStream_t handle = original.get();
    gpu::Stream moved(std::move(original));
    gpu::Stream assigned;
    assigned = std::move(moved);
    require(
        original.get() == nullptr && moved.get() == nullptr && assigned.get() == handle,
        "Stream move did not transfer ownership");
    unsigned int flags = 0;
    CHECK_CUDA(cudaStreamGetFlags(assigned.get(), &flags));
    require((flags & cudaStreamNonBlocking) != 0, "Stream flags changed during move");

    gpu::Event event;
    event.record(assigned.get());
    cudaEvent_t eventHandle = event.get();
    gpu::Event movedEvent(std::move(event));
    gpu::Event assignedEvent;
    assignedEvent = std::move(movedEvent);
    assignedEvent.synchronize();
    require(
        event.get() == nullptr && movedEvent.get() == nullptr && assignedEvent.get() == eventHandle &&
            assignedEvent.isComplete(),
        "Event move failed");

    int least = 0;
    int greatest = 0;
    gpu::Stream::getPriorityRange(least, greatest);
    require(gpu::Stream::tryGetPriorityRange(least, greatest), "Cannot read stream priority range");
    gpu::Stream priority(gpu::Stream::Flags::NonBlocking, greatest);
    CHECK_CUDA(cudaStreamSynchronize(priority.get()));
}

int main() {
    try {
        int evaluations = 0;
        CHECK_CUDA((++evaluations, cudaSuccess));
        require(evaluations == 1, "CUDA call was evaluated more than once");
        bool caught = false;
        try {
            CHECK_CUDA(cudaErrorInvalidValue);
        }
        catch (std::runtime_error const& error) {
            caught = true;
            std::string message = error.what();
            auto code = "error(" + std::to_string(static_cast<int>(cudaErrorInvalidValue)) + ")";
            require(
                message.find("cudaErrorInvalidValue") != std::string::npos && message.find(code) != std::string::npos,
                "CUDA diagnostic does not describe the supplied status");
        }
        require(caught, "CUDA failure did not throw a catchable exception");
        // The logging variant must let cleanup continue without throwing.
        LOG_CUDA(cudaErrorInvalidValue);

        int count = 0;
        auto status = cudaGetDeviceCount(&count);
        if (status != cudaSuccess || count == 0) {
            std::cerr << "CUDA GPU unavailable: " << cudaGetErrorString(status) << '\n';
            return 77;
        }
        gpu::printCudaDeviceName(0);

        checkBuffers();
        checkStreamAndEventMoves();

        gpu::Stream stream(gpu::Stream::Flags::NonBlocking);
        gpu::Buffer<int, 1> value;
        CHECK_CUDA(cudaMemsetAsync(value.data(), 0, value.sizeBytes(), stream.get()));
        {
            gpu::Timer timer;
            timer.tick(stream.get());
            increment<<<1, 1, 0, stream.get()>>>(value.data());
            float first = timer.tock(stream.get());
            increment<<<1, 1, 0, stream.get()>>>(value.data());
            float second = timer.tock(stream.get()); // Chained interval without another tick.
            require(
                std::isfinite(first) && first >= 0 && std::isfinite(second) && second >= 0, "Invalid timer interval");
            require(std::abs(timer.getTotalTime() - first - second) < 1e-6f, "Timer did not accumulate intervals");

            gpu::Timer moved(std::move(timer));
            float accumulated = moved.getTotalTime();
            require(std::abs(accumulated - first - second) < 1e-6f, "Move lost accumulated time");
            increment<<<1, 1, 0, stream.get()>>>(value.data());
            float third = moved.tock(stream.get());
            require(std::abs(moved.getTotalTime() - accumulated - third) < 1e-6f, "Moved timer lost its active events");

            gpu::Timer assigned;
            assigned = std::move(moved); // Must release the destination's previous events.
            assigned.tick(stream.get());
            increment<<<1, 1, 0, stream.get()>>>(value.data());
            assigned.tock(stream.get());
        }
        CHECK_CUDA(cudaGetLastError()); // Moved-from destructors must not destroy null events.
        int result = 0;
        value.copyToHost(&result);
        require(result == 4, "Timer did not wait for work on its nondefault stream");

        caught = false;
        try {
            gpu::Timer timer;
            timer.tick(stream.get());
            CHECK_CUDA(cudaErrorInvalidValue);
        }
        catch (gpu::CudaError const& error) {
            caught = error.code() == cudaErrorInvalidValue;
        }
        require(caught, "CUDA exception did not unwind through timer cleanup");
        CHECK_CUDA(cudaGetLastError());
        std::cout << "GPU support checks passed\n";
    }
    catch (std::exception const& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
