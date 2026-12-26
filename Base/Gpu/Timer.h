#pragma once

#include <cuda_runtime.h>

#include <utility>

#include "Gpu/Event.h"
#include "Gpu/Utility.h"

namespace gpu {

class Timer {
public:
    Timer() = default;
    ~Timer() noexcept = default;

    Timer(Timer&& other) noexcept
        : m_startEvent{std::move(other.m_startEvent)}
        , m_stopEvent{std::move(other.m_stopEvent)}
        , m_totalTimeSeconds{std::exchange(other.m_totalTimeSeconds, 0.0f)} {}

    Timer& operator=(Timer&& other) noexcept {
        if (this != &other) {
            m_startEvent = std::move(other.m_startEvent);
            m_stopEvent = std::move(other.m_stopEvent);
            m_totalTimeSeconds = std::exchange(other.m_totalTimeSeconds, 0.0f);
        }

        return *this;
    }

    void tick(cudaStream_t stream = nullptr) {
        m_startEvent.record(stream);
    }

    float tock(cudaStream_t stream = nullptr) {
        m_stopEvent.record(stream);
        m_stopEvent.synchronize();

        float elapsedMilliseconds = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&elapsedMilliseconds, m_startEvent.get(), m_stopEvent.get()));

        float const elapsedSeconds = elapsedMilliseconds / 1000.0f;
        m_totalTimeSeconds += elapsedSeconds;

        // The stop event becomes the start event for the next interval.
        std::swap(m_startEvent, m_stopEvent);

        return elapsedSeconds;
    }

    [[nodiscard]] float getTotalTime() const noexcept {
        return m_totalTimeSeconds;
    }

private:
    Event m_startEvent;
    Event m_stopEvent;
    float m_totalTimeSeconds{0.0};
};

} // namespace gpu
