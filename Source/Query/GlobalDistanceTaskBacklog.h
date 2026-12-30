#pragma once

#include "Distance/PatchPairRefinement.cuh"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

// Keep a search region and its evaluated bounds together during transfers.
struct GlobalDistanceTask {
    SurfacePatchPair pair;
    PatchPairDistanceBounds bounds;
};

// An implicit page is regenerated from [pageBegin, pageEnd). A materialized
// batch stores its tasks directly and has an empty page range.
struct GlobalDistanceTaskBatch {
    std::vector<GlobalDistanceTask> records;
    Scalar lowerBound = 0;
    uint64_t pageBegin = 0;
    uint64_t pageEnd = 0;

    bool isPage() const noexcept {
        return pageBegin != pageEnd;
    }

    uint64_t size() const noexcept {
        return isPage() ? pageEnd - pageBegin : records.size();
    }
};

class GlobalDistanceTaskBacklog {
public:
    bool empty() const noexcept {
        return m_count == 0;
    }

    uint64_t pairCount() const noexcept {
        return m_pairCount;
    }

    GlobalDistanceTaskBatch const& front() const {
        return m_batches.front();
    }

    void save(std::span<GlobalDistanceTask const> records);
    void savePage(uint64_t begin, uint64_t end, Scalar lower);
    void pop();
    void clear() noexcept;

private:
    GlobalDistanceTaskBatch& nextBatch();
    void push();

    // The active prefix is a min-heap by lower bound. Popped slots retain
    // their vector allocations for the next spill or query.
    std::vector<GlobalDistanceTaskBatch> m_batches;
    size_t m_count = 0;
    uint64_t m_pairCount = 0;
};
