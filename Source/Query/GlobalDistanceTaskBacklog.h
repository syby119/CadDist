#pragma once

#include "Distance/PatchPairRefinement.cuh"

#include <cstddef>
#include <cstdint>
#include <vector>

// Keep a search region and its evaluated bounds together during transfers.
struct GlobalDistanceTask {
    SurfacePatchPair pair;
    PatchPairDistanceBounds bounds;
};

struct GlobalDistanceTaskBatch {
    std::vector<GlobalDistanceTask> records;
    Scalar lowerBound;

    uint64_t pageBegin = 0;
    uint64_t pageEnd = 0;
    bool initialPage = false;

    uint64_t size() const;
};

// Host backlog for implicit candidate pages and spilled adaptive search regions.
// Batches retain their record capacity when recycled or cleared between queries.
class GlobalDistanceTaskBacklog {
public:
    bool empty() const noexcept;
    GlobalDistanceTaskBatch const& front() const;
    GlobalDistanceTaskBatch& operator[](size_t index);
    void save(GlobalDistanceTask const* records, int count);
    void savePage(uint64_t begin, uint64_t end, Scalar lower);
    size_t pop();
    void recycle(size_t index) noexcept;
    void clear() noexcept;

private:
    struct Compare {
        GlobalDistanceTaskBacklog const* owner;
        bool operator()(size_t a, size_t b) const;
    };
    Compare compare() const;
    size_t acquire();
    void push(size_t index);

    std::vector<GlobalDistanceTaskBatch> m_entries;

    std::vector<size_t> m_heap;
    std::vector<size_t> m_free;
};
