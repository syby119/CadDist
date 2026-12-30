#include "GlobalDistanceTaskBacklog.h"

#include <algorithm>
#include <limits>

static bool farther(GlobalDistanceTaskBatch const& a, GlobalDistanceTaskBatch const& b) {
    return a.lowerBound > b.lowerBound;
}

GlobalDistanceTaskBatch& GlobalDistanceTaskBacklog::nextBatch() {
    if (m_count == m_batches.size()) {
        m_batches.emplace_back();
    }
    return m_batches[m_count];
}

void GlobalDistanceTaskBacklog::push() {
    m_pairCount += m_batches[m_count].size();
    ++m_count;
    std::push_heap(m_batches.begin(), m_batches.begin() + m_count, farther);
}

void GlobalDistanceTaskBacklog::save(std::span<GlobalDistanceTask const> records) {
    auto& batch = nextBatch();
    batch.records.assign(records.begin(), records.end());
    batch.pageBegin = batch.pageEnd = 0;
    batch.lowerBound = std::numeric_limits<Scalar>::infinity();
    for (auto const& record : records) {
        batch.lowerBound = std::min(batch.lowerBound, record.bounds.lowerBound);
    }
    push();
}

void GlobalDistanceTaskBacklog::savePage(uint64_t begin, uint64_t end, Scalar lower) {
    auto& batch = nextBatch();
    batch.records.clear();
    batch.lowerBound = lower;
    batch.pageBegin = begin;
    batch.pageEnd = end;
    push();
}

void GlobalDistanceTaskBacklog::pop() {
    m_pairCount -= front().size();
    std::pop_heap(m_batches.begin(), m_batches.begin() + m_count, farther);
    --m_count;
}

void GlobalDistanceTaskBacklog::clear() noexcept {
    m_count = 0;
    m_pairCount = 0;
}
