#include "GlobalDistanceTaskBacklog.h"
#include <algorithm>

// Host-side overflow ownership is separate from CUDA query scheduling.
uint64_t GlobalDistanceTaskBatch::size() const {
    return initialPage ? pageEnd - pageBegin : records.size();
}

bool GlobalDistanceTaskBacklog::empty() const noexcept {
    return m_heap.empty();
}

GlobalDistanceTaskBatch const& GlobalDistanceTaskBacklog::front() const {
    return m_entries[m_heap.front()];
}

GlobalDistanceTaskBatch& GlobalDistanceTaskBacklog::operator[](size_t index) {
    return m_entries[index];
}

void GlobalDistanceTaskBacklog::save(GlobalDistanceTask const* records, int count) {
    size_t index = acquire();
    auto& batch = m_entries[index];
    batch.records.assign(records, records + count);
    batch.lowerBound = std::numeric_limits<Scalar>::infinity();
    for (auto const& record : batch.records) {
        batch.lowerBound = std::min(batch.lowerBound, record.bounds.lowerBound);
    }
    push(index);
}

void GlobalDistanceTaskBacklog::savePage(uint64_t begin, uint64_t end, Scalar lower) {
    size_t index = acquire();
    auto& batch = m_entries[index];
    batch.lowerBound = lower;
    batch.pageBegin = begin;
    batch.pageEnd = end;
    batch.initialPage = true;
    push(index);
}

size_t GlobalDistanceTaskBacklog::pop() {
    std::pop_heap(m_heap.begin(), m_heap.end(), compare());
    size_t index = m_heap.back();
    m_heap.pop_back();
    return index;
}

void GlobalDistanceTaskBacklog::recycle(size_t index) noexcept {
    m_entries[index].records.clear();
    m_free.push_back(index); // acquire reserves enough for every entry.
}

void GlobalDistanceTaskBacklog::clear() noexcept {
    m_heap.clear();
    m_free.clear();
    for (size_t i = 0; i < m_entries.size(); ++i) {
        recycle(i);
    }
}

bool GlobalDistanceTaskBacklog::Compare::operator()(size_t a, size_t b) const {
    return owner->m_entries[a].lowerBound > owner->m_entries[b].lowerBound;
}

GlobalDistanceTaskBacklog::Compare GlobalDistanceTaskBacklog::compare() const {
    return {this};
}

size_t GlobalDistanceTaskBacklog::acquire() {
    size_t index;
    if (m_free.empty()) {
        if (m_free.capacity() <= m_entries.size()) {
            m_free.reserve(std::max(size_t{1}, 2 * m_free.capacity()));
        }
        index = m_entries.size();
        m_entries.emplace_back();
    }
    else {
        index = m_free.back();
        m_free.pop_back();
    }
    auto& batch = m_entries[index];
    batch.records.clear();
    batch.initialPage = false;
    batch.pageBegin = batch.pageEnd = 0;
    return index;
}

void GlobalDistanceTaskBacklog::push(size_t index) {
    m_heap.push_back(index);
    std::push_heap(m_heap.begin(), m_heap.end(), compare());
}
