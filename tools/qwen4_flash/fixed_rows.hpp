#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>

// Preallocated for one Qwen4exp context. Call from its single input thread.
// This cache bounds copied rows only. It does not limit the OS file cache.
class FixedRows {
public:
    static constexpr size_t capacity = 4096;
    static constexpr size_t row_bytes = 72;
    static constexpr size_t width = 128;
    static constexpr size_t heads = 16;
    static constexpr size_t max_tokens = 256;
    static constexpr int32_t file_rows = 160003584;
    static_assert(max_tokens * heads == capacity);
    struct Stats { uint64_t hits = 0, misses = 0, evictions = 0; };
    Stats stats{};
    // Lookup returns a stable, original-order compact table for one microbatch.
    // Copying each row to a separate slot avoids aliases if a later id evicts it.
    uint8_t gathered[capacity][row_bytes]{};
    int32_t ids[capacity]{};
    int32_t identity[capacity]{};
    int32_t missing[capacity]{};
    FixedRows() {
        for (int32_t i = 0; i < int32_t(capacity); ++i) identity[i] = i;
        std::fill_n(first, buckets, -1);
        std::fill_n(keys, capacity, -1);
    }
    FixedRows(const FixedRows &) = delete;
    FixedRows & operator=(const FixedRows &) = delete;

    template<typename Prefetch>
    void gather(const void *mapped, int32_t nfile, size_t n, Prefetch prefetch) {
        if (!mapped || nfile <= 0 || !n || n > capacity)
            throw std::invalid_argument("Invalid mapped table or batch size");
        size_t count = 0;
        for (size_t i = 0; i < n; ++i) {
            if (ids[i] < 0 || ids[i] >= nfile) throw std::out_of_range("Row outside table");
            if (find(ids[i]) < 0) missing[count++] = ids[i];
        }
        if (count) {
            std::sort(missing, missing + count);
            count = size_t(std::unique(missing, missing + count) - missing);
            prefetch(missing, count);
        }
        for (size_t i = 0; i < n; ++i) {
            const int32_t id = ids[i];
            int32_t s = find(id);
            if (s >= 0) {
                ++stats.hits;
                unlink(s);
            } else {
                ++stats.misses;
                if (used == int32_t(capacity)) {
                    ++stats.evictions;
                    s = oldest;
                    unlink(s);
                    int32_t *item = &first[bucket(keys[s])];
                    while (*item != s) item = &chain[*item];
                    *item = chain[s];
                } else {
                    s = used++;
                }
                keys[s] = id;
                chain[s] = first[bucket(id)];
                first[bucket(id)] = s;
                std::memcpy(rows[s], static_cast<const uint8_t *>(mapped) + size_t(id) * row_bytes, row_bytes);
            }
            prev[s] = newest;
            next[s] = -1;
            if (newest >= 0) next[newest] = s;
            else oldest = s;
            newest = s;
            std::memcpy(gathered[i], rows[s], row_bytes);
        }
    }
private:
    static constexpr size_t buckets = capacity * 2;
    int32_t first[buckets]{}, keys[capacity]{}, chain[capacity]{};
    int32_t prev[capacity]{}, next[capacity]{};
    int32_t oldest = -1, newest = -1, used = 0;
    uint8_t rows[capacity][row_bytes]{};
    static size_t bucket(int32_t id) { return (uint64_t(uint32_t(id) * 2654435761u) * buckets) >> 32; }
    int32_t find(int32_t id) const {
        for (int32_t i = first[bucket(id)]; i >= 0; i = chain[i])
            if (keys[i] == id) return i;
        return -1;
    }
    void unlink(int32_t s) {
        if (prev[s] < 0) oldest = next[s];
        else next[prev[s]] = next[s];
        if (next[s] < 0) newest = prev[s];
        else prev[next[s]] = prev[s];
    }
};
