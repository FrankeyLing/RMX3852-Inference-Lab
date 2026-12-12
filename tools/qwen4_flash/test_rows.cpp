#include "fixed_rows.hpp"
#include <cassert>
#include <cstdio>
#include <list>
#include <memory>
#include <random>
#include <unordered_map>
#include <vector>

int main() {
    auto test = std::make_unique<FixedRows>();
    constexpr int32_t total = 16385;
    std::vector<uint8_t> table(total * FixedRows::row_bytes);
    std::mt19937 rng(123456);
    for (auto & x : table) x = uint8_t(rng());
    std::list<int> lru;
    std::unordered_map<int, std::list<int>::iterator> index;
    uint64_t hits = 0, misses = 0, evictions = 0;
    for (int batch = 0; batch < 256; ++batch) {
        const size_t n = batch < 3 ? 4096 : 16 * (1 + rng() % 256);
        for (size_t i = 0; i < n; ++i) {
            test->ids[i] = batch == 0 ? int(i) : batch == 1 ? 0 :
                batch == 2 ? int((i + 4095) % 8191) : int(rng() % (batch%3 ? total : 56));
        }
        test->gather(table.data(), total, n, [&](const int32_t *missing, size_t size) {
            for (size_t i = 0; i < size; ++i) {
                assert(!index.count(missing[i]));
                if (i) assert(missing[i-1] < missing[i]);
            }
        });
        for (size_t i = 0; i < n; ++i) {
            int id = test->ids[i];
            assert(test->identity[i] == int(i));
            assert(!std::memcmp(test->gathered[i], table.data() + id * FixedRows::row_bytes, FixedRows::row_bytes));
            auto it = index.find(id);
            if (it != index.end()) {
                ++hits;
                lru.erase(it->second);
            } else {
                ++misses;
                if (lru.size() == FixedRows::capacity) {
                    ++evictions;
                    index.erase(lru.back());
                    lru.pop_back();
                }
            }
            lru.push_front(id);
            index[id] = lru.begin();
        }
        assert(hits == test->stats.hits && misses == test->stats.misses && evictions == test->stats.evictions);
    }
    auto none = [](const int32_t *, size_t) { assert(false); };
    try { test->gather(table.data(), total, 4097, none); assert(false); }
    catch (const std::invalid_argument &) {}
    for (int32_t bad : {-1, total}) {
        test->ids[0] = bad;
        try { test->gather(table.data(), total, 1, none); assert(false); }
        catch (const std::out_of_range &) {}
    }
    std::printf("PASS batches=256 row_bytes=72 capacity=4096 preallocated_bytes=%zu hits=%llu misses=%llu evictions=%llu\n",
        sizeof(FixedRows), (unsigned long long)hits, (unsigned long long)misses, (unsigned long long)evictions);
}
