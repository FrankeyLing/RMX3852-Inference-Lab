#pragma once

#include <atomic>
#include <cstdint>

namespace cb_attention {
// The session processes one request at a time. Reset between requests only.
// These counters publish no tensor data and require no device synchronization.
class Usage {
    std::atomic<int> peaks[2]{};
    std::atomic<uint64_t> steps{0};
public:
    void reset() {
        for (auto & peak : peaks) peak.store(0, std::memory_order_relaxed);
        steps.store(0, std::memory_order_relaxed);
    }
    int peak(bool joint) const {
        return peaks[joint].load(std::memory_order_relaxed);
    }
    uint64_t joint_steps() const {
        return steps.load(std::memory_order_relaxed);
    }
    // Called once per engine after every enabled engine has finished the graph.
    void record(bool joint, int layers) {
        if (layers <= 0) return;
        auto & peak = peaks[joint];
        int previous = peak.load(std::memory_order_relaxed);
        while (previous < layers &&
               !peak.compare_exchange_weak(previous, layers, std::memory_order_relaxed)) {}
        if (joint) steps.fetch_add(1, std::memory_order_relaxed);
    }
};
} // namespace cb_attention
