// Build with the patched Strata expert_cache.cpp and vmm.cpp on gfx906.
#include "strata/core/expert_cache.hpp"
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>

using namespace strata::core;
using Clock = std::chrono::steady_clock;
static constexpr int slots = 96, bytes = 1024 * 1024;

static void check(bool ok, const std::string& error) {
    if (!ok) {
        std::fprintf(stderr, "%s\n", error.c_str());
        std::exit(1);
    }
}
static void gpu(cudaError_t code) {
    check(code == cudaSuccess, cudaGetErrorString(code));
}
static double ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

int main() {
    void* buffer = nullptr;
    gpu(cudaHostAlloc(&buffer, size_t(slots) * bytes, cudaHostAllocDefault));
    auto* data = static_cast<uint8_t*>(buffer);
    for (size_t i = 0; i < size_t(slots) * bytes; ++i)
        data[i] = uint8_t(i * 17 + (i >> 12) + (i >> 20));
    ExpertCache cache;
    std::string error;
    std::puts("streams,event,round,enqueue_ms,total_ms,verified_slots");
    for (int streams : {1, 3}) {
        check(setenv("STRATA_REFILL_STREAMS", streams == 1 ? "1" : "3", 1) == 0, "setenv");
        check(cache.open(slots, 1, slots, bytes, error), error);
        for (int round = 0; round < 8; ++round) {
            for (int arm = 0; arm < 2; ++arm) {
                int event = arm ^ (round & 1);
                check(setenv("STRATA_GFX906_REFILL_EVENT", event ? "1" : "0", 1) == 0, "setenv");
                for (int i = 0; i < slots; ++i)
                    gpu(cudaMemsetAsync(cache.device_slot(i), 0xa5, bytes, nullptr));
                const auto start = Clock::now();
                for (int i = 0; i < slots; ++i) {
                    const auto* src = data + ((i + round + arm) % slots) * bytes;
                    if (i & 1) {
                        BlobPart parts[] = {{src, bytes/2, 0}, {src+bytes/2, bytes/2, bytes/2}};
                        check(cache.fill_slot_queued_parts(i, parts, 2, error), error);
                    } else {
                        check(cache.fill_slot_queued(i, src, error), error);
                    }
                }
                const auto queued = Clock::now();
                check(cache.sync_queued(error), error);
                const auto done = Clock::now();
                check(cache.test_streams() == streams, "unexpected fallback in stream creation");
                if (streams == 3 && event) check(cache.test_has_event(), "missing event");
                for (int i = 0; i < slots; ++i)
                    check(cache.verify_slot(i, data + ((i + round + arm) % slots) * bytes, error), error);
                std::printf("%d,%d,%d,%.6f,%.6f,%d\n", streams, event, round,
                            ms(start, queued), ms(start, done), slots);
            }
        }
        cache.close();
        check(cache.test_streams() == -1 && !cache.test_has_event(), "cache reset");
    }
    gpu(cudaFreeHost(data));
}
