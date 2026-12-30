// Exercise the real GPU poll sites and the host collector without a device.
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

#define MAYA_SIM_CLOCK226 1
#define DS4_TEST_SAMPLE150 1
static unsigned long long tick, step = 37, calls;
static unsigned long long wall_clock64() {
    ++calls;
    return tick += step;
}
static void inspect_clock226(const unsigned* pad, unsigned long long begin, unsigned long long end,
                             bool sampled, unsigned live) {
    auto field = [](unsigned long long dt) { return dt < 0xffffffffull ? unsigned(dt + 1) : 0u; };
    const unsigned polls = 3u * __builtin_popcount(live);
    assert(pad[0] == (sampled ? field(step) : 0));
    assert(pad[1] == (sampled ? field(step * polls) : 0));
    assert(calls == (sampled ? 2 * (1 + polls) : 0));
    assert(!begin && !end);
    calls = 0;
}
#include "maya_fetch_sim.hpp"

using cudaStream_t = unsigned;
namespace graphs { struct Dyn { Dyn() {} }; }
constexpr int stream_fetch_kernel = 211;
static Pull request;
static unsigned flag;
static uint8_t target;
static Addr out[128], aux[16];
static int expected_width;
void raw_launch(int kernel, int blocks, int threads, int shared, cudaStream_t stream, Pull* p, unsigned seq,
                unsigned* flags, uint8_t* vram, size_t stride, const Mats& m, int copy,
                Addr* plan, Addr* plan2, int k, Addr* wplan, int went) {
    assert(kernel == stream_fetch_kernel && blocks == 60 && threads == 256 && !shared && stream == 7);
    assert(p == &request && seq == 19 && flags == &flag && vram == &target && stride == 4096);
    assert(m.off[1] == 256 && m.bytes[2] == 512 && copy == 2);
    if (expected_width == 1) assert(plan == out && plan2 == aux && k == 6 && !wplan && went == 0);
    else assert(!plan && !plan2 && k == kSlots && wplan == out && went == expected_width * 8);
    expected_width = 0;
}
#include "launch.inc"

namespace pcie { using ::Pull; }
constexpr int hipSuccess = 0, hipDeviceAttributeWallClockRate = 11;
static int queries, khz = 25000, query_error;
int hipDeviceGetAttribute(int *out, int which, int device) {
    assert(device == 3 && which == hipDeviceAttributeWallClockRate);
    ++queries;
    *out = khz;
    return query_error;
}

struct Host {
    static constexpr int kRing = 64;
    struct Record { unsigned seq, pulls; int layer; };
    struct {
        unsigned long long windows = 1;
        int device = 3;
        bool active = true, failed = false, fault = false;
        Record rows[3]{{63, 0, 0}, {64, 1, 13}, {65, 2, 27}};
        void fail() { failed = true; active = false; }
        void collect() { assert(active); active = false; if (fault) fail(); }
    } samples150;
    Pull buffer[kRing]{};
    Pull* ln_pull = buffer;
    Host() {
        for (auto r : samples150.rows) {
            Pull& p = buffer[r.seq % kRing];
            p.seq = p.done = r.seq;
            p.pad[0] = 38;
            p.pad[1] = r.pulls * 3 * 37 + 1;
        }
    }
#include "collect.inc"
};

void collector() {
    Host h;
    h.samples150.active = false;
    h.collect226();
    assert(!queries && !h.samples150.failed);
    h.samples150.active = true;
    h.collect226();
    assert(queries == 1 && !h.samples150.failed && !h.samples150.active);
    h.samples150.active = true;
    h.samples150.windows = 9;
    for (auto& r : h.samples150.rows) ++r.layer;
    h.collect226();
    assert(queries == 1 && !h.samples150.failed);
    for (int i = 0; i < 13; ++i) {
        Host bad;
        auto& p = bad.buffer[0];
        if (i == 0) bad.ln_pull = nullptr;
        if (i == 1) bad.samples150.device = -1;
        if (i == 2) query_error = 1;
        if (i == 3) khz = 0;
        if (i == 4) ++p.seq;
        if (i == 5) --p.done;
        if (i == 6) p.pad[0] = 0;
        if (i == 7) p.pad[0] = 1;
        if (i == 8) p.pad[1] = 0;
        if (i == 9) p.pad[1] = 1;
        if (i == 10) bad.buffer[63].pad[1] = 2;
        if (i == 11) bad.samples150.fault = true;
        if (i == 12) bad.samples150.rows[0].seq = 0;
        bad.collect226();
        assert(!bad.samples150.active && bad.samples150.failed);
        query_error = 0;
        khz = 25000;
    }
}

int main() {
    const Mats mats{{0,256,512},{256,256,512}};
    for (int width = 1; width <= 16; ++width) {
        expected_width = width;
        fetch226(&request, 19, &flag, &target, 4096, mats, out, width == 1 ? aux : nullptr,
                 width == 1 ? 6 : 0, 60, width, 7);
        assert(!expected_width);
    }
    collector();
    const auto ref = exercise<false>(1);
    const auto off = exercise<true>(1);
    tick = UINT64_MAX - 45;
    const auto on = exercise<true>(2);
    for (auto t : {off, on}) {
        assert(ref.cases == t.cases && ref.bytes == t.bytes && ref.failed == t.failed);
        assert(ref.barriers == t.barriers && !t.early && !ref.early);
    }
    Totals over{};
    for (auto n : {0ull, 0xfffffffeull, 0xffffffffull, 0x100000000ull, 0x80000000ull}) {
        step = n;
        schedule<true>(over, 1, 6, 2, 3, 0, 0, 0, false);
    }
    std::printf("PASS  %u schedules per arm, %zu bytes checked per arm, %u failed slots, "
                "%u counter limits, 13 rejected collections\n", on.cases, on.bytes, on.failed, over.cases);
}
