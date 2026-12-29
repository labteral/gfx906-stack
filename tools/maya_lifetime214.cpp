// CPU-only lifetime oracle. The Python driver extracts both implementations from Maya.
#include <array>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace std::chrono_literals;
struct Finish {};
enum cudaError_t { cudaSuccess, cudaErrorNotReady, fault };
constexpr int cudaStreamNonBlocking = 1, cudaEventDisableTiming = 2;
constexpr int ids[] = {5, 2, 7};
constexpr int width = 8;  // st, ev, st2, hc_go, hc_done, ol_go, ol_q, ol_done
struct Handle {
    int owner = -1, index = -1, pending = 0;
    bool idle = false, tried = false, live = false;
};
using cudaEvent_t = Handle*;
using cudaStream_t = Handle*;
bool stream(int i) { return i % width == 0 || i % width == 2; }

enum Phase { loading, checking, releasing };
struct Runtime {
    Phase phase = loading;
    int current = -1, made = 0, fail_create = -1, fail_destroy = -1;
    bool active = true;
    std::string mode;
    std::array<Handle, 3 * width> slots{};
    Handle poison;
    std::vector<int> trace;
} sim;

std::chrono::steady_clock::time_point now214;
void advance214(std::chrono::milliseconds dt) {
    assert(sim.phase == checking && dt == 1ms);
    now214 += dt;
    assert(now214.time_since_epoch() <= 5s);
}
const char* cudaGetErrorString(cudaError_t e) { assert(e == fault); return "injected"; }
cudaError_t cudaGetLastError() { return fault; }
cudaError_t cudaSetDevice(int id) {
    if (sim.active) assert(id != 0);  // unvisited vector tail
    if (id == 2 && ((sim.phase == loading && sim.mode == "load-select") ||
                    (sim.phase == checking && sim.mode == "select") ||
                    (sim.phase == releasing && sim.mode == "reselect"))) return fault;
    sim.current = id;
    return cudaSuccess;
}
cudaError_t make(Handle** out, bool is_stream) {
    int i = sim.made;
    assert(sim.phase == loading && i < 24 && is_stream == stream(i) && sim.current == ids[i / width]);
    if (i == sim.fail_create) {
        if (sim.mode == "poison") *out = &sim.poison;
        return fault;
    }
    *out = &sim.slots[sim.made++];
    **out = {sim.current, i, 0, false, false, true};
    return cudaSuccess;
}
cudaError_t cudaStreamCreateWithPriority(cudaStream_t* out, int flag, int priority) {
    assert(flag == cudaStreamNonBlocking && priority == -3);
    return make(out, true);
}
cudaError_t cudaEventCreateWithFlags(cudaEvent_t* out, int flag) {
    assert(flag == cudaEventDisableTiming);
    return make(out, false);
}
cudaError_t cudaStreamQuery(cudaStream_t h) {
    assert(sim.phase == checking && h && h->owner == sim.current && h->live && stream(h->index));
    assert(!h->idle && h->index / width < sim.made / width);
    if ((sim.mode == "main" && h->index == 8) || (sim.mode == "side" && h->index == 10)) return fault;
    if (sim.mode == "stuck" && h->index == 10) return cudaErrorNotReady;
    if (h->pending > 0) {
        --h->pending;
        return cudaErrorNotReady;
    }
    h->idle = true;
    return cudaSuccess;
}
void before_release() {
    // At the original hred.reset boundary every fully initialized pair must have reported idle.
    assert(sim.phase == checking && sim.trace.empty());
    if (sim.active)
        for (int i = 0; i < sim.made / width * width; i += width)
            assert(sim.slots[i].idle && sim.slots[i + 2].idle);
    sim.phase = releasing;
    sim.current = -1;  // intervening cleanup may have changed devices
}
cudaError_t destroy(Handle* h, bool is_stream) {
    assert(sim.phase == releasing && h && h->owner == sim.current && h->live && !h->tried);
    assert(stream(h->index) == is_stream);
    h->tried = true;
    sim.trace.push_back(h->index);
    if (h->index == sim.fail_destroy) return fault;
    h->live = false;
    return cudaSuccess;
}
cudaError_t cudaStreamDestroy(cudaStream_t h) { return destroy(h, true); }
cudaError_t cudaEventDestroy(cudaEvent_t h) { return destroy(h, false); }
void cudaFree(void* p) {
    assert(sim.phase == releasing && *static_cast<int*>(p) == sim.current);
    sim.trace.push_back(-sim.current);
}

#include "lifetime.inc"

void cycle(const std::string& mode = "", int fail_create = -1, int fail_destroy = -1) {
    sim = Runtime{};
    now214 = {};
    sim.mode = mode;
    sim.active = mode != "baseline";
    sim.fail_create = fail_create;
    sim.fail_destroy = fail_destroy;
    std::vector<Dev> devs(3);
    std::string err;
    for (int i = 0; i < 3; ++i) {
        Dev& d = devs[i];
        d.id = ids[i];
        bool ok = (sim.active ? pilot::create : baseline::create)(d, -3, err);
        Handle* fields[] = {d.st, d.ev, d.st2, d.hc_go, d.hc_done, d.ol_go, d.ol_q, d.ol_done};
        for (int j = 0; j < width; ++j) {
            const int pos = i * width + j;
            assert(fields[j] == (pos < sim.made ? &sim.slots[pos] : nullptr));
        }
        assert(ok == err.empty());
        if (!ok) break;
        d.allocs.push_back(&d.id);
        // Missing return wait: the main queue can be idle while st2 is still writing.
        if (mode == "incomplete") d.st2->pending = 7;
        if (mode == "both") { d.st->pending = 2; d.st2->pending = 3; }
        if (mode == "limit" || mode == "budget") {
            if (i == 0) d.st->pending = 3000;
            if (i == 1) d.st2->pending = mode == "limit" ? 2000 : 2001;
        }
    }
    assert(sim.made == (mode == "load-select" ? 8 : fail_create < 0 ? 24 : fail_create));
    sim.phase = checking;
    (sim.active ? pilot::teardown : baseline::teardown)(devs);
    assert(sim.phase == releasing);
    const auto elapsed = mode == "limit" ? 5000ms : mode == "incomplete" ? 21ms : mode == "both" ? 15ms : 0ms;
    assert(now214.time_since_epoch() == elapsed);
    std::vector<int> expected;
    for (int i = 0; i < sim.made; i += width) {
        if (mode == "reselect" && i == width) continue;
        if (sim.active)
            for (int j = width - 1; j >= 2; --j)
                if (i + j < sim.made) expected.push_back(i + j);
        if (i + width <= sim.made) expected.push_back(-ids[i / width]);
        expected.push_back(i);
        if (i + 1 < sim.made) expected.push_back(i + 1);
    }
    assert(sim.trace == expected);
    int live = 0;
    for (const auto& h : sim.slots) live += h.live;
    assert(live == (!sim.active ? 18 : mode == "reselect" ? 8 : fail_destroy >= 0 ? 1 : 0));
}

int main(int argc, char** argv) {
    if (argc == 2) {
        cycle(argv[1]);
        return 1;  // an unknown stream state must have stopped the subprocess before release
    }
    cycle("baseline");
    cycle();
    cycle("incomplete");
    cycle("both");
    cycle("limit");
    cycle("load-select");
    for (int i = 0; i < 24; ++i) {
        cycle("untouched", i);
        cycle("poison", i);
    }
    for (int i = 10; i < 16; ++i) cycle("destroy", -1, i);
    cycle("reselect");
    std::puts("PASS  three devices: baseline 18 unmatched handles, pilot 0 on clean shutdown");
    std::puts("PASS  48 create failures, failed load selection, pending queues, six destroy failures and failed reselection");
}
