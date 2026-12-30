// CPU-only model of two independently submitted FIFO queues. A wait captures a ticket.
// Recording over an unfinished ticket is a test failure, never an assumed HIP outcome.
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <functional>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

static void check(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error(msg);
}

enum cudaError_t { cudaSuccess, cudaErrorNotReady, injected, collision };
static const char* cudaGetErrorString(cudaError_t e) {
    return e == injected ? "injected HIP failure" : e == collision ? "pending record" : "other error";
}
constexpr int cudaEventDisableTiming = 2, cudaMemcpyHostToDevice = 1;
namespace os { constexpr size_t kDirectAlign = 4096; }
#include "ck.inc"

struct Stream {
    struct Command {
        Stream* dependency;
        size_t ticket;
        std::function<void()> run;
    };
    std::vector<Command> entries;
    size_t submitted = 0, done = 0;
    bool eager = false;

    void push(std::function<void()> op = {}, Stream* dependency = nullptr, size_t ticket = 0) {
        entries.push_back({dependency, ticket, std::move(op)});
    }
    bool step() {
        if (done == submitted) return false;
        const Command& cmd = entries.at(done);
        if (cmd.dependency && cmd.dependency->done < cmd.ticket) return false;
        if (cmd.run) cmd.run();
        ++done;
        return true;
    }
};
using cudaStream_t = Stream*;

struct Event {
    std::string kind;
    size_t slot = 0;
    Stream* stream = nullptr;
    size_t ticket = 0, item = 0;
    bool pending() const { return stream && stream->done < ticket; }
};
using cudaEvent_t = Event*;
struct IoQueue {
    std::deque<std::atomic<int>*> reads;
    void wait_any(int) {
        check(!reads.empty(), "wait for nonexistent I/O");
        reads.front()->store(0);
        reads.pop_front();
    }
};
struct Chunk {
    cudaEvent_t ev_bounds = nullptr;
#include "chunk.inc"
};
struct Layer {
    int il = 0, dev = 0, nm = 1, n_exp = 384, k_exp = 6, pv_n = 0, hr_n = 0;
    int vs_pin[384]{};
    struct { size_t trellis[3]{}; } lay;
    std::vector<int> host_list, ram, lent_copy, hr_slot;
    std::vector<uint8_t*> helper;
    size_t mx_off[3]{}, mx_stride[3]{}, blob = 64;
};
struct Dev { int id = 0; cudaStream_t st = nullptr; };
struct BcPack64 { int v[64]; };
enum Source { File, Pinned, Mixed, OnePart, Split, Lent, StagedRAM };
enum Pace { Slow, CopiesFirst, ComputeFirst, Eager, Interleaved, Jitter };
struct LayerPlan { int items, likely = 0, empty = 0; };

struct Fixture {
    Stream copy, compute;
    Dev devs[1] = {{0, &compute}};
    Chunk state;
    std::deque<Event> events;
    Event bounds{"bounds"};
    std::vector<uint8_t> ring, staging;
    std::vector<int> bc1, bc2;
    std::vector<size_t> contents, stage_owner;
    std::vector<Layer> L;
    std::vector<uint32_t> prof, prof_load;
    struct { int n_exp = 384; } g;
    struct { bool expert_cache = true; } o;
    struct { bool is_aborted() const { return false; } } chunk_sig;
    uint8_t blob[3]{};
    uint8_t* ram_slots[1] = {blob};
    uint8_t* ram_part[1][2] = {{blob, blob}};
    uint8_t* lc_arena = nullptr;
    size_t lc_stride = 1;
    std::vector<std::array<size_t, 3>> cp_lay;
    bool ram_pinned = false, copy_mode = false, cp_dma = true, flow_copy_dma = true;
    bool down_part = false, flow_helper = false, flow_check_now = false;
    std::atomic<bool> helper_dead{false};
    int NH = 1;
    const char* kDrainBroken = "drain failed";
    std::string err, hazard, fail;
    int fail_at = 1;
    Pace pace;
    bool lazy_io = false, abort_free = false, abort_fill = false, abort = false;
    size_t steps = 0, calls = 0, fills = 0, frees = 0, stages = 0, used = 0;
    size_t wait_free = 0, wait_fill = 0, last_fill = 0, ready_stage = 0, copy_parts = 0;
    size_t busy_fill = 0, busy_free = 0, qfill = 0, qfree = 0, overlap = 0, prebounds = 0;
    size_t expected_used = 0;
    int rows_per_chunk = 256;
    std::vector<std::pair<int, int>> issued;
    bool routing = false, mixed_gap = false;
    uint32_t seed = 1;
    uint32_t draw() {
        seed = 1664525u * seed + 1013904223u;
        return seed;
    }
    static constexpr size_t none = static_cast<size_t>(-1);

    Fixture(int slots, Pace speed) : ring(slots), staging(3 * slots), bc1(386 * (slots + 1)), bc2(bc1.size()),
                                     contents(slots, none), stage_owner(slots, none), pace(speed) {
        Chunk& c = state;
        c.ring_n = slots;
        c.ring_stride = 1;
        c.stage_stride = 3;
        c.ring = ring.data();
        c.stage = staging.data();
        c.cs = &copy;
        c.flow = true;
        c.dev = 0;
        c.ev_bounds = &bounds;
        c.bc_pin = bc1.data();
        c.bc_dev = bc2.data();
        c.bc_n = 386;
        c.bc_w = slots + 1;
        c.io = std::make_unique<IoQueue>();
        copy.eager = pace == Eager || pace == CopiesFirst;
        compute.eager = pace == Eager;
        check(init_events(&c, err), "event setup");
        for (size_t i = 0; i < ring.size(); ++i) {
            *c.stage_ev.at(i) = {"stage", i};
            *c.ring_fill.at(i) = {"fill", i};
            *c.ring_free.at(i) = {"free", i};
        }
    }

    static void kick(Stream* s) {
        s->submitted = s->entries.size();
        if (s->eager) while (s->step()) {}
    }
    void advance() {
        check(++steps < 1000000, "progress budget exceeded");
        // A query can finish the last command just before a host yield.
        if (compute.done == compute.entries.size() && copy.done == copy.entries.size()) return;
        bool first = pace == ComputeFirst || (pace == Interleaved && steps % 3) || (pace == Jitter && (draw() >> 31));
        check(first ? (compute.step() || copy.step()) : (copy.step() || compute.step()),
              "cycle, missing kick or wait with no work");
    }
    bool fault(const std::string& key) {
        check(++calls < 4000000, "API budget exceeded");
        if (pace == Interleaved && calls % 3 == 0 && !compute.step()) copy.step();
        if (pace == Jitter) {
            unsigned count = draw() >> 30;
            while (count--) (draw() >> 31 ? compute : copy).step();
        }
        return fail == key && --fail_at == 0;
    }
    cudaError_t cudaEventCreateWithFlags(Event** e, int flags) {
        check(flags == cudaEventDisableTiming, "timed event");
        *e = &events.emplace_back();
        return cudaSuccess;
    }
    cudaError_t cudaEventRecord(Event* e, Stream* s) {
        if (fault("record." + e->kind)) return injected;
        if (e->pending()) {
            hazard = e->kind;
            return collision;
        }
        check(s == (e->kind == "free" || e->kind == "bounds" ? &compute : &copy), "wrong producer");
        if (e->kind == "fill") {
            check(e->slot == fills % ring.size() && fills == state.n_dma, "fill order");
            e->item = fills++;
        } else if (e->kind == "free") {
            check(e->slot == frees % ring.size() && frees < fills, "free order");
            e->item = frees++;
        } else if (e->kind == "stage") {
            check(stage_owner[e->slot] == state.n_dma && fills == state.n_dma + 1, "wrong staged item");
            e->item = state.n_dma;
            ++stages;
        }
        s->push();
        e->stream = s;
        e->ticket = s->entries.size();
        return cudaSuccess;
    }
    cudaError_t cudaEventQuery(Event* e) {
        check(e->stream != nullptr, "query before record");
        if (e == &bounds) kick(e->stream);
        if (fault("query." + e->kind)) return injected;
        if (e->kind == "fill") {
            check(e->item + ring.size() == state.n_dma, "wrong old fill");
            ++qfill;
            if (e->pending()) {
                ++busy_fill;
                if (ready_stage && fit(state, state.n_dma).stage >= 0) mixed_gap = true;
                if (routing) ++prebounds;
                if (abort_fill) abort = true;
            }
        } else if (e->kind == "free") {
            ++qfree;
            if (e->pending()) {
                ++busy_free;
                if (abort_free) abort = true;
            }
        } else if (e->kind == "stage" && !e->pending()) ++ready_stage;
        return e->pending() ? cudaErrorNotReady : cudaSuccess;
    }
    cudaError_t cudaStreamWaitEvent(Stream* s, Event* e, int flags) {
        check(!flags && e->stream && e->stream != s, "invalid wait");
        if (fault("wait." + e->kind)) return injected;
        if (s == &copy) {
            check(e->kind == "free" && e->item + ring.size() == state.n_dma, "missing previous use");
            if (e->pending()) ++overlap;
            ++wait_free;
        } else {
            check(e->kind == "fill", "bad compute wait");
            ++wait_fill;
            last_fill = e->item;
        }
        s->push({}, e->stream, e->ticket);
        return cudaSuccess;
    }
    cudaError_t cudaStreamQuery(Stream* s) {
        kick(s);
        return s->done < s->entries.size() ? cudaErrorNotReady : cudaSuccess;
    }
    cudaError_t cudaStreamSynchronize(Stream* s) {
        if (fault(s == &copy ? "sync.copy" : "sync.compute")) return injected;
        kick(s);
        while (s->done < s->submitted) advance();
        return cudaSuccess;
    }
    cudaError_t cudaEventSynchronize(Event* e) {
        check(e == &bounds, "unexpected host event wait");
        if (fault("sync.bounds")) return injected;
        kick(e->stream);
        while (e->pending()) advance();
        return cudaSuccess;
    }

    void submit_read(Chunk& c, Chunk::Item& it) {
        auto slot = static_cast<size_t>(it.stage);
        check(!c.stage_ev.at(slot)->pending(), "early staging overwrite");
        check(stage_owner[slot] == none || stage_owner[slot] < c.n_dma, "read before previous DMA");
        stage_owner[slot] = c.n_read;
        if (lazy_io) c.io->reads.push_back(&it.left);
        else it.left.store(0);
    }
    bool dma(uint8_t* dst, Stream* s) {
        size_t item = state.n_dma, slot = item % ring.size();
        check(s == &copy && dst == ring.data() + slot, "wrong copy target");
        check(item < ring.size() || wait_free == item - ring.size() + 1, "missing copy dependency");
        int stage = fit(state, item).stage;
        s->push([this, item, slot, stage] {
            if (stage >= 0) check(stage_owner.at(stage) == item, "overwritten stage");
            contents[slot] = item;
        });
        return true;
    }
    bool flow_copy_parts(const Layer&, int, uint8_t* dst, Stream* s) {
        ++copy_parts;
        return dma(dst, s);
    }
    bool flow_copy(const Layer&, int, const uint8_t* const*, bool, uint8_t* dst, uint8_t*, Stream* s, bool) {
        return dma(dst, s);
    }
    bool run_set(Dev& d, Chunk& c, const Layer&, const uint8_t* ptr, int, size_t, const int*, const int* bc,
                 int, int n, int, std::string&) {
        size_t start = c.n_comp;
        check(last_fill == start + n - 1 && bc[n] > bc[0], "wrong batch dependency");
        check(ptr == c.ring + start % ring.size(), "wrong read address");
        issued.emplace_back(bc[0], bc[n]);
        d.st->push([this, start, n] {
            for (size_t i = start; i < start + n; ++i)
                check(contents.at(i % ring.size()) == i, "stale or overwritten device slot");
            used += n;
        });
        return true;
    }

    static const Layer& member(const Layer& l, int) { return l; }
    static Layer& member(Layer& l, int) { return l; }
    static size_t mx_read_off(const Layer&, int, int) { return 0; }
    static size_t flow_region(int) { return 1; }
    static int unit(const Layer&) { return 1; }
    static bool helper_owned(const Layer&, int) { return false; }
    static bool flow_helper_same(const Layer&, const Chunk::Item&, std::string&) { return true; }
    static bool flow_unpin(Chunk::Item&) { return true; }
    static bool flow_retire(Chunk& c) {
        while (!c.io->reads.empty()) c.io->wait_any(500);
        return true;
    }
    static void mark_drain_broken() { throw std::runtime_error("drain broken"); }
    static cudaError_t cudaGetLastError() { return cudaSuccess; }
    static void write_bc64_kernel(int*, BcPack64, int) {}
    static cudaError_t cudaMemcpyAsync(int*, const int*, size_t, int, Stream*) { return cudaSuccess; }
    static bool rh_p_lead(Dev&, Chunk&, const Layer&, const Layer&, const std::vector<int>&,
                          const std::vector<char>&, int, int, int, std::string&) { return true; }
    static bool run_vram(Dev&, Chunk&, const Layer&, const Layer&, const Layer&, const int*,
                         int, int, int, std::string&) { return true; }
    double now_ms() const { return static_cast<double>(steps); }
    bool any_run_abort_signal() {
        check(++calls < 4000000, "host retry budget exceeded");
        return abort;
    }
#include "methods.inc"

    bool run(Source source, const std::vector<LayerPlan>& plan, int chunks = 1, bool layer_major = false,
             bool pump_wait = true) {
        Chunk& c = state;
        err.clear();
        if (!start(c, &compute, err)) return false;
        check(!c.n_dma && !c.n_comp && c.items.empty() && !c.base, "run reset");
#if DS4_TEST_RING213 == 1
        check(!c.fill_done213 && !c.fill_retry213 && !c.free_busy213, "pilot state leaked between runs");
#endif
        fills = frees = stages = used = expected_used = wait_free = wait_fill = 0;
        std::fill(stage_owner.begin(), stage_owner.end(), none);
        std::fill(contents.begin(), contents.end(), none);
        ram_pinned = source == Pinned || source == Mixed;
        copy_mode = source == OnePart || source == Split;
        NH = source == Split ? 2 : 1;
        lc_arena = source == Lent ? blob : nullptr;
        L.assign(plan.size(), {});
        cp_lay.resize(plan.size());
        prof.assign(plan.size() * g.n_exp, 0);
        c.fl_layers.clear();
        c.fl_T.assign(chunks, rows_per_chunk);
        issued.clear();
        c.lm = layer_major;
        c.it_file = c.it_ram = c.it_spec = c.it_spec_unused = 0;
        for (size_t j = 0; j < plan.size(); ++j) {
            Layer& l = L[j];
            l.il = static_cast<int>(j);
            c.fl_layers.push_back(l.il);
            const auto [n, likely, empty] = plan[j];
            check(0 <= empty && empty <= likely && likely <= n && n <= l.n_exp, "invalid scenario");
            for (int i = 0; i < n; ++i) {
                l.host_list.push_back(i);
                bool staged = source == File || source == Lent || (source == Mixed && (i + j) % 3 != 1);
                l.ram.push_back(staged ? -1 : 0);
                l.lent_copy.push_back(source == Lent ? 0 : -1);
                prof[j * g.n_exp + i] = i < likely;
            }
        }
        flow_spec(c, 0, 0, c.fl_T[0]);
        if (!flow_pump(c, err)) return false;
        size_t expected = 0, batches = 0, nonempty = 0;
        const size_t R = ring.size();
        for (size_t turn = 0; turn < plan.size() * chunks; ++turn) {
            const size_t il = layer_major ? turn / chunks : turn % plan.size();
            int k = static_cast<int>(layer_major ? turn % chunks : turn / plan.size());
            routing = true;
            if (!route(c, &compute, pump_wait, err)) return false;
            routing = false;
            const auto [n, likely, empty] = plan[il];
            check(c.spec_begin == expected && c.n_comp == expected && c.n_spec >= empty, "speculation order");
            std::vector<int> b(n + 1);
            for (int i = 0; i < n; ++i) b[i + 1] = b[i] + (i >= empty);
            for (size_t i = expected; i < expected + n;) {
                size_t count = std::min({expected + n - i, std::max<size_t>(1, R / 2), R - i % R});
                if (i + count > expected + empty) {
                    expected_used += count;
                    ++nonempty;
                }
                ++batches;
                i += count;
            }
            expected += n;
            if (!flow_layer(devs[0], c, L[il], 0, k, c.fl_T[k], b, err)) return false;
            check(c.n_comp == expected && c.n_dma <= c.n_comp + R, "incorrect layer or ring occupancy");
        }
        check(fills == expected && frees == expected && stages == c.n_file && c.n_dma == expected, "record counts");
        check(wait_free == (expected > R ? expected - R : 0) && wait_fill == nonempty &&
              nonempty <= batches, "stream edges");
        check(c.io->reads.empty(), "outstanding reads");
        while (copy.done < copy.entries.size() || compute.done < compute.entries.size()) advance();
        check(used == expected_used, "missing or extra computation");
        return true;
    }
};

static void success(Fixture& f, Source source, const std::vector<LayerPlan>& plan, int chunks = 1,
                    bool layer_major = false, bool pump_wait = true) {
    if (!f.run(source, plan, chunks, layer_major, pump_wait)) throw std::runtime_error(f.err);
}

#if DS4_TEST_RING213 == 0
static void original() {
    Fixture stage(4, CopiesFirst);
    check(!stage.run(File, {{12}}) && stage.hazard == "free" && stage.ready_stage >= 4 &&
          stage.overlap && !stage.busy_fill, "missing free hazard after successful staging queries");
    Fixture direct(4, Slow);
    check(!direct.run(Pinned, {{12}}) && direct.hazard == "fill" && !direct.stages && direct.overlap,
          "missing direct fill hazard");
    Fixture unused(4, ComputeFirst);
    check(!unused.run(Pinned, {{4, 4, 4}, {4, 4}}) && unused.hazard == "fill" && !unused.wait_fill,
          "missing unused speculative fill hazard");
    Fixture empty(4, CopiesFirst);
    check(!empty.run(Pinned, {{8, 8, 8}}) && empty.hazard == "free" && !empty.wait_fill,
          "missing all-empty free hazard");
    Fixture eager(4, Eager);
    success(eager, Mixed, {{12}});
    eager.report(eager.state);
    std::cout << "PASS  original: staged free collision, direct and unused speculative fill collisions, eager control\n";
}
#else
static void examples() {
    Fixture fresh(8, Slow);
    success(fresh, Pinned, {{8}});
    check(!fresh.qfree && !fresh.qfill && !fresh.wait_free, "first lap");
    fresh.report(fresh.state);
    Fixture direct(4, Slow);
    success(direct, Pinned, {{12}});
    check(direct.busy_fill && direct.busy_free && direct.overlap && direct.state.free_busy213,
          "pending copies and compute did not overlap");
    direct.report(direct.state);
    direct.report(direct.state);
    Fixture stage(4, CopiesFirst);
    success(stage, File, {{12}});
    check(stage.ready_stage >= 8 && !stage.qfill && stage.busy_free && stage.overlap, "staging evidence");
    Fixture mixed(4, Slow);
    success(mixed, Mixed, {{12}});
    check(mixed.mixed_gap, "mistook an older staged item for the current ring predecessor");
    Fixture unused(4, ComputeFirst);
    success(unused, Pinned, {{4, 4, 4}, {4, 4}});
    check(unused.prebounds && unused.wait_fill == 2 && !unused.qfree, "unpicked batch and bounds barrier");
    Fixture eager(4, Eager);
    success(eager, File, {{12}});
    check(!eager.qfill && eager.qfree == 4 && !eager.busy_free && !eager.busy_fill, "fast path");
    Fixture partial(4, Eager);
    success(partial, Pinned, {{3}, {5}});
    check(partial.qfree == 1, "batch spanning old uses on either side of the layer boundary");
    Fixture empty(4, CopiesFirst);
    success(empty, Pinned, {{8, 8, 8}});
    check(empty.state.it_spec_unused == 8 && !empty.wait_fill && empty.busy_free && empty.frees == 8,
          "all-empty batch must retire the old free");
    success(stage, Pinned, {{24}});
    check(stage.qfill > 0, "stale staging prefix after reset");
    Fixture trimmed(12, Interleaved);
    success(trimmed, Mixed, {{270}, {112}, {139}}, 9, true);
    check(trimmed.state.base > 0, "absolute indices after deque trim");
    std::cout << "PASS  real batching, late free, stage prefix, pre-bounds retry, no-row batches, reset and deque trim\n";
}

static void matrix() {
    size_t runs = 0, items = 0;
    for (int R : {4, 8, 12, 20, 128}) {
        for (Pace p : {Slow, CopiesFirst, ComputeFirst, Eager, Interleaved}) {
            for (Source src : {File, Pinned, Mixed, OnePart, Split, Lent, StagedRAM}) {
                for (bool lazy : {false, true}) {
                    Fixture f(R, p);
                    f.lazy_io = lazy;
                    if (lazy) f.state.ev_bounds = nullptr;
                    success(f, src, {{0}, {R - 1, 2, 1}, {R + 3, 3}, {2 * R + 1}, {1}}, 2, lazy, p != Eager);
                    check(f.hazard.empty() && (src != Split || f.copy_parts == f.fills), "source dispatch");
                    if (src == File || src == StagedRAM) check(!f.qfill && f.stages == f.fills, "redundant fill query");
                    items += f.fills;
                    ++runs;
                }
            }
        }
    }
    for (uint32_t seed = 1; seed <= 256; ++seed) {
        int R = 4 * (1 + static_cast<int>(seed % 7));
        Fixture f(R, Jitter);
        f.seed = seed;
        f.lazy_io = seed & 1;
        if (seed & 2) f.state.ev_bounds = nullptr;
        std::vector<LayerPlan> plan;
        for (int j = 0; j < 5; ++j) {
            int n = static_cast<int>(f.draw() % (R * 4 + 1));
            int spec = std::min(n, R);
            plan.push_back({n, spec, spec / 6});
        }
        success(f, Mixed, plan, 2, seed & 4, seed & 8);
        items += f.fills;
        ++runs;
    }
    std::cout << "PASS  " << runs << " schedules, " << items << " items, two streams, seven input paths\n";
}

static void failures() {
    int errors = 0;
    for (const char* key : {"query.fill", "query.free", "query.stage", "wait.fill", "wait.free",
                            "record.fill", "record.free", "record.stage", "sync.compute", "sync.copy", "sync.bounds"}) {
        Fixture f(4, Slow);
        f.fail = key;
        auto src = f.fail.ends_with("stage") ? File : Pinned;
        check(!f.run(src, {{12}}) && f.err.find("injected HIP failure") != std::string::npos && f.hazard.empty(),
              "ignored " + f.fail);
        if (f.fail == "query.fill") check(f.fills == 4 && f.wait_free == 0, "partial copy on failed check");
        if (f.fail == "query.free") check(f.frees == 4 && f.wait_fill == 3, "free check must follow compute");
        f.fail.clear();
        success(f, src, {{12}});
        ++errors;
    }
    for (bool on_free : {false, true}) {
        Fixture retry(4, Slow);
        retry.fail = on_free ? "query.free" : "query.fill";
        retry.fail_at = 2;
        check(!retry.run(Pinned, {{12}}) && retry.err.find("injected HIP failure") != std::string::npos,
              "lost retry error");
        check(on_free ? (retry.busy_free == 1 && retry.frees == 4) :
                        (retry.busy_fill == 1 && retry.fills == 4 && retry.wait_free == 0),
              "unexpected partial issue on retry");
        retry.fail.clear();
        success(retry, Pinned, {{12}});
        ++errors;
    }
    for (bool on_free : {false, true}) {
        Fixture stop(4, Slow);
        stop.abort_free = on_free;
        stop.abort_fill = !on_free;
        check(!stop.run(Pinned, {{12}}) && stop.err == "chunk run aborted" && stop.hazard.empty(), "abort lost");
        check(on_free ? stop.busy_free > 0 : stop.busy_fill > 0, "wrong abort point");
        stop.abort_free = stop.abort_fill = stop.abort = false;
        success(stop, Mixed, {{17}});
    }
    std::cout << "PASS  " << errors << " injected HIP errors, two abort points and subsequent runs\n";
}
#endif

#if DS4_TEST_RING213 == 1
#include "maya_room219.hpp"
#endif

int main() {
    try {
#if DS4_TEST_RING213 == 0
        original();
#else
        examples();
        matrix();
        failures();
        room219::test();
#endif
    } catch (const std::exception& e) {
        std::cerr << "FAIL  " << e.what() << '\n';
        return 1;
    }
}
