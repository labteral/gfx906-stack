// Deterministic host scheduling for the real HIP fetch body. Each lane yields
// at a poll or barrier. The simulator makes no GPU memory-ordering guarantees.
#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <coroutine>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

#define DS4_TEST_ACK177 1
#define __HIP_PLATFORM_AMD__ 1
#define __gfx906__ 1
#include "layout.inc"

struct Host {
    struct Layer { int k_exp = 6, n_exp = 384, nm = 1; bool mtp = false, helper_tab = false; };
    struct LaneDev { bool direct = false, integrated = false; };
    struct Class { bool ack177 = false; };
    std::array<Class,1> ln_cls{};
    struct { int seqs = 1; } o;
    struct { int nl = 40, n_mtp = 3; } g;
    struct { int n = 0; } ln_job;
    bool cache123 = true, store = false, graphs_on = false, ln_zc = true, ln_zc_all_live = false, ln_pool = true;
    std::vector<int> rank131{1};
    std::atomic<bool> ln_no_done{false};
    int ln_readers = 1, drained = 0;
    void lane_wait() { ++drained; ln_job.n = 0; }
#include "launch.inc"
};

static void guards(bool on) {
    Host h;
    h.start();
    Host::Layer l;
    Host::LaneDev d;
    auto mode = [&](int lc = 0, bool normal = true) { return h.copy177(l,d,lc,normal); };
    assert(h.armed177 == on);
    for (int n = 0; n < 256; ++n) assert(mode() == (on ? 2 : 1));
    h.audit177 = false;
    assert(mode(-1) == 1 && mode(1) == 1 && mode(0,false) == 1);
    d.direct = true;
    assert(mode() == 0);
    d.direct = false;
    for (auto *v : {&h.store,&h.graphs_on,&h.ln_zc,&h.ln_zc_all_live,&l.mtp,&l.helper_tab,
                    &d.integrated,&h.ln_cls[0].ack177}) {
        *v = !*v;
        assert(mode() == 1);
        *v = !*v;
    }
    for (int* v : {&l.nm,&l.k_exp,&l.n_exp}) {
        ++*v;
        assert(mode() == 1);
        --*v;
    }
    h.ln_no_done = true;
    assert(mode() == 1);
    h.ln_job.n = 1;
    h.drain();
    h.drain();
    assert(h.drained == int(on));
    for (int* v : {&h.ln_readers,&h.o.seqs,&h.g.nl,&h.g.n_mtp}) {
        ++*v; h.start();
        assert(!h.ln_cls[0].ack177);
        --*v;
    }
    h.cache123 = false; h.start();
    assert(!h.ln_cls[0].ack177);
    h.cache123 = true;
    h.rank131.clear(); h.start();
    assert(!h.ln_cls[0].ack177);
    for (const char* bad : {"", "01", "1 ", "2", "-1"}) {
        assert(setenv("DS4_TEST_ACK177",bad,1) == 0);
        h.start();
        assert(!h.armed177);
    }
}

using Addr = unsigned long long;
struct alignas(16) uint4 { unsigned v[4]; };
struct Dim { unsigned x; };
static void __threadfence() {}
static void __threadfence_system() {}
static unsigned atomicAdd(unsigned* p, unsigned n) { unsigned old = *p; *p += n; return old; }
static Addr pull_clock() { return 0; }
struct Task {
    struct promise_type;
    using Handle = std::coroutine_handle<promise_type>;
    struct promise_type {
        int state = 0;
        Task get_return_object() { return Task{Handle::from_promise(*this)}; }
        std::suspend_always initial_suspend() noexcept { return {}; }
        std::suspend_always final_suspend() noexcept { return {}; }
        std::suspend_always yield_value(int step) noexcept { state = step; return {}; }
        void return_void() {}
        void unhandled_exception() { std::abort(); }
    };
    Handle h;
    explicit Task(Handle handle) : h(handle) {}
    Task(Task&& other) noexcept : h(std::exchange(other.h,{})) {}
    ~Task() { if (h) h.destroy(); }
};

struct Block {
    // Shared by the 256 simulated threads of one workgroup.
    Addr s_src[kSlots]{}, s_mat[kSlots][3]{}, s_dst[kSlots]{};
    unsigned s_bad[kSlots]{};
    Dim blockIdx{}, gridDim{};
    static constexpr Dim blockDim{256};
    std::vector<Task> tasks;
    unsigned barriers = 0;
    template<bool Trial>
    Task launch(Dim threadIdx, Pull* p, unsigned seq, unsigned* dflag, uint8_t* vram, size_t stride,
                Mats m, int copy, Addr* plan, Addr* plan2, int k, Addr* wplan, int went) {
        if constexpr (Trial) {
#include "kernel.inc"
        } else {
#include "base.inc"
        }
    }

    bool advance() {
        int line = 0;
        size_t finished = 0, waiting = 0;
        for (auto& task : tasks) {
            auto h = task.h;
            if (!h.done() && h.promise().state <= 0) h.resume();
            if (h.done()) ++finished;
            else if (h.promise().state > 0) {
                if (!line) line = h.promise().state;
                assert(line == h.promise().state);
                ++waiting;
            }
        }
        assert(!finished || !waiting);
        if (waiting == tasks.size()) {
            for (auto& task : tasks) task.h.promise().state = 0;
            ++barriers;
        }
        return finished == tasks.size();
    }
};

static constexpr Addr sentinel = 0xabcdef0123456789ull;
static constexpr unsigned stamp = 0x338877u;
static constexpr uint4 blank{{0xf0f0f0f0u,42,45,48}};

struct Totals {
    unsigned cases = 0, early = 0, failed = 0;
    size_t barriers = 0, bytes = 0;
};

template<bool Trial>
static void schedule(Totals& totals, unsigned grid, int k, int mode, unsigned live, unsigned pinned,
                     unsigned partial, unsigned failed, bool ascending) {
    const unsigned limit = (1u << k)-1;
    live &= limit;
    pinned &= live;
    partial &= live & ~pinned;
    failed &= live & ~pinned;
    assert(grid && (k == 6 || k == 16));
    const bool window = k == kSlots, fast = Trial && mode == 2;
    const unsigned seq = stamp + totals.cases;
    const size_t chunk = grid * 256 + 16, stride = chunk*3;
    const Mats mats{{0,chunk*16,chunk*32},{(chunk-1)*16-3,(chunk-5)*16,(chunk-3)*16-15}};
    const size_t count = kSlots*stride;
    std::vector<uint4> blob(count), mapped(count), staging(count,blank), landing(count,blank);
    for (unsigned j = 0; j < count; ++j) {
        blob[j] = {{j,j^0x1234u,j+1,j+2}};
        mapped[j] = {{~j,j^0x5678u,j+3,j+4}};
    }
    Pull p{};
    p.seq = p.done = seq-1;
    std::array<unsigned,kPullFlags> flags;
    flags.fill(seq-1);
    flags[kPullCnt] = 0;
    std::array<Addr,kSlots> plan, plan2;
    std::array<Addr,kPullEnt> wplan;
    plan.fill(sentinel);
    plan2.fill(sentinel);
    wplan.fill(sentinel);
    for (int i = 0; i < k; ++i) {
        if (!(live & (1u<<i))) continue;
        p.src[i] = (Addr) (blob.data()+i*stride);
        if (i%2) p.dst[i] = (Addr) (landing.data()+i*stride);
        for (int r = 0; r < 3; ++r) {
            if ((pinned & (1u<<i)) || ((partial & (1u<<i)) && r != i%3))
                p.mat[i][r] = (Addr) (mapped.data()+i*stride+r*chunk);
            p.ready[i][r] = seq-1;
        }
    }
    for (int e = 0; e < kPullEnt; ++e) p.ent[e] = (signed char)(e%(k+2)-1);
    std::vector<Block> blocks(grid);
    for (unsigned x = 0; x < grid; ++x) {
        auto& b = blocks[x];
        b.blockIdx = {x};
        b.gridDim = {grid};
        for (unsigned tid = 0; tid < b.blockDim.x; ++tid)
            b.tasks.push_back(b.launch<Trial>({tid},&p,seq,flags.data(),(uint8_t*)staging.data(),
                    stride*16,mats,mode,window?nullptr:plan.data(),window?nullptr:plan2.data(),
                    k,window?wplan.data():nullptr,window?kPullEnt:0));
    }
    unsigned tick = 0;
    for (; tick < 96; ++tick) {
        if (tick == 1) p.seq = seq;
        bool acknowledged = true;
        for (int i = 0; i < k; ++i) {
            if (!(live & (1u<<i))) continue;
            if (tick == 8) p.bad[i] = (failed >> i) & 1;
            if (tick == 9) p.ready[i][0] = seq;
            if (tick == 13) p.ready[i][1] = seq;
            // Keep the first slot busy after later ones have completed.
            if (tick == (i == 0 ? 26u : 16u + (3*i)%7)) p.ready[i][2] = seq;
            if (p.ready[i][2] != seq) acknowledged = false;
        }
        bool done = true;
        for (unsigned j = 0; j < grid; ++j) {
            auto& b = blocks[ascending ? j : grid-1-j];
            done &= b.advance();
            if (!acknowledged) assert(p.done != seq);
        }
        if (tick == 5 && live) {
            for (int i = 0; i < k; ++i) {
                if (!(live & (1u<<i))) continue;
                bool early = fast && (pinned & (1u<<i)) && !(live & ~pinned & ((1u<<i)-1));
                auto& dest = i%2 ? landing : staging;
                for (int r = 0; r < 3; ++r) {
                    size_t j = i*stride+r*chunk;
                    assert(dest[j].v[0] == (early ? mapped[j] : blank).v[0]);
                }
                totals.early += early;
            }
        }
        if (done) break;
    }
    assert(tick < 96 && p.done == seq && flags[kPullCnt] == 0);
    const auto syncs = 3u+3u*__builtin_popcount(fast ? live & ~pinned : live);
    for (auto& b : blocks) {
        assert(b.barriers == syncs);
        totals.barriers += b.barriers;
    }
    std::array<Addr,kSlots> expected{};
    for (int i = 0; i < kSlots; ++i) {
        bool valid = (live & ~failed) & (1u<<i);
        if (valid) expected[i] = !mode ? p.src[i] : p.dst[i] ? p.dst[i] : (Addr)(staging.data()+i*stride);
        assert(plan[i] == (!window && valid ? expected[i] : sentinel));
        assert(plan2[i] == (!window && i < k ? expected[i] : sentinel));
        for (int r = 0; r < 3; ++r) {
            const size_t n = (mats.bytes[r]+15)/16;
            for (size_t j = 0; j < chunk; ++j) {
                size_t at = i*stride+r*chunk+j;
                const auto& wanted = valid && mode && j < n ? (p.mat[i][r] ? mapped : blob)[at] : blank;
                assert(!std::memcmp(&staging[at], i%2 ? &blank : &wanted,16));
                assert(!std::memcmp(&landing[at], i%2 ? &wanted : &blank,16));
            }
        }
    }
    for (int e = 0; e < kPullEnt; ++e) {
        int i = p.ent[e];
        Addr result = window && i >= 0 && i < k ? expected[i] : 0;
        assert(wplan[e] == (result ? result : sentinel));
    }
    ++totals.cases;
    totals.bytes += count*32;
    totals.failed += __builtin_popcount(failed);
}

template<bool Trial>
static Totals exercise(int mode) {
    Totals t;
    for (bool ascending : {false,true}) {
        for (int k : {6,16}) {
            for (unsigned grid : {1u,3u}) {
                schedule<Trial>(t,grid,k,mode,0,0,0,0,ascending);
                schedule<Trial>(t,grid,k,mode,0xffff,0xffff,0,0,ascending);
                schedule<Trial>(t,grid,k,mode,0xffff,0,0,0,ascending);
                schedule<Trial>(t,grid,k,mode,0xfffd,0x5555,0xa0a8,0x8080,ascending);
                schedule<Trial>(t,grid,k,mode,0xaaaa,0,0xffff,0x0828,ascending);
                for (int i = 0; i < k; ++i)
                    schedule<Trial>(t,grid,k,mode,1u<<i,1u<<i,0,0,ascending);
            }
        }
    }
    schedule<Trial>(t,60,16,mode,0x9007,0x8001,0x1004,2,false);
    return t;
}

int main() {
    bool on = std::getenv("DS4_TEST_ACK177")[0] == '1';
    guards(on);
    const int reference = on ? 1 : 0;
    const Totals a = exercise<false>(reference);
    const Totals b = exercise<true>(reference);
    assert(a.cases == b.cases && a.bytes == b.bytes && a.failed == b.failed);
    assert(!a.early && !b.early && a.barriers == b.barriers);
    std::printf("PASS  copy %d baseline and candidate %u schedules each, %zu bytes checked per arm, %u failed slots\n",
                reference,b.cases,b.bytes,b.failed);
    if (on) {
        const Totals c = exercise<true>(2);
        assert(c.cases == b.cases && c.bytes == b.bytes && c.failed == b.failed);
        assert(c.early && c.barriers < b.barriers);
        std::printf("PASS  %u mode 2 schedules, %u early slots, %zu -> %zu block barriers, no early done\n",
                    c.cases,c.early,b.barriers,c.barriers);
    }
}
