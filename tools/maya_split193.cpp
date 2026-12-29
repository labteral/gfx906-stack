// Run the actual HIP fetch body with polled flags, ordered queues and synthetic weights.
#define DS4_TEST_SPLIT193 1
#ifdef NDEBUG
#error "Run with assertions enabled"
#endif
#include "maya_fetch_sim.hpp"
#include <string>
#include <type_traits>
#include "flags.inc"
using cudaStream_t = int*;
static int main_stream, side_stream, drains, device_drains;
static bool fail_stream;
static const ChunkDrainFlags* active_flags;
constexpr int cudaSuccess = 0;
static int cudaStreamSynchronize(int* s) {
    assert(s == (drains%2 ? &main_stream : &side_stream));
    assert(!active_flags || active_flags->is_drain_broken());
    ++drains;
    return fail_stream ? 1 : 0;
}
static int cudaDeviceSynchronize() { ++device_drains; return cudaSuccess; }

// Simulate two FIFO streams with NO autonomous progress. A tail at serial n
// depends on gate n and all earlier tails. Only a host sync advances completed.
// Waiting on the device merely attaches a dependency to the receiving stream.
enum class Op {
    prior, reuse, head, gate, wait_gate, tail, down, group, input, gate_up,
    hidden, join, product, wait_cpu, combine, done, group_counter, gate_bool,
    down_bool, combine_bool, gg_counter, none
};
struct Event { int id, serial = 0; };
using cudaEvent_t = Event*;
struct Queue {
    int made = 0, freed = 0, capacity = 80, issued = 0, completed = 0, syncs = 0;
    int layer = 0, width = 0, last = 0, mx = 0;
    Op failure = Op::none, next = Op::head;
    bool fallback = false;
    void submit(Op call) {
        if (last || next != call)
            std::fprintf(stderr, "serial %d layer %d fallback %d fault %d expected %d got %d last %d\n",
                         issued, layer, fallback, int(failure), int(next), int(call), last);
        assert(!last && next == call);
        next = fallback && call == Op::hidden ? Op::product : Op(int(call) + 1);
        last = failure == call;
    }
} queue193;
static int cudaGetLastError() { return std::exchange(queue193.last, 0); }
constexpr int cudaEventDisableTiming = 2;
static int cudaEventCreateWithFlags(cudaEvent_t* handle, int flags) {
    auto& q = queue193;
    assert(!*handle && flags == cudaEventDisableTiming);
    if (q.made == q.capacity) return 1;
    *handle = new Event{q.made++};
    return cudaSuccess;
}
static void cudaEventDestroy(cudaEvent_t e) {
    assert(e && e->id == queue193.freed++);
    delete e;
}
static int cudaEventSynchronize(cudaEvent_t e) {
    auto& q = queue193;
    assert(e->id == 2*q.layer+1 && e->serial > 0 && e->serial < q.issued);
    q.submit(Op::reuse);
    if (cudaGetLastError()) return 1;
    q.completed = std::max(q.completed, e->serial);
    ++q.syncs;
    return cudaSuccess;
}
static int cudaEventRecord(cudaEvent_t e, cudaStream_t s) {
    auto& q = queue193;
    bool tail = s == &side_stream;
    assert((tail || s == &main_stream) && e->id == 2*q.layer+tail);
    assert(e->serial <= q.completed);  // HIP forbids overwriting a pending record.
    q.submit(tail ? Op::down : Op::gate);
    if (cudaGetLastError()) return 1;
    e->serial = q.issued;
    return cudaSuccess;
}
static int cudaStreamWaitEvent(cudaStream_t s, cudaEvent_t e, int flags) {
    auto& q = queue193;
    bool join = s == &main_stream;
    assert((join || s == &side_stream) && !flags && e->id == 2*q.layer+join && e->serial == q.issued);
    q.submit(join ? Op::join : Op::wait_gate);
    return cudaGetLastError();
}
namespace pcie {
void stream_phase193(Pull*, unsigned, bool, bool, int, int, int, int, int, cudaStream_t s, bool tail, bool) {
    assert(s == (tail ? &side_stream : &main_stream));
    queue193.submit(tail ? Op::tail : Op::head);
}
void stream_fetch_win(Pull*, unsigned, bool, bool, int, int, bool, int, int, int, cudaStream_t s) {
    assert(s == &main_stream && queue193.fallback);
}
}
namespace graphs { struct Dyn { ~Dyn() {} }; }
namespace gf {
struct MoeWin { int plan_ptr, T, k, grp_ptr, grp_start, grp_ent, n_groups; };
int errors = 9;
int launch_errors() { return errors; }
void moe_win_group(const MoeWin&, cudaStream_t s) {
    assert(s == &main_stream);
    auto& q = queue193;
    q.submit(Op::group);
    if (q.failure == Op::group_counter) ++errors;  // the wrapper already took the HIP error
}
}
namespace x3 {
struct WinArgs {
    int x = 1, h = 2, x_stride = 5120, T = queue193.width, n_embd = 5120, n_ff = 2304;
    int wait_val = 3;
    const int* wait_ptr = &wait_val;
};
bool win_experts(const WinArgs&, cudaStream_t) { std::abort(); }
}
namespace iq {
bool gate_up(int, int, int, cudaStream_t) {
    queue193.submit(Op::gate_up);
    return queue193.failure != Op::gate_bool;
}
bool down(int, int, int, cudaStream_t) {
    queue193.submit(Op::product);
    return queue193.failure != Op::down_bool;
}
}
namespace gg {
constexpr int kFmtMXFP4 = 1, mx_wait_kernel = 2;
int errors = 17;
int launch_errors() { return errors; }
void q8_quant(int src, size_t, int, int, int, int, cudaStream_t) {
    queue193.submit(src == 1 ? Op::input : Op::hidden);
}
constexpr auto iq_act_quant = q8_quant;
struct GateUpK {};
struct DownK {};
template<class K> void launch_groups(int, int, int, int, cudaStream_t) {
    queue193.submit(std::is_same_v<K, GateUpK> ? Op::gate_up : Op::product);
}
void pdl_launch(int, int, int, int, cudaStream_t, const int*, int) { queue193.submit(Op::wait_cpu); }
void check(const char*) { std::abort(); }
bool win_experts_combine(const x3::WinArgs&, cudaStream_t) {
    queue193.submit(Op::combine);
    if (queue193.failure == Op::gg_counter) ++errors;
    return queue193.failure != Op::combine_bool;
}
bool win_experts193(const x3::WinArgs& a, cudaStream_t s, bool skip_combine, cudaEvent_t down193) {
    const bool mx_gu = queue193.mx & 1, mx_d = queue193.mx & 2;
    int ia = 0, m = 0, groups = 6*a.T;
    struct Scratch { int xq, xd, hq, hd; } scratch{}, *sc = &scratch;
#include "gg.inc"
}
bool win_experts(const x3::WinArgs& a, cudaStream_t s) {
    assert(queue193.fallback);
    return win_experts193(a, s, false, nullptr);
}
}

struct Host {
    struct Layer { int il = 0, dev = 0, k_exp = 6, n_exp = 384, nm = 1; bool mtp = false, helper_tab = false; };
    struct LaneDev {
        bool direct = false, integrated = false;
        int blocks = 60, slots = 16, stride = 256;
        cudaStream_t cs = &side_stream;
        bool vram = true, dflag = true;
    };
    struct Class { bool fixed193 = false; };
    std::array<Class,1> ln_cls{};
    struct { int seqs = 1; } o;
    struct { int nl = 40, n_mtp = 3; } g;
    struct { int n = 0; unsigned seq = 1; } ln_job;
    bool cache123 = true, store = false, graphs_on = false, ln_zc = true, ln_zc_all_live = false;
    bool ln_zc_nowait = false, ln_pool = true;
    std::vector<int> rank131{1};
    std::atomic<bool> ln_no_done{false};
    int ln_readers = 1, drained = 0, ln_win_max = 16;
    void lane_wait() { ++drained; ln_job.n = 0; }
#include "launch.inc"
};

// The extracted launch sites use the same return-on-error convention as ds4_model.cu.
#define CK(call) do { if ((call) != cudaSuccess) { err = #call; return false; } } while (0)
struct Pipeline : Host {
    struct Dev {
        int plan_ptr = 1, grp_ptr = 2, grp_start = 3, grp_ent = 4, n_groups = 5;
#include "events.inc"
    } d;
    ChunkDrainFlags drain_flags;
    std::string err;
    LaneDev ln_dev[1]{};
    Pull ln_pull[1]{};
    struct Plan { bool async = true; } wplan;
    bool rh_mir() const { return false; }
    int lane_win_class(int) const { return 0; }
    int lane_mats(const Layer&) const { return 0; }
    bool create() {
#include "create.inc"
        armed193 = ln_cls[0].fixed193 = true;
        return true;
    }
    ~Pipeline() {
        active_flags = nullptr;
#include "destroy.inc"
        assert(queue193.made == queue193.freed);
    }
    bool run(int il, int T = 5) {
        Layer l;
        l.il = il;
        const int D = 5120, FF = 2304, kWin = 16, nm = 1, slot = 0;
        const bool ln_win = true, lead = true, hd_tok = false, late = false;
        const auto& wp = wplan;
        struct { int fmt = gg::kFmtMXFP4; } lay;
        auto& q = queue193;
        active_flags = &drain_flags;
        q.layer = il;
        q.width = T;
        q.last = q.failure == Op::prior;
        q.next = q.fallback ? Op::group : d.down193[il]->serial ? Op::reuse : Op::head;
        const unsigned sq = q.fallback ? 1 : ++q.issued;
        auto s = &main_stream;
#include "pipeline.inc"
        assert(q.next == Op::done && !q.last);
        return true;
    }
};
#undef CK

static void events() {
    auto& q = queue193;
    for (int limit : {0, 1, 39, 79}) {
        q = {};
        q.capacity = limit;
        Pipeline p;
        assert(!p.create() && q.made == limit);
    }
    q = {};
    {
        Pipeline p;
        assert(p.create() && q.made == 80);
        // Keep all 40 pairs outstanding, then revisit in both directions and without an intervening layer.
        for (int round = 0; round < 4; ++round) {
            q.mx = round;
            for (int i = 0; i < 40; ++i) {
                int il = round == 2 ? 39-i : i;
                assert(p.run(il, 4+i%3) && p.d.sent193[il]);
                assert(q.syncs == std::max(0, q.issued-40));
            }
            if (!round) assert(!q.completed);
            q.fallback = true;
            for (int il : {-1, 40, 42}) assert(p.run(il));
            p.armed193 = false;
            assert(p.run(0));
            p.armed193 = true;
            assert(p.run(39, 3));
            q.fallback = false;
        }
        assert(p.run(39) && p.run(39));
        assert(q.issued == 162 && q.syncs == 122 && !p.drain_flags.is_drain_broken());
        assert(!drains && !device_drains);
    }
    int failures = 0;
    for (int mx : {0, 3}) {
        for (int i = 0; i < int(Op::none); ++i) {
            const Op fault = Op(i);
            if (fault == Op::done || (mx && fault != Op::gate_up && fault != Op::product)) continue;
            q = {};
            Pipeline p;
            assert(p.create() && p.run(13));
            q.failure = fault;
            q.mx = mx;
            assert(!p.run(13) && !p.err.empty());
            if (fault == Op::group_counter) assert(q.next == Op::input);
            if (fault == Op::gate_bool) assert(q.next == Op::hidden);
            if (fault == Op::down_bool) assert(q.next == Op::wait_cpu);
            assert(p.drain_flags.is_drain_broken() && p.drain_flags.need_reset());
            p.drain_flags.clear_need_reset();
            assert(p.drain_flags.is_drain_broken());
            ++failures;
            assert(drains == 2*failures && !device_drains);
        }
    }
    std::printf("PASS  40 event pairs, 162 split visits, 122 reuses, 20 fallback visits, %d injected failures\n", failures);
}

static void guards(bool on) {
    Host h;
    h.start();
    Host::Layer l;
    Host::LaneDev d;
    auto mode = [&](int lc = 0, bool ordinary = true, int width = 4, unsigned seq = 1, int stream = 1) {
        return h.use193(l,d,lc,width,seq,stream == 1 ? &main_stream : stream == 2 ? d.cs : nullptr,ordinary);
    };
    assert(h.armed193 == on && h.audit193);
    for (int i = 0; i < 16; ++i)
        for (int w = 1; w <= 16; ++w)
            assert(mode(0, true, w) == (on && w >= 4 && w <= 6));
    Pull p{};
    p.pad[0] = 4;
    p.pad[1] = 2;
    h.receipt(&p);
    assert(!h.copied193 && !h.matrices193);
    p.pad[1] = 1;
    h.receipt(&p);
    assert(h.copied193 == unsigned(on) && h.matrices193 == 4u*on);
    h.ln_job.n = 1;
    h.drain();
    assert(h.drained == 1);
    h.audit193 = false;
    assert(!mode(-1) && !mode(1) && !mode(0,false));
    assert(!mode(0,true,4,0) && !mode(0,true,6,0x7fffffffu));
    assert(!mode(0,true,4,3,2) && !mode(0,true,5,21,0));
    for (auto *v : {&h.store,&h.graphs_on,&h.ln_zc,&h.ln_zc_all_live,&l.mtp,&l.helper_tab,
                    &d.direct,&d.integrated,&d.vram,&d.dflag,&h.ln_cls[0].fixed193,&h.ln_zc_nowait}) {
        *v = !*v;
        assert(!mode());
        *v = !*v;
    }
    d.cs = nullptr;
    assert(!mode());
    d.cs = &side_stream;
    for (int* v : {&l.nm,&l.k_exp,&l.n_exp,&d.slots,&d.blocks,&h.ln_win_max}) {
        int n = *v;
        *v = 0;
        assert(!mode());
        *v = n;
    }
    h.ln_no_done = true;
    assert(!mode());
    for (int* v : {&h.ln_readers,&h.o.seqs,&h.g.nl,&h.g.n_mtp}) {
        ++*v; h.start();
        assert(!h.ln_cls[0].fixed193);
        --*v;
    }
    h.cache123 = false; h.start();
    assert(!h.ln_cls[0].fixed193);
    h.cache123 = true;
    h.rank131.clear(); h.start();
    assert(!h.ln_cls[0].fixed193);
    for (const char* bad : {"", "01", "1 ", "2", "-1"}) {
        assert(setenv("DS4_TEST_SPLIT193",bad,1) == 0);
        h.start();
        assert(!h.armed193);
    }
}

struct Summary {
    unsigned cases = 0, missing = 0, deferred = 0;
    size_t bytes = 0;
};

static void window(Summary& z, int width, unsigned grid, unsigned live, unsigned pinned,
                   unsigned fail, bool reverse, bool late) {
    const unsigned seq = stamp + z.cases;
    const size_t units = grid * 256 + 11, stride = units*3;
    const Mats mats{{0,units*16,units*32},{(units-1)*16-3,(units-5)*16,(units-2)*16-15}};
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
    std::array<Addr,kPullEnt> plan;
    plan.fill(sentinel);
    for (int i = 0; i < kSlots; ++i) {
        if (!(live & (1u<<i))) continue;
        p.src[i] = (Addr)(blob.data()+i*stride);
        if (i%2) p.dst[i] = (Addr)(landing.data()+i*stride);
        for (int r = 0; r < 3; ++r) {
            if (pinned & (1u<<i)) p.mat[i][r] = (Addr)(mapped.data()+i*stride+r*units);
            p.ready[i][r] = seq-1;
        }
    }
    for (int e = 0; e < kPullEnt; ++e) p.ent[e] = (signed char)(e%(kSlots+2)-1);
    auto phase = [&](int copy) {
        std::vector<Block> blocks(grid);
        for (unsigned j = 0; j < grid; ++j) {
            auto& b = blocks[j];
            b.blockIdx = {j};
            b.gridDim = {grid};
            for (unsigned tid = 0; tid < b.blockDim.x; ++tid)
                b.tasks.push_back(b.launch<true>({tid},&p,seq,flags.data(),(uint8_t*)staging.data(),
                    stride*16,mats,copy,nullptr,nullptr,kSlots,plan.data(),width*8));
        }
        for (int tick = 0; tick < 160; ++tick) {
            if (copy == 2) {
                if (tick == 2) p.seq = seq;
                for (int i = 0; i < kSlots; ++i) {
                    if (!(live & (1u<<i))) continue;
                    if (tick == (late ? 23 : 5)) p.bad[i] = (fail>>i)&1;
                    if (tick == 6) p.ready[i][0] = seq;
                    if (tick == 13) p.ready[i][1] = seq;
                    if (tick == 25+(i*13)%17) p.ready[i][2] = seq;
                }
            }
            unsigned complete = 0;
            for (unsigned j = 0; j < grid; ++j) {
                auto& b = blocks[(reverse ^ (copy >= 3)) ? grid-1-j : j];
                complete += b.advance();
                if (copy == 2 || complete < grid) assert(p.done == seq-1);
            }
            if (complete == grid) {
                if (copy == 2 && live) {
                    for (int i = 0; i < kSlots; ++i)
                        if (live & (1u<<i)) assert(p.ready[i][2] == seq);
                }
                assert(flags[kPullCnt] == 0 && p.done == (copy == 2 ? seq-1 : seq));
                return;
            }
        }
        std::abort();
    };
    auto verify = [&](bool tail) {
        for (int e = 0; e < kPullEnt; ++e) {
            int i = p.ent[e];
            bool valid = e < width*8 && i >= 0 && i < kSlots && ((live & ~fail) & (1u<<i));
            Addr addr = valid ? (p.dst[i] ? p.dst[i] : (Addr)(staging.data()+i*stride)) : sentinel;
            assert(plan[e] == addr);
        }
        for (int i = 0; i < kSlots; ++i) {
            const bool valid = (live & ~fail) & (1u<<i);
            if (!tail && valid && p.mat[i][2]) ++z.deferred;
            for (int r = 0; r < 3; ++r) {
                const bool now = valid && (r < 2 || tail || !p.mat[i][2]);
                const size_t n = (mats.bytes[r]+15)/16;
                // A late failed read may leave gate/up bytes in an unpublished destination.
                if (late && (live & fail & (1u<<i)) && r < 2) continue;
                for (size_t j = 0; j < units; ++j) {
                    size_t at = i*stride+r*units+j;
                    const auto& want = now && j<n ? (p.mat[i][r] ? mapped : blob)[at] : blank;
                    assert(!std::memcmp(&staging[at], i%2 ? &blank : &want,16));
                    assert(!std::memcmp(&landing[at], i%2 ? &want : &blank,16));
                    z.bytes += 32;
                }
            }
        }
    };
    phase(2);
    verify(false);
    const auto saved = plan;
    assert(!p.pad[0] && !p.pad[1]);
    phase(reverse ? 4 : 3);
    assert(p.pad[0] == (reverse ? unsigned(__builtin_popcount(live & pinned & ~fail)) : 0));
    assert(p.pad[1] == (reverse ? seq : 0));
    assert(plan == saved);
    verify(true);
    z.missing += __builtin_popcount(live & fail);
    ++z.cases;
}

int main(int argc, char** argv) {
    if (argc > 1 && !std::strcmp(argv[1], "events")) {
        events();
        return 0;
    }
    if (argc > 1) {
        ChunkDrainFlags joined, abandoned, retry;
        { Host::Drain193 guard; guard.arm(&main_stream, &side_stream, joined); guard.side = nullptr; }
        assert(!drains && !device_drains && !joined.is_drain_broken());
        { Host::Drain193 guard; guard.arm(&main_stream, &side_stream, abandoned); }
        assert(drains == 2 && !device_drains && abandoned.is_drain_broken());
        fail_stream = true;
        { Host::Drain193 guard; guard.arm(&main_stream, &side_stream, retry); }
        assert(drains == 4 && device_drains == 1 && retry.is_drain_broken());
        return 0;
    }
    bool on = std::getenv("DS4_TEST_SPLIT193")[0] == '1';
    guards(on);
    const Totals a = exercise<false>(int(on)), b = exercise<true>(int(on));
    assert(a.cases == b.cases && a.bytes == b.bytes && a.barriers == b.barriers);
    std::printf("PASS  %u original and %u fallback schedules in mode %d\n", a.cases, b.cases, int(on));
    if (!on) return 0;
    Summary z;
    for (int w : {4,5,6}) for (bool rev : {false,true}) for (unsigned grid : {1u,3u}) {
        window(z,w,grid,0,0,0,rev,false);
        window(z,w,grid,0xffff,0xffff,0,rev,false);
        window(z,w,grid,0xffff,0,0,rev,false);
        for (bool late : {false,true}) window(z,w,grid,0xfffd,0x5555,0xa088,rev,late);
        for (int i = 0; i < kSlots; ++i) window(z,w,grid,1u<<i,1u<<i,0,rev,false);
    }
    window(z,6,60,0x9007,0x8001,2,true,true);
    assert(z.cases == 253 && z.missing && z.deferred);
    std::printf("PASS  %u split schedules, %u deferred matrices, %u failed slots, %zu bytes checked\n",
                z.cases,z.deferred,z.missing,z.bytes);
}
