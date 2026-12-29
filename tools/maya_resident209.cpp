// CPU-only. Execute the real membership, grouping, Q8_K, merge and final combine bodies.
// Intermediates and down values are synthetic. No GPU or model weights are required.
#include <array>
#include <atomic>
#include <cassert>
#include <map>
#include <memory>
#include <string>
#ifdef NDEBUG
#error "Run with assertions enabled"
#endif
#include "sim.inc"
#include "quant.inc"
#undef __syncthreads
#define __syncthreads() ((void)0)
static float __fmaf_rn(float a, float b, float c) { return std::fma(a, b, c); }
#include "combine.inc"
constexpr int kWin = 16, kPicks = 8, D = 5120;
static_assert(K == 2304);
constexpr int cudaSuccess = 0;
static int drains = 0, device_drains = 0, stream_failure = 0;
static int cudaStreamSynchronize(int*) { ++drains; return stream_failure; }
static int cudaDeviceSynchronize() { ++device_drains; return 0; }
static int gg_errors = 0, gf_errors = 0;
namespace gg {
using ::kFmtMXFP4;
int launch_errors() { return gg_errors; }
#include "supports.inc"
}
namespace gf {
int launch_errors() { return gf_errors; }
}
struct ChunkDrainFlags {
    bool broken = false;
    void mark_drain_broken() { broken = true; }
};

struct Host {
    struct Layer {
        int k_exp = 6, n_exp = 384, nm = 1, n_cls = 1;
        bool mtp = false, helper_tab = false;
        x3::ExpertLayout lay = Window(4, iq::kIQ1_S).a.lay;
    };
    int side{}, main{};
    struct LaneDev {
        bool direct = false, integrated = false, vram = true, dflag = true, plan2 = true;
        int blocks = 60, slots = 16;
        cudaStream_t cs = nullptr;
    };
    struct Class { bool fixed209 = false; };
    std::array<Class,1> ln_cls{};
    struct { int seqs = 1; } o;
    struct { int nl = 40, n_mtp = 3; } g;
    struct { int n = 0; } ln_job;
    bool cache123 = true, store = false, graphs_on = false, ln_zc = true, ln_zc_all_live = false;
    bool ln_zc_nowait = false, ln_pool = true, lane_picks = false;
    std::vector<int> rank131{1}, devs{0};
    std::atomic<bool> ln_no_done{false};
    int ln_readers = 1, drained = 0, ln_win_max = 16;
    void lane_wait() { ++drained; ln_job.n = 0; }
#include "host.inc"
};

// Force all records to remain pending until an explicit host wait. Exercise
// the same event operations with all 40 layers outstanding at the same time.
struct Event {
    bool pending = false, consumed = false;
    Event* parent = nullptr;
};
static void events() {
    struct {
        Event route209[40]{}, arrived209[40]{};
        bool sent209[40]{};
    } d;
    struct { int il; } l;
    struct { int cs = 2; } LD;
    int s = 1, syncs = 0, records = 0, waits = 0;
    auto cudaEventSynchronize = [&](Event& e) {
        assert(e.pending && e.consumed && e.parent && e.parent->pending && e.parent->consumed);
        ++syncs;
        *e.parent = {};
        e = {};
        return 0;
    };
    auto cudaEventRecord = [&](Event& e, int stream) {
        if (e.pending) return 1;
        e.pending = true;
        ++records;
        if (stream == LD.cs) e.parent = &d.route209[l.il];
        return 0;
    };
    auto cudaStreamWaitEvent = [&](int stream, Event& e, int flags) {
        assert(!flags && e.pending && !e.consumed && (stream == s) == bool(e.parent));
        if (stream == s) assert(e.parent->consumed);
        ++waits;
        e.consumed = true;
        return 0;
    };
    for (int w = 0; w < 8; ++w) {
        for (l.il = 0; l.il < 40; ++l.il) {
#define CK(call) assert((call) == 0)
#include "events.inc"
#undef CK
            assert(cudaEventRecord(d.route209[l.il], s) != 0);
            assert(cudaEventRecord(d.arrived209[l.il], LD.cs) != 0);
        }
    }
    assert(syncs == 7*40 && records == 2*8*40 && records == waits);
}

static void guards(bool on) {
    Host h;
    h.start();
    Host::Layer l;
    Host::LaneDev d;
    d.cs = &h.side;
    auto mode = [&](int width = 4, unsigned seq = 1, bool ordinary = true) {
        return h.use209(l, d, 0, width, seq, &h.main, ordinary);
    };
    assert(h.armed209 == on && h.audit209);
    for (int i = 0; i < 16; ++i)
        for (int w = 1; w <= 16; ++w)
            assert(mode(w) == (on && w >= 4 && w <= 6));
    if (on) {
        h.residentPicks209 = 51;
        h.pulledPicks209 = 50;
        h.paired209 = 45;
    }
    h.ln_job.n = 1;
    h.finish();
    assert(h.drained == 1);
    assert(!mode(4,0) && !mode(4,0x7fffffffu) && !mode(4,1,false));
    assert(!h.use209(l,d,-1,4,1,&h.main,true) && !h.use209(l,d,1,4,1,&h.main,true));
    assert(!h.use209(l,d,0,4,1,d.cs,true) && !h.use209(l,d,0,4,1,nullptr,true));
    auto reject = [&](auto& value, auto bad) {
        auto saved = value;
        value = bad;
        assert(!mode());
        value = saved;
    };
    reject(l.mtp,true); reject(l.nm,2); reject(l.k_exp,5); reject(l.n_exp,128);
    reject(l.n_cls,2); reject(l.helper_tab,true);
    reject(d.direct,true); reject(d.integrated,true); reject(d.vram,false); reject(d.dflag,false);
    reject(d.plan2,false); reject(d.slots,0); reject(d.blocks,0); reject(d.cs,nullptr);
    reject(h.store,true); reject(h.graphs_on,true); reject(h.ln_zc,false); reject(h.ln_zc_all_live,true);
    reject(h.ln_zc_nowait,true); reject(h.lane_picks,true); reject(h.ln_win_max,0);
    h.ln_no_done = true; assert(!mode()); h.ln_no_done = false;
    h.devs.push_back(1); assert(!mode()); h.devs.pop_back();
    for (int i = 0; i < 3; ++i) reject(l.lay.gg_type[i],iq::kIQ4_NL);
    l.lay.gg_type[2] = iq::kIQ2_XXS;
    assert(mode() == on);
    if (!on) return;
    h.o.seqs = 2; h.start(); assert(!mode());
    h.o.seqs = 1; h.ln_readers = 2; h.start(); assert(!mode());
    h.ln_readers = 1; h.rank131.clear(); h.start(); assert(!mode());
    for (int bad = 0; bad != 2; ++bad) {
        ChunkDrainFlags flags;
        stream_failure = bad;
        {
            Host::Drain209 drain;
            drain.main = &h.main;
            drain.side = &h.side;
            drain.flags = &flags;
            drain.gfStart = gf_errors;
            drain.ggStart = gg_errors;
            assert(drain.clean());
            if (bad) ++gf_errors;
            else ++gg_errors;
            assert(!drain.clean());
        }
        assert(flags.broken);
    }
    assert(drains == 4 && device_drains == 1);
}

static long long cases = 0, active_rows = 0, values = 0, changed = 0;
using Groups = std::map<Plan,std::vector<int>>;
static Groups grouped(Window& w, bool* needed) {
    w.group(needed);
    Groups result;
    for (int i = 0; i < w.count; ++i) {
        const auto key = w.ptr[i];
        assert(!result.count(key));
        result[key] = std::vector<int>(w.ent+w.start[i],w.ent+w.start[i+1]);
    }
    return result;
}

static void trial(int t, int down, int scenario, std::mt19937& rng) {
    Window ref(t,down), res(t,down), pull(t,down);
    Host::Snapshot209 audit{};
    const int n = t*8;
    for (int e = 0; e < n; ++e) {
        if ((e&7) >= 6) continue;
        // Repeat experts across positions. Keep origins disjoint by pointer.
        int id = (e%8+3*(e/8))%10;
        int kind = scenario < 3 ? scenario : (id+scenario)%3;
        if (scenario == 3 && e == 1) kind = 0;  // failed arrival leaves zero
        Plan ptr = 0x100000000ull + 4096ull*id;
        if (kind == 1) res.plan[e] = ptr;
        if (kind == 2) pull.plan[e] = ptr;
        ref.plan[e] = res.plan[e] | pull.plan[e];
        audit.before[e] = res.plan[e];
        audit.arrived[e] = pull.plan[e];
    }
    bool a[kWinEnt]{}, b[kWinEnt]{}, c[kWinEnt]{};
    auto original = grouped(ref,a), split = grouped(res,b), extra = grouped(pull,c);
    for (const auto& pair : extra) assert(split.insert(pair).second);
    assert(original == split);
    std::vector<float> h(n*K), scale(n*K/32), scale2(n*K/32,-7781.f), x(n*K, NAN);
    std::vector<int8_t> q(n*K), q2(n*K, 73);
    for (int j = 0; j < n*K; ++j) {
        h[j] = (int(rng()%2049)-1024)*0.0009765625f;
        if (j%256 < 2) h[j] = j%256 ? -4.25f : 4.25f;
        if (scenario == 4 && j%512 >= 256) h[j] = 0.0f;
    }
    grid = dim3(K/256,n);
    invoke = [&] { return baseline::q8k_quant_kernel(h.data(),K,K,q.data(),scale.data()); };
    execute();
    grid = dim3(K/256,6,t);
    std::vector<float> p(n*D,NAN), p2(n*D,NAN);
    auto partial = [&](int e, float* row, int8_t* src, const float* d) {
        for (int r = 0; r < D; ++r) {
            int i = (e*K + r%K);
            row[e*D+r] = src[i]*d[i/32] + (r%7-3)*0.001f;
        }
    };
    for (int pass = 0; pass < 2; ++pass) {
        const bool* needed = pass ? c : b;
        const Plan* active = pass ? pull.plan : res.plan;
        for (int e = 0; e < n; ++e)
            if (needed[e]) std::copy_n(&h[e*K],K,&x[e*K]);
        invoke = [&] { return candidate::q8k_part209<K>(x.data(),q2.data(),scale2.data(),active,
                                                        pass ? res.plan : nullptr); };
        execute(needed);
        for (int e = 0; e < n; ++e) {
            if (needed[e]) {
                assert(!std::memcmp(&q[e*K], &q2[e*K], K));
                assert(!std::memcmp(&scale[e*K/32], &scale2[e*K/32], K/32*sizeof(float)));
                partial(e,p2.data(),q2.data(),scale2.data());
                partial(e,p.data(),q.data(),scale.data());
                ++active_rows;
            } else if (!b[e]) {
                for (int j = 0; j < K; ++j) assert(q2[e*K+j] == 73);
                for (int j = 0; j < K/32; ++j) assert(scale2[e*K/32+j] == -7781.f);
            }
            assert(res.plan[e] == (pass ? ref.plan[e] : audit.before[e]));
            if (pass) audit.after[e] = res.plan[e];
        }
    }
    int nr = 0, np = 0;
    assert(audit.check(t,nr,np));
    assert(nr+np == std::count(a,a+n,true));
    audit.after[0] ^= 1;
    assert(!audit.check(t,nr,np));
    audit.after[0] ^= 1;
    audit.arrived[7] = 8;
    assert(!audit.check(t,nr,np));
    audit = {};
    audit.before[0] = audit.after[0] = audit.arrived[1] = audit.after[1] = 42;
    assert(!audit.check(t,nr,np));
    std::vector<float> weights(n), cpu(t*D), shared(t*D), y(t*D), z(t*D);
    for (auto v : {&weights, &cpu, &shared})
        for (auto& f : *v) f = (int(rng()%1171)-441)*0.00012345f;
    std::vector<int> flags(t,1);
    auto combine_all = [&](Window& w, const float* part, float* out) {
        CombArgs args{};
        args.plan_ptr = w.plan; args.plan_w = weights.data(); args.part = part;
        args.cpu_part = cpu.data(); args.cpu_stride = D; args.cpu_flag = flags.data();
        args.sh_out = shared.data(); args.out = out; args.out_stride = D; args.k = 6; args.n_embd = D;
        for (int row = 0; row < t; ++row)
            for (int i = 0; i < D; ++i) {
                blockIdx = dim3(i/128,row);
                threadIdx.x = i%128;
                phase = 0;
                mx_combine_kernel(args);
            }
    };
    combine_all(ref,p.data(),y.data());
    combine_all(res,p2.data(),z.data());
    assert(!std::memcmp(y.data(),z.data(),y.size()*sizeof(float)));
    for (int i = 0; i < t*D; ++i) {
        assert(std::isfinite(z[i]));
        const int row = i/D;
        float wrong = 0;
        for (int j = 5; j >= 0; --j) {
            int e = row*8+j;
            wrong = std::fma(weights[e], ref.plan[e] ? p[e*D+i%D] : 0.0f, wrong);
        }
        changed += (wrong+cpu[i])+shared[i] != z[i];
    }
    values += y.size();
    ++cases;
}

int main(int argc, char** argv) {
    assert(argc == 2);
    const bool active = std::atoi(argv[1]);
    guards(active);
    if (!active) return 0;
    events();
    std::mt19937 rng(209);
    for (int t = 4; t <= 6; ++t)
        for (int down : {iq::kIQ1_S,iq::kIQ2_XXS})
            for (int scenario = 0; scenario < 8; ++scenario) trial(t,down,scenario,rng);
    assert(changed > 0);
    std::printf("PASS  %lld synthetic windows, %lld active rows, %lld exact combined FP32 values, "
                "%lld differences with reversed sum\n",cases,active_rows,values,changed);
}
