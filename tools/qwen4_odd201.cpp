// CPU replay of the extracted Q4 Lite kernels. No HIP libraries or model data.
#include "gfx906_lanes.hpp"
#include <atomic>
#include <bit>
#include <numeric>
#include <random>
#include "strata/core/geometry.hpp"
#include "strata/core/weights.hpp"
#include "strata/kernels/fused_gr.hpp"

#define STRATA_HIP_GFX906 1
#define STRATA_GR_FAST_BUILD 1
#define STRATA_TEST_ODD201 1
#define __HIPCC__ 1
#define __device__
#define __forceinline__ inline
#define __expf expf
#define __hip_atomic_load(p, order, scope) (*(p))
#define __builtin_amdgcn_s_sleep(x) std::abort()
#define __builtin_amdgcn_ds_swizzle(v, mask) __shfl_xor_sync(0xffffffffu, v, ((mask) >> 10))
using namespace strata::kernels;
using namespace strata::core;
using cudaStream_t = void*;
struct alignas(16) float4 { float x,y,z,w; };
struct alignas(16) uint4 { uint32_t x,y,z,w; };
struct half2 { _Float16 x,y; };
static half2 make_half2(_Float16 x, _Float16 y) { return {x,y}; }
static _Float16 __float2half(float x) { return _Float16(x); }
static float4 make_float4(float x, float y, float z, float w) { return {x,y,z,w}; }
static float __uint_as_float(uint32_t x) { return std::bit_cast<float>(x); }
static float __int_as_float(int x) { return std::bit_cast<float>(x); }
static int __float_as_int(float x) { return std::bit_cast<int>(x); }
// Current Linux math headers can already declare rsqrtf. Keep the replay
// substitution local to this translation unit, after all system headers.
#define rsqrtf(x) (1.0f / sqrtf(x))

#include "geometry.inc"
static_assert(N == 2048 && HC == 4 && LR == 256 && H_TILE == 1024 && DOWN_BLOCKS == 32 && UPM_BLOCKS == 128);
// Exercise the actual staged-capacity calculation and per-device cache.
// Device 0 reports no opt-in. The others provide 8 KiB per simulated slot.
static int device = kFusedGrMaxT, g_gr_fast = -1;
static std::atomic<int> g_variant[64]{};
static void cudaGetDevice(int* d) { *d=device; }
enum { cudaDevAttrMaxSharedMemoryPerBlockOptin, cudaFuncAttributeMaxDynamicSharedMemorySize,
       cudaFuncAttributePreferredSharedMemoryCarveout };
static void cudaDeviceGetAttribute(int* size, int attr, int d) {
    assert(d==device && attr==cudaDevAttrMaxSharedMemoryPerBlockOptin);
    *size=8192*d;
}
namespace strata { static int smem_optin_of(int n) { return n; } }
template<int, int=kFusedGrMaxT, bool=false> static void gr_down_multi_kernel() {}
template<int, bool> static void gr_down_staged_kernel() {}
static void cudaFuncSetAttribute(void (*)(), int, int) {}
static void cudaGetLastError() {}
#include "selectors.inc"
static GrMulti slice(const FusedGrArgs* a, int n_tok, float* xn_scratch) {
#include "slice.inc"
}
static bool eligible(int T, int n, int mode, int half) {
    ModelGeometry g = kCompiledGeometry;
    const bool batch_rec_ = mode == 1, tree_rec_ = mode == 2, split_ = mode == 3;
    constexpr int kVerifyMaxT = kWindowMaxT;
    unsigned zero = 0, *qcnt_ = mode == 4 ? nullptr : &zero;
    int64_t N = g.n_embd + (mode == 5), HC = g.hc + (mode == 6);
    g.hc_lr += mode == 7;
    g.n_layers += mode == 8;
    g.n_expert += mode == 9;
    g.n_expert_used += mode == 10;
    g.n_ff += mode == 11;
    WeightRef w[4];
    w[0].kind = WeightKind::F32;
    for (int i = 1; i < 4; ++i) w[i].kind = WeightKind::Bf16InF32;
    if (mode >= 12 && mode <= 15) w[mode-12].kind = WeightKind::Verbatim;
    const WeightRef* wn[2]{w,w}, *wd[2]{w+1,w+1}, *wu[2]{w+2,w+2}, *wi[2]{w+3,w+3};
#include "gate.inc"
}

struct Launch {
    int tg = -1, grid = 0, norm = 0, down = 0, up = 0;
    size_t sm = 0;
    int stamps = 0, dispatch = 0;
    bool operator==(const Launch&) const = default;
};
static Launch got;
template<int TG>
static void record(int blocks, int threads, size_t sm, cudaStream_t, const GrMulti& m,
                   unsigned* cnt, int norm, int down, int up) {
    assert(got.tg == -1 && threads == 256 && blocks == norm+down+up && cnt && cnt == m.a[0].one_cnt);
    got = {TG, blocks, norm, down, up, sm};
}
static void gpu_stamp(unsigned long long*, int slot, void*) { assert(slot == 27+got.stamps); ++got.stamps; }
namespace strata::dispatch {
constexpr int kHc = 1;
static void kernel(int kind, int, int, int n, int t, int width) {
    assert(kind == kHc && n == N && t == width && t*HC == got.norm);
    ++got.dispatch;
}
}

// Check each vector read against its tile and every result's writer against TG=1.
struct Coverage {
    int stores[kFusedGrMaxT][LR+HC]{};
    int tiles[kFusedGrMaxT][DOWN_BLOCKS+1]{};
    int down_loads = 0, up_loads = 0, staged = 0, width = 0;
    const uint16_t* weights = nullptr;
    size_t bytes = 0;
    const float* xn = nullptr;
    const float4* dyn = nullptr;
};
static Coverage hits;
static bool within(const void* ptr, const void* start, size_t bytes) {
    const uintptr_t p = uintptr_t(ptr), base = uintptr_t(start);
    return p%16 == 0 && p >= base && bytes >= 16 && p-base <= bytes-16;
}
static uint4 __ldg(const uint4* p) {
    assert(within(p, hits.weights, hits.bytes));
    if (hits.width) ++hits.down_loads;
    else ++hits.up_loads;
    return *p;
}
static void check_copy(const void* dst, const void* src) {
    assert(within(src, hits.xn, hits.width*D*sizeof(float)));
    assert(within(dst, hits.dyn, hits.width*2*H_TILE*sizeof(float)));
    ++hits.staged;
}
static void check_tile(const GrMulti& m, int bx, int by, int width, unsigned* cnt, unsigned target) {
    const int first = by*width;
    assert(cnt == m.a[0].one_cnt+3 && target == unsigned(m.T*HC) && *cnt == target);
    assert(bx >= 0 && bx <= DOWN_BLOCKS && first >= 0 && first+width <= m.T);
    if (width == 2) assert(first%2 == 0 && first+2 < m.T);
    for (int t = first; t < first+width; ++t) assert(++hits.tiles[t][bx] == 1);
    hits.width = width;
    hits.weights = bx == DOWN_BLOCKS ? m.a[0].w_inject : m.a[0].w_down + bx*WARPS*D;
    hits.bytes = (bx == DOWN_BLOCKS ? HC : WARPS)*D*sizeof(uint16_t);
    hits.xn = m.xn + first*D;
}
static void check_store(int k, int row, bool inject, int lane) {
    assert(0 <= k && k < kFusedGrMaxT && lane == 0 && 0 <= row && row < (inject ? HC : LR));
    assert(++hits.stores[k][row+(inject ? LR : 0)] == 1);
}
// A nested HIP helper is a block-wide call. Lane zero replays the entire
// helper here, with its own barrier/shuffle state, then restores threadIdx.
template<class F> void collective(F make) {
    if (threadIdx.x == 0) {
        run_block(THREADS, make);
        threadIdx.x = 0;
    }
}
#include "primitives.inc"
static_assert(sizeof(GrQ81) == 36);
namespace control {
#include "control.inc"
}
namespace trial {
#include "trial.inc"
}

static Launch launch(const GrMulti& m, bool patched, bool solo, int variant = kHcStaged) {
    got = {};
    unsigned long long stamps[32]{};
    if (patched) trial::launch_multi(m, variant, nullptr, stamps, 27, true, solo);
    else control::launch_multi(m, variant, nullptr, stamps, 27);
    assert(got.dispatch == int(got.tg >= 0) && got.stamps == 2*got.dispatch);
    return got;
}

static void dispatch_cases(bool enabled) {
    alignas(16) unsigned counters[N/32+16]{};
    alignas(16) float x[8]{};
    alignas(16) uint16_t w[16]{};
    uint8_t bytes[36]{};
    int active = 0;
    for (int t = 1; t <= kFusedGrMaxT; ++t) for (int half : {0,1}) for (int mode = 0; mode <= 37; ++mode) {
        GrMulti m{};
        m.T = t;
        m.xn = x;
        for (int j = 0; j < t; ++j) {
            auto& a = m.a[j];
            a.R = a.w_norm = a.bo_prev = x;
            a.apply = true;
            a.w_down = a.w_up = a.w_inject = w;
            a.q8_cnt = counters;
            a.one_cnt = counters+N/32+8;
            a.q8_mixed = half ? bytes : nullptr;
        }
        auto& first = m.a[0];
        auto& last = m.a[t-1];
        device = mode==33 ? std::max(1,t-1) : mode==36 ? 0 : kFusedGrMaxT;
        g_variant[device].store(env_variant());
        switch (mode) {
            case 16: first.one_cnt = nullptr; break;
            case 17: first.one_cnt++; break;
            case 18: last.one_cnt = nullptr; break;
            case 19: last.q8_cnt = nullptr; break;
            case 20: first.w_norm++; break;
            case 21: first.w_down++; break;
            case 22: first.w_up++; break;
            case 23: first.w_inject++; break;
            case 24: first.w_inject = nullptr; break;
            case 25: first.q8_down = bytes; break;
            case 26: first.q8_up = bytes; break;
            case 27: first.q8_inject = bytes; break;
            case 28: last.s_down = x; break;
            case 29: last.s_up = x; break;
            case 30: last.R++; break;
            case 31: last.bo_prev++; break;
            case 32: m.xn++; break;
            case 34: g_variant[device].store(kHcSplit); break;
            case 35: first.s_down = x; break;
            case 37: g_variant[device].store(kHcPlain); break;
        }
        int tile=0;
        assert(down_chunk(true,&tile)==(device ? device : 6) && tile==N);
        const int variant=::fused_gr_variant();
        bool solo = eligible(t,t,mode,half);
        auto a = launch(m,false,false,variant);
        assert(a == launch(m,true,false,variant)); // ordinary calls and slices of larger windows
        auto b = launch(m,true,solo,variant);
        if (enabled && ((mode == 0 && (t == 5 || t == 7)) || (mode == 36 && t == 5))) {
            assert(a.tg == 1 && a.down == 33*t && a.sm == 10240);
            assert(b.tg == 0 && b.down == 33*((t+1)/2) && b.sm == 16384);
            assert(b.norm == t*4 && b.up == 128 && b.dispatch == 1 && b.stamps == 2);
            ++active;
        } else assert(a == b);
    }
    for (int t = 1; t <= kWindowMaxT; ++t) for (int n : {5,7})
        if (t != n) assert(!eligible(t,n,0,0));
    assert(active == (enabled ? 6 : 0));
}

template<class T> static bool exact(const std::vector<T>& x, const std::vector<T>& y) {
    return x.size() == y.size() && !std::memcmp(x.data(), y.data(), x.size()*sizeof(T));
}
static uint16_t bf16(float x) { return uint16_t(std::bit_cast<uint32_t>(x) >> 16); }
struct Weights {
    std::vector<uint16_t> down, up, inject;
    std::vector<float> norm;
    Weights() : down(LR*D), up(D*LR), inject(HC*D), norm(D) {
        std::mt19937 rng(201);
        for (auto* values : {&down, &up, &inject})
            for (auto& x : *values) x = bf16((int(rng()%2049)-1024)/32768.0f);
        for (auto& x : norm) x = (int(rng()%2049)-1024)/1024.0f;
        norm[0] = 1.0f;
        // A finite negative input divided by +infinity yields exactly -0.
        // The next row contains both BF16 zero signs and yields +0.
        for (int i = 0; i < 2*D; ++i) down[i] = bf16(i%2 ? -0.0f : 0.0f);
        down[0] = bf16(-4096.0f);
    }
};
struct Rows {
    std::vector<float> r, bo, prev, xn, lo, rs, inj, mixed;
    std::vector<uint8_t> q8;
    Rows(int t, int seed) : r(t*D), bo(t*N), prev(t*HC), xn(t*D,NAN), lo(t*LR,NAN), rs(t*HC,NAN),
        inj(t*HC,NAN), mixed(t*N,NAN), q8(t*(N/32)*36,0xa5) {
        std::mt19937 rng(seed);
        for (auto* values : {&r, &bo, &prev})
            for (auto& x : *values) x = (int(rng()%65537)-32768)/32768.0f;
        for (int i = 0; i < t; ++i) {
            r[i*D] = 1.0f;
            r[i*D+1] = -0.0f;
            bo[i*N] = 0.0f;
            bo[i*N+1] = -0.0f;
            if (i == t-1) for (int d = 2; d < N; ++d) r[i*D+d] = d%2 ? -0.0f : 0.0f;
        }
    }
    GrMulti args(const Weights& w, bool apply, bool quant, unsigned* counters) {
        FusedGrArgs a[kFusedGrMaxT];
        int t = int(r.size())/D;
        for (int k = 0; k < t; ++k) {
            auto& x = a[k];
            x.R = x.R_out = r.data()+k*D;
            x.bo_prev = apply ? bo.data()+k*N : nullptr;
            x.inj_prev = apply ? prev.data()+k*HC : nullptr;
            x.apply = apply;
            x.w_norm = w.norm.data();
            x.w_down = w.down.data();
            x.w_up = w.up.data();
            x.w_inject = w.inject.data();
            x.lo = lo.data()+k*LR;
            x.rs = rs.data()+k*HC;
            x.inject_out = inj.data()+k*HC;
            x.mixed = mixed.data()+k*N;
            x.q8_cnt = counters;
            x.one_cnt = counters+N/32+8;
            x.q8_mixed = quant ? q8.data()+k*(N/32)*36 : nullptr;
        }
        return slice(a,t,xn.data());
    }
    void compare(const Rows& b) const {
        assert(exact(r,b.r) && exact(xn,b.xn) && exact(lo,b.lo) && exact(rs,b.rs));
        assert(exact(inj,b.inj) && exact(mixed,b.mixed) && exact(q8,b.q8));
        for (auto* v : {&r,&xn,&lo,&rs,&inj,&mixed})
            for (float x : *v) assert(std::isfinite(x));
    }
};

// Validate the optional q8_1 image even if both replays were to skip a group.
static void check_q8(const Rows& rows, bool quant) {
    if (!quant) {
        for (auto byte : rows.q8) assert(byte == 0xa5);
        return;
    }
    for (size_t j = 0; j < rows.mixed.size(); j += 32) {
        float sum[32], peak = 0.0f;
        for (int i = 0; i < 32; ++i) {
            sum[i] = rows.mixed[j+i];
            peak = fmaxf(peak, fabsf(sum[i]));
        }
        for (int n = 16; n; n >>= 1) for (int i = 0; i < n; ++i) sum[i] += sum[i+n];
        const float d = q8_1_finite(q81_div(peak,127.0f));
        GrQ81 expected{q8_1_ds(d,sum[0]), {}};
        for (int i = 0; i < 32; ++i) expected.qs[i] = q8_1_quant(rows.mixed[j+i], d, peak);
        assert(!std::memcmp(&expected, rows.q8.data()+(j/32)*sizeof(GrQ81), sizeof(expected)));
    }
}

// A separate TG=1 oracle uses the increasing chunk order and only the
// reduction nodes that contribute to lane zero. No staging, no vector loads.
static void oracle(const GrMulti& m) {
    for (int t = 0; t < m.T; ++t) {
        const auto& a = m.a[t];
        assert(std::bit_cast<uint32_t>(a.lo[0]) == 0x80000000u && std::bit_cast<uint32_t>(a.lo[1]) == 0u);
        for (int r = 0; r < LR+HC; ++r) {
            const uint16_t* w = r < LR ? a.w_down+r*D : a.w_inject+(r-LR)*D;
            float acc[32]{};
            for (int i = 0; i < D; i += 8) {
                float dot = 0.0f;
                for (int j = 0; j < 8; ++j)
                    dot = fmaf(__uint_as_float(uint32_t(w[i+j]) << 16), m.xn[t*D+i+j], dot);
                acc[(i/8)%32] += dot;
            }
            for (int n = 16; n; n >>= 1) for (int i = 0; i < n; ++i) acc[i] += acc[i+n];
            const float x = acc[0]/HC;
            const float expected = r < LR ? x/(1.0f+expf(-x)) : acc[0];
            const float actual = r < LR ? a.lo[r] : a.inject_out[r-LR];
            assert(std::bit_cast<uint32_t>(actual) == std::bit_cast<uint32_t>(expected));
        }
    }
}

// Vary the number of tickets in flight. Delay blocks waiting on an earlier
// phase and complete any ready block. Ticket acquisition and all four counter
// updates are extracted from the kernel. This is a dependency model only.
template<bool Trial>
static void replay(GrMulti& m, int limit, std::mt19937& rng) {
    const auto plan = launch(m,Trial,Trial);
    const int groups = Trial ? (m.T+1)/2 : m.T;
    assert(plan.tg == (Trial ? 0 : 1) && plan.down == (DOWN_BLOCKS+1)*groups);
    assert(plan.norm == m.T*HC && plan.up == UPM_BLOCKS && plan.sm == (Trial ? 16384 : 10240));
    std::vector<float4> lds(plan.sm/sizeof(float4));
    unsigned* cnt = m.a[0].one_cnt;
    hits = {};
    hits.dyn = lds.data();
    std::vector<int> physical(plan.grid);
    std::iota(physical.begin(),physical.end(),0);
    std::shuffle(physical.begin(),physical.end(),rng);
    std::vector<int> pending[3];
    int issued = 0, finished[3]{}, overtakes = 0;
    for (int done = 0; done < plan.grid; ++done) {
        threadIdx.x = 0;
        while (issued < plan.grid && issued-done < limit) {
            int tk = Trial ? trial::issue(cnt) : control::issue(cnt);
            assert(tk == issued++);
            pending[(tk >= plan.norm)+(tk >= plan.norm+plan.down)].push_back(tk);
        }
        int phase = cnt[3] < unsigned(plan.norm) ? 0 : cnt[1] < unsigned(plan.down) ? 1 : 2;
        auto& ready = pending[phase];
        assert(!ready.empty());
        const int i = rng()%ready.size(), tk = ready[i];
        ready[i] = ready.back();
        ready.pop_back();
        overtakes += tk != done;
        blockIdx.x = physical[tk];
        hits.width = 0;
        hits.weights = m.a[0].w_up;
        hits.bytes = D*LR*sizeof(uint16_t);
        std::memset(lds.data(),0xff,plan.sm);
        run_block(THREADS, [&] {
            if constexpr (Trial)
                return trial::one<0>(m,cnt,plan.norm,plan.down,plan.up,tk,lds.data());
            else
                return control::one<1>(m,cnt,plan.norm,plan.down,plan.up,tk,lds.data());
        });
        ++finished[phase];
        if (done+1 != plan.grid) {
            assert(cnt[0] == unsigned(issued) && cnt[3] == unsigned(finished[0]) &&
                   cnt[1] == unsigned(finished[1]) && cnt[2] == unsigned(finished[2]));
        }
    }
    assert(limit == 1 || overtakes > 0);
    assert(finished[0] == plan.norm && finished[1] == plan.down && finished[2] == plan.up);
    for (int i = 0; i < 4; ++i) assert(!cnt[i]);
    for (int i = 0; i < N/32; ++i) assert(!m.a[0].q8_cnt[i]);
    for (int t = 0; t < kFusedGrMaxT; ++t) {
        for (int x : hits.stores[t]) assert(x == (t < m.T));
        for (int x : hits.tiles[t]) assert(x == (t < m.T));
    }
    assert(hits.down_loads == groups*(LR+HC)*(D/8));
    assert(hits.up_loads == D*LR/8 && hits.staged == m.T*(DOWN_BLOCKS+1)*(D/4));
}

static void math() {
    Weights w;
    std::mt19937 rng(906);
    alignas(16) unsigned counters[N/32+16]{};
    for (int i = N/32; i < N/32+16; ++i) if (i < N/32+8 || i >= N/32+12) counters[i] = 0xdeadbeef;
    int pairs = 0, rows = 0;
    for (int t : {5,7}) for (int test = 0; test < 4; ++test) {
        Rows a(t, rng()), b = a;
        auto ma = a.args(w,test&1,test&2,counters);
        auto mb = b.args(w,test&1,test&2,counters);
        replay<false>(ma, 37, rng);
        replay<true>(mb, std::array<int,4>{1,7,64,512}[test], rng);
        a.compare(b);
        oracle(mb);
        check_q8(b, test&2);
        for (int i = N/32; i < N/32+16; ++i) if (i < N/32+8 || i >= N/32+12) assert(counters[i] == 0xdeadbeef);
        ++pairs;
        rows += t*(LR+HC);
    }
    std::printf("PASS  %d full control/trial pairs, %d oracle rows, both zero signs, pending write and Q8 tail on/off\n",
                pairs, rows);
    std::puts("PASS  vector extents, lane-zero writers, tile coverage, shuffled phase completions and counter reuse");
}
int main(int argc, char** argv) {
    assert(argc == 2);
    if (!std::strcmp(argv[1],"math")) math();
    else dispatch_cases(!std::strcmp(argv[1],"active"));
}
