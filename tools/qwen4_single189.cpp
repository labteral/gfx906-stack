// Compare the three real HIP bodies on a host. Only dispatch calls use stubs.
#include "gfx906_lanes.hpp"
#include <limits>
#include <random>
#define __HIPCC__ 1
#define STRATA_HIP_GFX906 1
#define STRATA_Q4_OPT 1
#define STRATA_TEST_SINGLE189 1
constexpr int RT_MAX_THREADS = 512, RTP_NT = 256;
#include "fast.inc"
#include "resident.inc"
#include "plan.inc"

struct Result {
    std::array<int, 10> ids;
    std::array<float, 10> weight;
    alignas(8) std::array<int32_t, 8192> plan;
    uint32_t err = 0;
    Result() {
        ids.fill(3);
        weight.fill(0.125f);
        plan.fill(-997);
    }
};

static void verify() {
    std::mt19937 rng(906);
    std::array<float, 256> logits;
    std::array<int32_t, 256> slots;
    std::array<unsigned long long, 256> offsets;
    std::array<uint8_t, 256*64> cache{};
    auto f = [](float x) { return std::isfinite(x); };
    int errors = 0, tests = 0, ordered = 0;
    unsigned counter = 0;
    for (int j = 0; j < 1024; ++j) {
        for (int i = 0; i < 256; ++i) {
            slots[i] = (i*163+j)%256;
            offsets[i] = (255-i)*64;
            float v = (int(rng()%2049)-1024)/64.0f;
            switch (j%16) {
                case 0: v = 0.0f; break;
                case 1: v = float(i%3); break;
                case 2: v = i == 255 ? 1e4f : -1e4f; break;
                case 3: v = i < 128 ? -0.0f : 0.0f; break;
                case 4: v = i == 7 ? std::numeric_limits<float>::quiet_NaN() : v; break;
                case 5: v = i == 3 ? INFINITY : v; break;
                case 6: v = -INFINITY; break;
                case 7: v = i < 128 ? 1.0f : std::nextafter(1.0f, 2.0f); break;
                case 8: v = i == 0 ? 50.0f : float(i%32); break;
                case 9: v = float(i%64)/8.0f; break;
                case 10: v = -float(i%2)*2e3f; break;
                default: break;
            }
            logits[i] = v;
        }
        Result a, b;
        const int cap = std::array<int,4>{8,16,128,512}[(j/16)%4];
        const auto off = (j/64)%2 ? offsets.data() : nullptr;
        run_block(256, [&] {
            return router_top10_fast_kernel<false>(logits.data(),1,256,8,a.ids.data()+1,a.weight.data()+1);
        });
        if ((j/128)%2) slots[a.ids[1]] = -1;
        run_block(128, [&] {
            return resident_plan_kernel<128,false>(a.ids.data()+1,8,8,slots.data(),256,cache.data(),off,64,
                                                    a.plan.data()+2,cap,nullptr,0,&a.err);
        });
        run_block(256, [&] {
            return router_top10_plan_kernel(logits.data(),1,256,8,b.ids.data()+1,b.weight.data()+1,
                                             slots.data(),cache.data(),off,64,b.plan.data()+2,cap,&b.err,&counter);
        });
        assert(a.ids == b.ids && !std::memcmp(a.weight.data(), b.weight.data(), sizeof(a.weight)));
        assert(a.plan == b.plan && a.err == b.err && counter == 0);
        assert(a.err == (j/128)%2 && a.plan.front() == -997 && a.plan.back() == -997);
        assert(a.ids[0] == 3 && a.ids[9] == 3 && a.weight[0] == .125f && a.weight[9] == .125f);
        if (std::all_of(logits.begin(),logits.end(),f)) {
            for (int r = 1; r <= 8; ++r) {
                assert(0 <= a.ids[r] && a.ids[r] < 256 && f(a.weight[r]));
                for (int t = 1; t < r; ++t) assert(a.ids[t] != a.ids[r]);
                if (j%16 == 0 || j%16 == 3) assert(a.ids[r] == r-1);
                if (r > 1) assert(a.weight[r] <= a.weight[r-1]);
            }
            if (!a.err) assert(a.plan[2] == 8 && a.plan[3] == 8 && a.plan[4] == 0);
            ++ordered;
        }
        ++tests;
        errors += a.err;
    }
    assert(tests == 1024 && errors == 512 && ordered == 832);
    std::printf("PASS  %d single-row comparisons, %d finite, %d missing residents\n", tests, ordered, errors);
}

#include "args.inc"
#include "gate.inc"
enum class WeightKind { Bf16InF32, Other };
struct WeightRef { WeightKind kind; const void* data; };
struct WeightTable { WeightRef* r; };
struct LayerView {
    const WeightTable& t;
    LayerView(const WeightTable& x, int64_t) : t(x) {}
    const WeightRef* get(const char*) const { return t.r; }
};
struct ModelGeometry { int n_layers=40,n_embd=2048,n_ff=512,n_expert=256,n_expert_used=8; };
static bool native_bf16_projections, prefer_native;
static bool native_router_enabled() { return prefer_native; }
namespace strata::core {
static bool q4_router_fast(int n, int k) { return n == 256 && k == 8; }
}
struct Dispatch {
    int single = 0, multi = 0, picks = 0;
    bool accepted = false, gate = false, plan = false;
    bool operator==(const Dispatch&) const = default;
};
static Dispatch got;
namespace strata::kernels {
static void bf16_gemv_fp32_mmvf(const float*, const uint16_t*, float*, int64_t in, int64_t out, void*) {
    assert(in == 2048 && out == 256);
    ++got.single;
}
static void router_top10(const float*, int, int, int, int*, float*, void*) { ++got.picks; }
static bool bf16_gemv_fp32_mmvf_multi_aux_gfx906(...) { ++got.multi; return true; }
static bool gfx906_wide_router(...) { ++got.multi; return true; }
static void bf16_gemv_fp32_mmvf_cols(...) { ++got.multi; }
}
namespace control {
#include "baseline.inc"
}
namespace trial {
#include "trial.inc"
}

static void dispatch(bool active) {
    int launched = 0;
    for (int n : {0, 1, 2, 8, 9, 16, 64}) for (int which = 0; which < 26; ++which)
    for (int aux = 0; aux < 2; ++aux) {
        uint16_t weight = 1;
        int32_t id = 0;
        uint8_t bytes = 0;
        uint32_t err = 0;
        unsigned counter = 0;
        unsigned long long offset = 0;
        float value = 0;
        void* stream = &counter;
        RoutePlanArgs rp{&id,&bytes,nullptr,64,&id,8,&err,&counter};
        WeightRef route{WeightKind::Bf16InF32, &weight};
        WeightTable table{&route};
        ModelGeometry g;
        int k = 8, layer = 0;
        native_bf16_projections = true;
        prefer_native = false;
        switch (which) {
            case 1: g.n_layers = 39; break;
            case 2: g.n_embd = 4096; break;
            case 3: g.n_ff = 768; break;
            case 4: g.n_expert = 512; break;
            case 5: g.n_expert_used = 6; break;
            case 6: k = 7; break;
            case 7: layer = -1; break;
            case 8: layer = 40; break;
            case 9: rp.counter = nullptr; break;
            case 10: rp.res_layer = nullptr; break;
            case 11: rp.cache_base = nullptr; break;
            case 12: rp.plan = nullptr; break;
            case 13: rp.capx = 7; break;
            case 14: rp.blob = 0; break;
            case 15: stream = nullptr; break;
            case 16: native_bf16_projections = false; break;
            case 17: prefer_native = true; break;
            case 18: table.r = nullptr; break;
            case 19: route.kind = WeightKind::Other; break;
            case 20: route.data = nullptr; break;
            case 21: break; // caller supplies no plan
            case 22: rp.slot_off = &offset; rp.blob = 0; break;
            case 23: layer = 39; break;
            case 24: rp.plan_err = nullptr; break;
            case 25: rp.capx = 512; break;
        }
        auto record = [&](auto fn) {
            got = {};
            got.accepted = fn(table,g,layer,k,&value,&value,&id,&value,n,aux ? &weight : nullptr,
                              &value,which == 21 ? nullptr : &rp,got.gate,got.plan,stream);
            return got;
        };
        auto a = record(control::moe_route_window_g906);
        auto b = record(trial::moe_route_window_g906);
        if (n != 1 || (which > 0 && which < 22)) { assert(a == b); continue; }
        assert(!a.accepted && !a.plan && !a.single);
        if (b.accepted) {
            assert(!b.gate && b.single == 1 && !b.multi && b.picks + int(b.plan) == 1);
            launched += b.plan;
        } else assert(a == b);
        assert(b.plan == active);
    }
    assert(launched == (active ? 10 : 0));
}

int main(int argc, char** argv) {
    assert(argc == 2);
    if (!std::strcmp(argv[1],"math")) verify();
    else dispatch(!std::strcmp(argv[1],"active"));
}
