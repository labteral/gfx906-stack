// Execute the pinned Qwen4 selectors, both resident plans and their host status consumers.
#include "gfx906_lanes.hpp"
#include <atomic>
#include <numeric>
#include <random>
#include <string>
#define __HIPCC__ 1
#define STRATA_HIP_GFX906 1
#define STRATA_TEST_FINITE196 1
constexpr int RT_MAX_THREADS = 512, RTP_NT = 256, RW_PER = 8;
namespace old {
#include "before.inc"
}
namespace fixed {
#include "after.inc"
}

namespace host {
constexpr int kResidentPlanNarrow = 128, kResidentPlanMax = 512;
static int launched;
static void check(const char*) {}
template<class... A> void resident_plan(A...) { launched = -1; }
template<int W, bool Partial, class... A> void resident_plan_kernel(A...) {
    static_assert(!Partial);
    launched = W;
}
#include "dispatch.inc"

static void test() {
    float w = 1;
    int32_t p = 0;
    uint32_t err = 0;
    unsigned count = 0;
    for (int n : {0, 1, 8, 16, 128, 136, 512, 520}) for (int missing : {0, 1, 2}) {
        launched = 0;
        bool ok = resident_plan196(&w, 2048, missing == 1 ? nullptr : &w, nullptr, n, 8, &p, 256, nullptr, nullptr,
                                   64, &p, 512, &p, missing == 2 ? nullptr : &err);
        assert(ok == (n == 0 || (!missing && n%8 == 0 && n <= 512)));
        assert(launched == (!ok ? 0 : n == 0 ? -1 : n <= 128 ? 128 : 512));
    }
    for (int n : {1, 2, 32, 33}) for (bool missing : {false,true}) {
        bool ok = router_top10_plan_gfx906(nullptr, n, 256, 8, nullptr, nullptr, &p, nullptr, nullptr,
                                           64, &p, 512, missing ? nullptr : &err, &count, &p, &w, 2048);
        assert(ok == (!missing && n <= 32));
    }
    for (int status : {0,1,2,3}) {
        err = status;
        std::atomic<bool> blocked{false};
        std::string message;
        assert(plan196_ok(&err,blocked,message) == (status == 0));
        assert(err == 0 && message.empty() == (status == 0) && blocked.load() == (status != 0));
        if (status) assert(message.find(status == 1 ? "not in VRAM" : "invalid Qwen4") != std::string::npos);
    }
    std::atomic<bool> stopped{false};
    std::string msg;
    assert(!plan196_ok(nullptr,stopped,msg) && stopped.load() && !msg.empty());
    assert(!batch_self_commit_on() && !q4_router_fast(256,8));
    std::puts("PASS  narrow and wide dispatch, fused status, sticky errors and restart latch");
}
}

enum Route { Block, Wave, Fast, Serial, Fused };
struct Result {
    std::array<int,514> ids;
    std::array<float,514> weights;
    alignas(8) std::array<int32_t,8192> plan;
    uint32_t err = 0;
    unsigned count = 0;
    Result() {
        ids.fill(-7);
        weights.fill(-7.0f);
        plan.fill(-997);
    }
    bool same(const Result& other) const {
        return ids == other.ids && !std::memcmp(weights.data(),other.weights.data(),sizeof(weights)) &&
               plan == other.plan && err == other.err && count == other.count;
    }
};

struct Window {
    std::array<float,256*64> logits{};
    std::array<int32_t,256> resident{};
    std::array<uint8_t,256*64> cache{};
    std::array<unsigned long long,256> offsets{};
    std::vector<int> order;
    int rows = 2;
    bool indirect = false;
    int columns = 17;
    std::vector<float> parts;

    template<int NT, bool Guard>
    void plan(Result& a) {
        const auto off = indirect ? offsets.data() : nullptr;
        blockIdx.x = 0; gridDim.x = 1;
        run_block(NT, [&] {
            if constexpr (Guard)
                return fixed::resident_plan_kernel<NT,false>(a.ids.data()+1,rows*8,8,resident.data(),256,cache.data(),
                            off,64,a.plan.data()+2,rows*8,nullptr,0,&a.err,a.weights.data()+1,parts.data()+1,columns);
            else
                return old::resident_plan_kernel<NT,false>(a.ids.data()+1,rows*8,8,resident.data(),256,cache.data(),
                            off,64,a.plan.data()+2,rows*8,nullptr,0,&a.err);
        });
    }

    template<bool Guard>
    void run(Route route, Result& a, unsigned initial = 0) {
        const int count = rows*8*columns;
        parts.assign(count+2, NAN);
        parts.front() = -2; parts.back() = -3;
        int* ids = a.ids.data()+1;
        float* w = a.weights.data()+1;
        const auto off = indirect ? offsets.data() : nullptr;
        gridDim.x = rows;
        a.err = initial;
        a.plan.fill(-997);
        assert(!a.count && (route != Fused || rows <= 32));
        for (int t : order) {
            blockIdx.x = t;
            run_block(route == Wave ? 64 : 256, [&] {
#define CHOOSE(fn, ...) do { if constexpr (Guard) return fixed::fn(__VA_ARGS__); \
                              else return old::fn(__VA_ARGS__); } while (0)
                switch (route) {
                    case Block: CHOOSE(router_top10_kernel,logits.data(),rows,256,8,ids,w);
                    case Wave: CHOOSE(router_top10_wave_kernel,logits.data(),rows,256,8,ids,w);
                    case Fast: CHOOSE(router_top10_fast_kernel<false>,logits.data(),rows,256,8,ids,w);
                    case Serial: CHOOSE(router_top10_fast_kernel<true>,logits.data(),rows,256,8,ids,w);
                    case Fused:
                        if constexpr (Guard)
                            return fixed::router_top10_plan_kernel(logits.data(),rows,256,8,ids,w,resident.data(),
                                    cache.data(),off,64,a.plan.data()+2,rows*8,&a.err,&a.count,parts.data()+1,columns);
                        else
                            return old::router_top10_plan_kernel(logits.data(),rows,256,8,ids,w,resident.data(),
                                    cache.data(),off,64,a.plan.data()+2,rows*8,&a.err,&a.count);
                }
#undef CHOOSE
                std::abort();
            });
            if (route == Fused && t != order.back()) assert(a.plan[2] == -997 && a.err == initial);
        }
        if (route != Fused) {
            if (rows <= 16) plan<128,Guard>(a);
            else plan<512,Guard>(a);
        }
        assert(parts.front() == -2 && parts.back() == -3);
        for (int i = 1; i <= count; ++i) {
            if (Guard && a.plan[2] == 0) assert(parts[i] == 0.0f && !std::signbit(parts[i]));
            else assert(std::isnan(parts[i]));
        }
        assert(!a.count && a.plan.front() == -997 && a.plan.back() == -997);
        assert(a.ids[0] == -7 && a.ids[1+8*rows] == -7 && a.weights[0] == -7 && a.weights[1+8*rows] == -7);
    }

    void reset(int n) {
        rows = n;
        order.resize(rows);
        std::iota(order.begin(),order.end(),0);
        std::iota(resident.begin(),resident.end(),0);
        for (int i = 0; i < 256; ++i) offsets[i] = (255-i)*64;
        logits.fill(0.0f);
    }

    void poison(int t, int kind) {
        auto row = logits.data()+256*t;
        if (kind == 0) row[7] = NAN;
        if (kind == 1) row[253] = INFINITY;
        if (kind == 2) std::fill_n(row,256,-INFINITY);
    }
};

static void regression(Window& a) {
    int accepted = 0, rejected = 0;
    for (Route route : {Block, Wave, Fast, Serial, Fused}) for (int bad = 0; bad < 3; ++bad)
        for (bool reverse : {false,true}) for (bool indirect : {false,true}) {
            Result reference;
            for (int history : {0,64,-1}) {
                a.reset(2);
                a.columns = 2048;
                a.indirect = indirect;
                if (reverse) std::reverse(a.order.begin(),a.order.end());
                Result x;
                if (history >= 0) {
                    std::fill_n(a.logits.data()+256+history,8,8.0f);
                    a.run<false>(route,x);
                    assert(!x.err);
                } else {
                    std::fill_n(x.ids.data()+9,8,3);
                    std::fill_n(x.weights.data()+9,8,0.125f);
                }
                std::fill_n(a.logits.data()+256,256,0.0f);
                a.poison(1,bad);
                Result y = x;
                a.run<false>(route,x);
                a.run<true>(route,y);
                assert(!x.err && x.plan[2] == (history == 64 ? 16 : 8) && x.plan[3] == 16);
                assert(y.err == 2 && !y.plan[2] && !y.plan[3] && !y.plan[4]);
                for (int i = 0; i < 8; ++i) {
                    assert(x.ids[9+i] == (history < 0 ? 3 : history+i));
                    assert(y.ids[9+i] == i && y.weights[9+i] == 0.0f);
                }
                if (!history) reference = y;
                else assert(y.same(reference));
                ++accepted; ++rejected;
            }
        }
    std::printf("PASS  two rows with reused buffers, %d stale plans accepted before, %d rejected after\n",
                accepted,rejected);
}

static void faults(Window& a) {
    for (Route route : {Fast,Fused}) {
        a.reset(2);
        a.resident.fill(-1);
        Result x;
        a.run<true>(route,x,2);
        assert(x.err == 3);
        a.reset(2);
        a.poison(0,0);
        a.run<true>(route,x,1);
        assert(x.err == 3);
    }
    // A neutral placeholder must not promote a tail pick in a different row.
    int ids[16] = {0,1,2,3,4,5,6,7, 8,9,10,11,12,13,14,0};
    float weights[16]{};
    std::fill_n(weights+8,8,0.125f);
    a.reset(2);
    a.resident[0] = -1;
    run_block(128,[&]{ return old::route_tail_renorm_kernel<128>(ids,weights,a.resident.data(),2,8,256,7); });
    assert(weights[15] == 0.125f);
    run_block(128,[&]{ return fixed::route_tail_renorm_kernel<128>(ids,weights,a.resident.data(),2,8,256,7); });
    assert(weights[15] == 0.0f);
    for (int i = 8; i < 15; ++i) assert(weights[i] == 1.0f/7);
    std::puts("PASS  either error order, empty plan cleanup and isolated partial tail ranking");
}

int main() {
    host::test();
    Window a;
    regression(a);
    faults(a);
    std::mt19937 rng(196);
    int valid = 0, rejected = 0, missing = 0, positions = 0;
    for (int n : {1,2,3,8,16,17,32,33,64}) for (int c = 0; c < 12; ++c) {
        a.reset(n);
        a.columns = c == 6 ? 2048 : 17;
        a.indirect = c%2;
        std::shuffle(a.order.begin(),a.order.end(),rng);
        for (int t = 0; t < n; ++t) for (int i = 0; i < 256; ++i) {
            float x = float(int(rng()%2049)-1024)/64.0f;
            switch ((c+t)%6) {
                case 0: x = 0; break;
                case 1: x = i == 255 ? -1e4f : -INFINITY; break;
                case 2: x = i%32 == 31 ? 20.0f : -1000.0f; break;
                case 3: x = i == 7 ? -INFINITY : 1.0f; break;
                case 4: x = i == 127 ? 0x1p-28f : 0.0f; break;
            }
            a.logits[256*t+i] = x;
        }
        const int bad = c < 6 ? -1 : c%3 == 0 ? 0 : c%3 == 1 ? n/2 : n-1;
        if (bad >= 0) a.poison(bad,(c-6)/2);
        if (c == 4 || c == 5 || c == 11) a.resident.fill(-1);
        for (Route route : {Block, Wave, Fast, Serial, Fused}) {
            if (route == Fused && n > 32) continue;
            Result x;
            for (int i = 1; i <= n*8; ++i) {
                x.ids[i] = int(rng()%256);
                x.weights[i] = float(1+rng()%31)/32;
            }
            Result y = x;
            a.run<false>(route,x);
            a.run<true>(route,y);
            if (bad < 0) {
                assert(x.same(y));
                assert(y.err == unsigned(c==4 || c==5));
                if (y.err) ++missing;
                ++valid;
            } else {
                assert(y.err == unsigned(c == 11 ? 3 : 2) && !y.plan[2] && !y.plan[3] && !y.plan[4]);
                for (int i = 1; i <= n*8; ++i) {
                    if ((i-1)/8 == bad) {
                        assert(y.ids[i] == (i-1)%8 && y.weights[i] == 0.0f);
                    } else {
                        assert(x.ids[i] == y.ids[i] && !std::memcmp(&x.weights[i],&y.weights[i],sizeof(float)));
                    }
                }
                ++rejected;
            }
            positions += n;
        }
    }
    assert(valid == 258 && missing == 86 && rejected == 258);
    std::printf("PASS  %d controls including %d missing residents, %d malformed windows rejected, %d positions\n",
                valid,missing,rejected,positions);
}
