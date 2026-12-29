// Compare the pinned S6 kernels with two shape-specialized selectors.
#include "gfx906_lanes.hpp"
#include <numeric>
#include <random>
#define __HIPCC__ 1
#define STRATA_HIP_GFX906 1
#define STRATA_TEST_SELECT194 1
constexpr int RT_MAX_THREADS = 512, RTP_NT = 256;
static unsigned visits;
namespace base {
#include "base.inc"
}
namespace trial {
#include "trial.inc"
}

// Replace launch syntax only. The caller code including its environment checks is extracted.
namespace dispatch {
using cudaError_t = int;
constexpr int cudaSuccess = 0;
static int cudaGetLastError() { return 0; }
static const char* cudaGetErrorString(int) { return ""; }
static int chosen;
template<bool Serial, int W = 0, class... A> void router_top10_fast_kernel(A...) { chosen = Serial ? -2 : W; }
template<int W = 0, class... A> void router_top10_plan_kernel(A...) { chosen = 100+W; }
template<class... A> void router_top10_kernel(A...) { chosen = -1; }
#include "dispatch.inc"

static void check(int expected) {
    for (int n : {128, 256, 512}) for (int k : {1, 7, 8, 10, 32}) for (int mode : {0, 1, 2}) {
        chosen = -5;
        launch_generic(nullptr, 1, n, k, nullptr, nullptr, nullptr, mode);
        int width = n == 256 && k == 8 ? expected : 0;
        assert(chosen == (mode == 0 ? -1 : mode == 2 ? -2 : width));
    }
    const char* rf = std::getenv("STRATA_HIP_ROUTER_FAST");
    const bool plan = !std::getenv("STRATA_GFX906_ROUTE_PLAN");
    int32_t stub = 0;
    unsigned counter = 0;
    for (int n : {128, 256}) for (int k : {7, 8}) for (int t : {0, 1, 2, 8, 32, 33, 40})
        for (int missing = 0; missing < 5; ++missing) {
            chosen = -5;
            bool ok = router_top10_plan_gfx906(nullptr, t, n, k, nullptr, nullptr, missing == 1 ? nullptr : &stub,
                                                nullptr, nullptr, 64, missing == 2 ? nullptr : &stub, 256, nullptr,
                                                missing == 3 ? nullptr : &counter, missing == 4 ? nullptr : &stub);
            bool eligible = plan && (rf ? rf[0] != '0' : k == 8) && n == 256 && t > 0 && t*k <= 256 && !missing;
            assert(ok == eligible);
            assert(chosen == (eligible ? 100 + (k == 8 ? expected : 0) : -5));
        }
}
}

struct Result {
    std::array<int, 258> ids;
    std::array<float, 258> weights;
    alignas(8) std::array<int32_t, 4096> plan;
    uint32_t err = 0;
    unsigned count = 0;
    Result() {
        for (int i = 0; i < 258; ++i) {
            ids[i] = (i*37+3)%256;
            weights[i] = (i%13+1) / 32.0f;
        }
        plan.fill(-997);
    }
    bool equal(const Result& other) const {
        return ids == other.ids && !std::memcmp(weights.data(),other.weights.data(),sizeof(weights)) &&
               plan == other.plan && err == other.err && count == other.count;
    }
};

struct Window {
    std::array<float,256*32> logits{};
    std::array<int32_t,256> slots{};
    std::array<unsigned long long,256> offsets{};
    std::array<uint8_t,256*64> cache{};
    std::vector<int> order;
    int rows = 1;
    bool indirect = false;
    int capacity = 256;

    template<int W, bool Fused>
    Result run() {
        visits = 0;
        Result result;
        gridDim.x = rows;
        int* ids = result.ids.data()+1;
        float* w = result.weights.data()+1;
        const auto off = indirect ? offsets.data() : nullptr;
        int32_t* pl = result.plan.data()+2;
        for (int t : order) {
            blockIdx.x = t;
            run_block(256, [&] {
                if constexpr (Fused) {
                    if constexpr (W < 0)
                        return base::router_top10_plan_kernel(logits.data(),rows,256,8,ids,w,slots.data(),cache.data(),
                                                               off,64,pl,capacity,&result.err,&result.count);
                    else
                        return trial::router_top10_plan_kernel<W>(logits.data(),rows,256,8,ids,w,slots.data(),cache.data(),
                                                                   off,64,pl,capacity,&result.err,&result.count);
                } else {
                    if constexpr (W < 0)
                        return base::router_top10_fast_kernel<false>(logits.data(),rows,256,8,ids,w);
                    else
                        return trial::router_top10_fast_kernel<false,W>(logits.data(),rows,256,8,ids,w);
                }
            });
            if (Fused && t != order.back()) assert(pl[0] == -997);
        }
        assert(visits == unsigned(W > 0 ? W*rows : 0));
        assert(result.count == 0 && result.plan.front() == -997 && result.plan.back() == -997);
        return result;
    }

    template<bool Fused>
    Result compare() {
        Result old = run<-1,Fused>();
        assert(old.equal(run<0,Fused>()));
        assert(old.equal(run<32,Fused>()));
        assert(old.equal(run<64,Fused>()));
        return old;
    }
};

// Independent reference for rows with a well-defined distribution, including masked logits.
static void reference(const float* logits, const int* ids, const float* w) {
    const float mx = *std::max_element(logits, logits+256);
    std::array<double,256> ex;
    std::array<float,256> p;
    std::array<int,256> order;
    double sum = 0;
    for (int i = 0; i < 256; ++i) {
        ex[i] = std::exp(double(logits[i]) - mx);
        sum += ex[i];
    }
    const float inv = float(1.0/sum);
    for (int i = 0; i < 256; ++i) p[i] = float(ex[i]*inv);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return p[a] > p[b]; });
    double top = 0;
    for (int j = 0; j < 8; ++j) top += p[order[j]];
    for (int j = 0; j < 8; ++j) {
        const float expect = float(double(p[order[j]]) / std::max(top, 0x1p-14));
        assert(ids[j] == order[j] && !std::memcmp(&expect, w+j, sizeof(float)));
    }
}

int main(int argc, char** argv) {
    if (argc > 1) {
        dispatch::check(std::atoi(argv[1]));
        return 0;
    }
    std::mt19937 rng(194);
    Window a;
    int tests = 0, rows = 0, invalid = 0, misses = 0;
    for (int n : {1,2,3,4,6,8,16,32}) for (int case_id = 0; case_id < 32; ++case_id) {
        a.rows = n;
        a.order.resize(n);
        std::iota(a.order.begin(), a.order.end(), 0);
        std::shuffle(a.order.begin(), a.order.end(), rng);
        a.capacity = case_id%4 < 2 ? n*8 : 256;
        a.indirect = case_id%2;
        for (int i = 0; i < 256; ++i) {
            a.slots[i] = (i*163+case_id)%256;
            a.offsets[i] = (255-i)*64;
        }
        for (int t = 0; t < n; ++t) {
            int kind = (t + case_id)%16;
            if (kind >= 13) ++invalid;
            for (int i = 0; i < 256; ++i) {
                float v = float(int(rng()%2049)-1024)/64.0f;
                switch (kind) {
                    case 0: v = 0.0f; break;
                    case 1: v = float(i%3); break;
                    case 2: v = i == 255 ? 1e4f : -1e4f; break;
                    case 3: v = (i%2) ? -0.0f : 0.0f; break;
                    case 4: v = i < 128 ? 1.0f : std::nextafter(1.0f,2.0f); break;
                    case 5: v = i < 8 ? 60.0f : float(i%32); break;
                    case 6: v = float(i%64)/8.0f; break;
                    case 7: v = i%2 ? -2e3f : 0.0f; break;
                    case 8: v = i%32 == 31 ? 20.0f : -1000.0f; break;
                    case 9: v = (i == 9) ? -INFINITY : 5.0f; break;
                    case 10: v = i == 255 ? 0x1p-28f : 0.0f; break; // ties after rounding
                    case 13: if (i == 7) v = NAN; break;
                    case 14: if (i == 3) v = INFINITY; break;
                    case 15: v = -INFINITY; break;
                }
                a.logits[t*256+i] = v;
            }
        }
        const Result fast = a.compare<false>();
        if (case_id >= 16) a.slots[fast.ids[1]] = -1;
        const Result fused = a.compare<true>();
        assert(fast.ids == fused.ids && !std::memcmp(fast.weights.data(),fused.weights.data(),sizeof(fast.weights)));
        assert(fused.err == unsigned(case_id >= 16));
        if (fused.err) ++misses;
        else assert(fused.plan[3] == n*8);
        for (int t = 0; t < n; ++t) {
            int kind = (t+case_id)%16;
            if (kind >= 13) continue;
            const int* ids = fast.ids.data()+1+t*8;
            const float* w = fast.weights.data()+1+t*8;
            reference(a.logits.data()+t*256, ids, w);
            for (int j = 0; j < 8; ++j) {
                assert(ids[j] >= 0 && ids[j] < 256 && std::isfinite(w[j]));
                assert(!j || w[j-1] >= w[j]);
                for (int i = 0; i < j; ++i) assert(ids[i] != ids[j]);
                if (kind == 0 || kind == 3 || kind == 5 || kind == 10) assert(ids[j] == j);
                if (kind == 8) assert(ids[j] == 31+32*j);
                if (kind == 2) assert(ids[j] == (j ? j-1 : 255));
            }
        }
        ++tests;
        rows += n;
    }
    assert(tests == 256 && rows == 2304 && invalid == 432 && misses == 128);
    std::printf("PASS  %d windows, %d positions, %d exceptional rows, %d missing residents, both paths\n",
                tests,rows,invalid,misses);
}
