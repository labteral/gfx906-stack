// CPU-only harness for qwen4_fc210.py. All .inc files come from the pinned engine slice.
#include <algorithm>
#include <exception>
#include <cassert>
#include <cmath>
#include <coroutine>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>
#include "strata/core/geometry.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/window_limits.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/gfx906_wide.hpp"
#include "feature.inc"

using namespace strata;
using namespace strata::core;
using namespace strata::kernels;

#define __device__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define STRATA_PDL_RESTRICT
#define STRATA_PDL_RESTRICT_SM90
#define __HIPCC__ 1
using half = _Float16;
struct alignas(4) half2 { half x, y; };
half __float2half(float f) { return half(f); }
half2 make_half2(half x, half y) { return {x, y}; }
float __low2float(half2 h) { return h.x; }
int STRATA_DP4A(int a, int b, int c) {
    int8_t x[4], y[4];
    std::memcpy(x, &a, 4);
    std::memcpy(y, &b, 4);
    for (int i = 0; i < 4; ++i) c += x[i] * y[i];
    return c;
}

using cudaStream_t = void*;
struct dim3 { int x; dim3(int n = 0) : x(n) {} } blockIdx, threadIdx;
struct cudaDeviceProp { const char* gcnArchName; int warpSize; };
constexpr int cudaSuccess = 0;
cudaDeviceProp device{"gfx906:sramecc-:xnack-", 64};
int current_device = 0;
int cudaGetDevice(int* d) { *d = current_device; return *d < 0 ? 1 : 0; }
int cudaGetLastError() { return cudaSuccess; }
int cudaGetDeviceProperties(cudaDeviceProp* p, int id) { *p = device; return id == 0 ? 0 : 1; }
void pdl_trigger() {}
void pdl_wait() {}
void launch_check() {}

// Synchronize a logical group of 32 or 64 lanes at each shuffle. No GPU runtime is linked.
struct Lane {
    struct promise_type;
    using Handle = std::coroutine_handle<promise_type>;
    struct promise_type {
        float value, peer;
        int offset, width;
        Lane get_return_object() { return {Handle::from_promise(*this)}; }
        std::suspend_always initial_suspend() noexcept { return {}; }
        std::suspend_always final_suspend() noexcept { return {}; }
        void return_void() {}
        void unhandled_exception() { std::terminate(); }
    };
    Handle h;
};
struct shuffle {
    shuffle(float v, int off, int w) : x(v), offset(off), width(w) {}
    float x;
    int offset, width;
    Lane::promise_type* p = nullptr;
    bool await_ready() const noexcept { return false; }
    void await_suspend(Lane::Handle h) {
        p = &h.promise();
        p->value = x;
        p->offset = offset;
        p->width = width;
    }
    float await_resume() const { return p->peer; }
};

template<int Width, class Start>
void replay(int blocks, int threads, int reductions, Start start,
            const std::vector<int>& offsets = {}, int repeat_before = 0) {
    assert(threads % Width == 0);
    assert(offsets.empty() || int(offsets.size()) == reductions);
    for (blockIdx.x = 0; blockIdx.x < blocks; ++blockIdx.x)
        for (int base = 0; base < threads; base += Width) {
            const int end = reductions * (1 + (blockIdx.x < repeat_before));
            Lane::Handle lanes[Width];
            for (auto& h : lanes) h = start().h;
            for (int round = 0; round <= end; ++round) {
                for (int i = 0; i < Width; ++i) {
                    threadIdx.x = base + i;
                    lanes[i].resume();
                    assert(lanes[i].done() == (round == end));
                }
                if (round == end) break;
                for (int i = 0; i < Width; ++i) {
                    auto& p = lanes[i].promise();
                    int expected = offsets.empty() ? (Width / 2 >> (round % (Width == 64 ? 6 : 5)))
                                                   : offsets[round % reductions];
                    assert(p.width == Width && p.offset == expected && expected > 0 && expected < Width);
                    p.peer = lanes[i ^ p.offset].promise().value;
                }
            }
            for (auto h : lanes) h.destroy();
        }
}

namespace strata::kernels {
struct Q80Block;
void count_load(const Q80Block*, int);
#if STRATA_TEST_FC216 == 1
constexpr int projection_rows = 3;
void record_narrow(const void*, const void*, float*, int, int, int, void*);
bool contract_wave = false, wrong_scale = false;
float wave_sum(float scale, float dot, float acc) {
    return contract_wave ? std::fma(scale, dot, acc) : acc + scale * dot;
}
#else
constexpr int projection_rows = 4;
#endif
#include "primitives.inc"
#include "math.inc"
#if STRATA_TEST_FC212 == 1
#include "tile212.inc"
#endif
#include "routes.inc"
static_assert(sizeof(Q80Block) == 34 && sizeof(Q81Block) == 36 && sizeof(int) == 4);
using Q8 = SmallTraits<Q80Block, 8>;
constexpr int N = 2048, cols = projection_rows * 4, count = N * cols;
struct Run {
    int tile = 0;
    std::vector<int> launches;  // quantizer negative, wave positive
    std::vector<Q81Block> image;
    std::vector<float> output = std::vector<float>(count + 2, -1234567.0f);
    std::vector<uint8_t> loads = std::vector<uint8_t>(N * N / 32 * 4);
};
Run* active;
const Q80Block* weights_begin;
void count_load(const Q80Block* p, int iqs) {
    assert(iqs >= 0 && iqs <= 6 && iqs % 2 == 0);
    auto i = size_t(p - weights_begin) * 4 + iqs / 2;
    assert(i < active->loads.size());
    ++active->loads[i];
}

void launch_pdl(decltype(&native_quantize_q8_1_kernel) kernel, dim3 grid, dim3 block, int smem,
                cudaStream_t s, const float* x, Q81Block* y, int n) {
    assert(s && smem == 0 && n % N == 0 && grid.x * block.x == n);
    active->launches.push_back(-n / N);
    replay<32>(grid.x, block.x, 10, [&] { return kernel(x, y, n); });
    active->image.insert(active->image.end(), y, y + n / Q8K);
}
struct Q5KTraits;
struct Q4KTraits;
template<class F, int C, int R, int WP>
void record_wave(int blocks, int threads, int smem, cudaStream_t s, const typename F::Block* w,
                 const Q81Block* x, float* y, int in, int out) {
    static_assert(std::is_same_v<F, Q8>);
    if constexpr ((C == 8 || C == 16) && R == 2 && WP == 2) {
        assert(in == N && out == N && w == weights_begin && s && smem == 0 && blocks == 512 && threads == 128);
        active->launches.push_back(C);
        replay<64>(blocks, threads, C * R * 6, [&] {
            return native_mmvq_wave_kernel<F, C, R, WP>(w, x, y, in, out);
        });
    } else std::abort();
}
// Only Q8_0 can get this far. Fail on any unmodelled branch.
bool dense_i8_tc_type_ok(int type) { assert(type == 8); return true; }
bool dense_i8_tc_mmvq(...) { std::abort(); }
bool q8_packed_mmvq(const void* weights, const void*, float*, int, int, int, void*) {
    assert(!q8_packed_registry().count(weights));
    return false;
}
#include "dispatch.inc"
#if STRATA_TEST_FC216 == 1
#include "qwen4_mixed216.hpp"
#endif
#if STRATA_TEST_FC212 == 1
#include "kernel212.inc"
template<int Tile>
void record212(int blocks, int threads, int smem, cudaStream_t s,
               const Q80Block* w, const Q81Block* x, float* y) {
    assert(w == weights_begin && s && !smem && blocks == 512 && threads == 128);
    assert(active->launches == std::vector<int>{-16});
    active->launches.push_back(16);
    active->tile = Tile;
    replay<64>(blocks, threads, 16 * 2 * 6, [&] { return fc212_kernel<Tile>(w, x, y); });
}
#include "launch212.inc"
#endif
}  // namespace strata::kernels

struct Fixture {
    static constexpr int GGML_Q8_0 = 8, GGML_Q4_0 = 2;
    #include "tensor.inc"
    ModelGeometry model = kCompiledGeometry;
    ModelGeometry* g_ = &model;
    int max_t_ = 4, max_drafts_ = 3, device_ = 0, bm_max_t_ = 0;
    bool force_on_ = false, owns_weights_ = true, q4_ = false;
    std::vector<std::pair<std::string, size_t>> q4_off_;
    std::vector<Tensor> tensors_{{"fc_hidden.weight", "q8_0", N, N, 0, 4456448}};
    std::vector<Q80Block> weights = std::vector<Q80Block>(N * N / 32);
    uint8_t* dense_ = reinterpret_cast<uint8_t*>(weights.data());
    uint8_t* dense4_ = nullptr;
    #include "weights.inc"
    const void* probe(int T = projection_rows, bool coupled = false) {
        #include "gate.inc"
    }

    void reject_mismatches() {
        assert(probe() == dense_ && !probe(projection_rows, true));
        for (int cap = 1; cap <= 9; ++cap)
            for (int t = 1; t <= cap; ++t) {
                max_t_ = cap;
                assert(bool(probe(t)) == (cap >= projection_rows && cap <= 8 && t == projection_rows));
            }
        struct Options {
            int mtp_max_t = 0, spec = 4, pipeline_windows = 0;
            #include "suffix_default.inc"
        };
        auto capacity = [](Options o) {
            #include "capacity.inc"
            return mtp_t;
        };
        Options ordinary;
        assert(capacity(ordinary) == 6);
        ordinary.suffix_draft = 0;
        assert(capacity(ordinary) == 4);
        ordinary.spec = 7;
        ordinary.suffix_draft = 3;
        assert(capacity(ordinary) == 8);
        max_t_ = projection_rows;
        max_drafts_ = projection_rows - 1;
        assert(probe() == dense_);
        max_drafts_ = 1 << 30;
        assert(probe() == dense_);
        auto reject = [&](auto& value, auto bad) {
            const auto saved = value;
            value = bad;
            assert(!probe());
            value = saved;
        };
        reject(max_drafts_, projection_rows - 2); reject(force_on_, true); reject(owns_weights_, false);
        reject(bm_max_t_, 4); reject(q4_, true); reject(dense4_, dense_); reject(dense_, nullptr);
        reject(current_device, -1); reject(current_device, 1);
        reject(device_, -1); reject(device.gcnArchName, "gfx9060"); reject(device.warpSize, 32);
        reject(model.family, ModelFamily::Qwen35Moe);
        for (auto p : {&model.n_embd, &model.hc, &model.hc_lr, &model.n_head, &model.head_dim,
                       &model.n_head_kv, &model.n_layers, &model.n_expert, &model.n_expert_used,
                       &model.n_ff, &model.n_ff_shexp}) reject(*p, *p + 1);
        auto& t = tensors_[0];
        reject(t.name, "fc_embedding.weight"); reject(t.kind, "q4_0"); reject(t.rows, 2047);
        reject(t.cols, 4096); reject(t.off, 2); reject(t.bytes, 4456447);
        auto& reg = q8_packed_registry();
        reg[dense_] = {nullptr, nullptr, N, N};
        assert(!probe());
        reg.clear();
        assert(probe() == dense_);
    }

    void project(Run& run, const float* hn_, const void* fc210, bool control) {
        active = &run;
        weights_begin = weights.data();
        const int T = projection_rows, HC = int(g_->hc), row0 = 0;
        const size_t bytes = native_q8_1_bytes(int(g_->n_head * g_->head_dim), 8);
        assert(bytes == 36864 && bytes == native_q8_1_bytes(N, 16));
        std::vector<Q81Block> buf(bytes / sizeof(Q81Block) + 2);
        std::memset(buf.data(), 0xa5, buf.size() * sizeof(Q81Block));
        auto* xq_ = buf.data() + 1;
        auto* h2_ = run.output.data() + 1;
        void* cs = this;
        int wt_fc_hidden;
        const void* wp_fc_hidden = wq("fc_hidden.weight", wt_fc_hidden);
        if (control) {
            #include "control.inc"
        } else {
            #include "candidate.inc"
        }
        Q81Block poison;
        std::memset(&poison, 0xa5, sizeof(poison));
        assert(!std::memcmp(&buf.front(), &poison, sizeof(poison)) && !std::memcmp(&buf.back(), &poison, sizeof(poison)));
        for (size_t i = control || fc210 != wp_fc_hidden ? 8 * 64 : cols * 64; i < bytes / sizeof(poison); ++i)
            assert(!std::memcmp(xq_ + i, &poison, sizeof(poison)));
        assert(run.output.front() == -1234567.0f && run.output.back() == -1234567.0f);
        assert(std::all_of(h2_, h2_ + count, [](float f) { return std::isfinite(f) && f != -1234567.0f; }));
    }

    void math() {
        reject_mismatches();
        uint32_t seed = 210;
        auto next = [&] { return (seed = 1664525u * seed + 1013904223u) >> 8; };
        for (auto& w : weights) {
            w.d = half((int(next() % 4095) - 2047) / 65536.f);
            for (auto& q : w.qs) q = int8_t(int(next() % 256) - 128);
        }
        std::vector<float> hn(count);
        for (int i = 0; i < count; ++i) {
            const int b = (i / 32) % 17;
            const float value = float(int(next() % 65536) - 32768);
            hn[i] = b == 0 ? 0.f : b == 1 ? ((i & 1) ? -127.f : 0.5f) :
                    std::ldexp(value, -20 + (b % 10));
        }
        // Distinct values at the boundary between the two original quantizations.
        hn[8 * N - 1] = -100.f;
        hn[8 * N] = 100.f;
        auto weights_copy = weights;
        auto input_copy = hn;
        Run baseline, trial, fallback;
        project(baseline, hn.data(), nullptr, true);
        project(trial, hn.data(), probe(), false);
        project(fallback, hn.data(), dense_ + 4, false);  // changed weight pointer after selection
#if STRATA_TEST_FC212 == 1
        assert(!baseline.tile && !fallback.tile && trial.tile == fc212_tile());
#endif
        assert(fallback.launches == baseline.launches && fallback.loads == baseline.loads);
        assert(!std::memcmp(baseline.output.data(), fallback.output.data(), (count + 2) * sizeof(float)));
        assert((baseline.launches == std::vector<int>{-8,8,8-cols,cols-8}));
        assert((trial.launches == std::vector<int>{-cols,cols}));
        assert(baseline.image.size() == cols * 64 && trial.image.size() == cols * 64);
        constexpr int qbytes = cols * 64 * sizeof(Q81Block);
        assert(!std::memcmp(baseline.image.data(), trial.image.data(), qbytes));
        assert(!std::memcmp(baseline.output.data(), trial.output.data(), (count + 2) * sizeof(float)));
        for (int cap : {4, 6, 8}) {
            if (cap == projection_rows) continue;
            max_t_ = cap;
            Run widened;
            project(widened, hn.data(), probe(), false);
            assert(widened.tile == trial.tile);
            assert(widened.launches == trial.launches && widened.loads == trial.loads);
            assert(widened.image.size() == trial.image.size());
            assert(!std::memcmp(widened.image.data(), baseline.image.data(), qbytes));
            assert(!std::memcmp(widened.output.data(), baseline.output.data(), (count + 2) * sizeof(float)));
        }
        assert(!std::memcmp(weights.data(), weights_copy.data(), 4456448));
        assert(!std::memcmp(hn.data(), input_copy.data(), count * sizeof(float)));
        for (size_t i = 0; i < baseline.loads.size(); ++i)
            assert(baseline.loads[i] == 2 && trial.loads[i] == 1);
        std::cout << "PASS  " << cols * 64 << " Q8_1 blocks and " << count
                  << " fp32 outputs bitwise equal, guard words and inputs intact\n"
                  << "PASS  4 -> 2 launches, 2 -> 1 visits per 8-weight slice, 4456448 logical bytes saved\n";
#if STRATA_TEST_FC216 == 1
        wrong_scale = true;
        Run negative;
        project(negative, hn.data(), probe(), false);
        wrong_scale = false;
        int changed = 0;
        for (int i = 0; i < count; ++i) {
            if (std::memcmp(&negative.output[i+1], &baseline.output[i+1], sizeof(float))) {
                assert(i >= 8 * N);
                ++changed;
            }
        }
        assert(changed > 0);
        std::cout << "PASS  multiplying scales first modified " << changed << " narrow outputs\n";
#endif
    }
};

int main(int argc, char** argv) {
    assert(argc == 2);
    Fixture f;
    std::string mode(argv[1]);
    if (mode == "math" || mode == "math2" || mode == "math8") {
#if STRATA_TEST_FC212 == 1
        const int expected = mode == "math" ? 0 : mode.back() - '0';
        assert(f.probe());
        setenv("STRATA_GFX906_FC212", expected == 2 ? "8" : "2", 1);
        assert(fc212_tile() == expected);
        std::cout << "PASS  projection tile " << expected << " cached before capture\n";
#endif
        assert(!gfx906_narrow_mmvq(8, nullptr, nullptr, nullptr, N, N, 8, nullptr));
        assert(!gfx906_wide_mmvq(8, nullptr, nullptr, nullptr, N, N, 8, nullptr));
        assert(gfx906_wide_mmvq(8, nullptr, nullptr, nullptr, N, N, 16, nullptr));
#if STRATA_TEST_FC216 == 1
        assert(gfx906_narrow_mmvq(8, nullptr, nullptr, nullptr, N, N, 4, nullptr));
        assert(gfx906_wide_mmvq(8, nullptr, nullptr, nullptr, N, N, 12, nullptr));
        contract_wave = mode == "math2";
        std::cout << "Testing capacities 3, 4, 6, 8 with wave FMA " << contract_wave << "\n";
#endif
        f.math();
#if STRATA_TEST_FC216 == 1
    } else if (mode == "cached-narrow") {
        assert(!gfx906_narrow_mmvq(8, nullptr, nullptr, nullptr, N, N, 4, nullptr));
        unsetenv("STRATA_GFX906_NARROW_DENSE");
        assert(!f.probe());
    } else if (mode == "four-only") {
        assert(!f.probe() && f.probe(4));
#endif
#if STRATA_TEST_FC212 == 1
    } else if (mode == "reject212") {
        assert(f.probe() && fc212_tile() == 0);
#endif
    } else if (mode == "cached-wide") {
        assert(gfx906_wide_mmvq(8, nullptr, nullptr, nullptr, N, N, 8, nullptr));
        unsetenv("STRATA_GFX906_WIDE_DENSE_MIN_T");
        assert(!f.probe());
    } else if (mode == "cached-wave") {
        unsetenv("STRATA_MMVQ_WAVE");
        assert(!f.probe());
    } else {
        assert(mode == "yes" || mode == "no");
        assert(bool(f.probe()) == (mode == "yes"));
    }
}
