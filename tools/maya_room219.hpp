// Feed the prompt flow's actual batch boundaries into the pinned reduction bodies.
// One float4 per synthetic token means only the first thread of each f4 block has work.
#pragma once
#include <bit>
#include <cfenv>
#include <numeric>

namespace room219 {
struct Index { int x = 0, y = 0; };
static Index blockIdx, threadIdx, blockDim{256, 1};
constexpr int kThreads = 256, kPicks = 8;
struct alignas(16) float4 { float x, y, z, w; };
static void pdl_wait() {}
static void pdl_trigger() {}
#define __global__
#define __launch_bounds__(...)
#define __shared__ static
#define __syncthreads() ((void)0)
#define __fmaf_rn std::fma
#define __double2ll_rn std::llrint
#define __double2float_rn(x) static_cast<float>(x)
#define __fadd_rn(a, b) ((a) + (b))
#include "combine.inc"
#undef __global__
#undef __launch_bounds__
#undef __shared__
#undef __syncthreads
#undef __fmaf_rn
#undef __double2ll_rn
#undef __double2float_rn
#undef __fadd_rn

constexpr int tokens = 52, picks = 6, rows = picks*tokens, samples = 32;
using Result = std::array<float, 4*tokens>;
using Batches = std::vector<std::pair<int, int>>;

static Batches batches(int slots, Pace pace) {
    Fixture f(slots, pace);
    f.rows_per_chunk = tokens;
    success(f, Pinned, {{rows}});
    int last = 0;
    for (auto [begin, end] : f.issued) {
        check(begin == last && begin < end && end-begin <= slots/2, "batch coverage");
        last = end;
    }
    check(last == rows && f.busy_free + f.qfree > 0 && f.hazard.empty(), "missing ring wrap");
    return f.issued;
}

struct Input {
    std::array<float4, rows> y;
    std::array<float, tokens*kPicks> weight{};
    std::array<int, tokens*kPicks> pos{};
    explicit Input(uint32_t seed) {
        auto draw = [&] { return seed = 1664525u * seed + 1013904223u; };
        auto value = [&] { return (int(draw() >> 8) - 8388608) * 0x1p-22f; };
        std::array<int, rows> order;
        std::iota(order.begin(), order.end(), 0);
        for (int i = rows-1; i; --i) std::swap(order[i], order[draw() % (i+1)]);
        constexpr int q[picks] = {9, 7, 6, 4, 3, 3};
        for (int i = 0; i < rows; ++i) {
            y[i] = {value(), value(), value(), value()};
            int j = i/picks*kPicks + i%picks;
            weight[j] = q[i%picks] / 32.0f;
            pos[j] = order[i];
        }
    }

    std::pair<Result, Result> evaluate(const Batches& ranges) const {
        std::array<float4, tokens> acc{};
        std::array<long long, 4*tokens> sum{};
        Result fixed{}, scalar{};
        using Vec = std::array<float, 4>;
        for (auto [lo, hi] : ranges) {
            const float* ys = reinterpret_cast<const float*>(y.data()+lo);
            // The integer kernel addresses a flat array of scalars.
            std::array<float, 4*rows> flat{};
            for (int r = lo; r < hi; ++r) {
                auto src = std::bit_cast<Vec>(y[r]);
                std::copy(src.begin(), src.end(), flat.begin()+4*(r-lo));
            }
            for (int t = 0; t < tokens; ++t) {
                blockIdx = {t, 0};
                threadIdx = {};
                moe_combine_f4_kernel(reinterpret_cast<float*>(acc.data()), ys, pos.data(), weight.data(),
                                      picks, lo, hi, 1);
                blockIdx = {0, t};
                for (int e = 0; e < 4; ++e) {
                    threadIdx.x = e;
                    moe_combine_x_kernel(sum.data(), flat.data(), pos.data(), weight.data(), picks, lo, hi, 4);
                    for (int k = 0; k < picks; ++k) {
                        int j = t*kPicks+k, r = pos[j];
                        if (r >= lo && r < hi)
                            scalar[4*t+e] = std::fma(weight[j], std::bit_cast<Vec>(y[r])[e], scalar[4*t+e]);
                    }
                }
            }
        }
        blockIdx = {};
        for (int i = 0; i < 4*tokens; ++i) {
            threadIdx.x = i;
            moe_x_finish_kernel(fixed.data(), sum.data(), fixed.size());
        }
        auto values = std::bit_cast<Result>(acc);
        check(values == scalar, "batch arithmetic drift");
        return {values, fixed};
    }
};

static int differences(const Result& a, const Result& b) {
    int diff = 0;
    for (size_t j = 0; j < a.size(); ++j)
        diff += std::bit_cast<uint32_t>(a[j]) != std::bit_cast<uint32_t>(b[j]);
    return diff;
}

static void test() {
    check(std::fegetround() == FE_TONEAREST, "rounding mode");
    const auto control = batches(52, Slow);
    for (int slots : {52, 44, 36, 28, 20, 12, 4}) {
        const auto trial = batches(slots, Slow);
        for (auto pace : {Eager, ComputeFirst, CopiesFirst, Interleaved})
            check(batches(slots, pace) == trial, "timing-dependent boundaries");
        int drift = 0, alternative = 0;
        float max_delta = 0;
        for (int run = 1; run <= samples; ++run) {
            Input in(run);
            const auto [fp, fixed] = in.evaluate(control);
            const auto [now, exact] = in.evaluate(trial);
            drift += differences(fp, now);
            for (size_t j = 0; j < now.size(); ++j)
                max_delta = std::max(max_delta, std::abs(fp[j] - now[j]));
            alternative += differences(fp, exact);
            check(!differences(fixed, exact), "fixed-point reordering");
        }
        check((drift == 0) == (slots == 52) && alternative > 0, "missing numerical control");
        std::cout << "PASS  slots=" << slots << " batches=" << trial.size() << " fp32_changed=" << drift
                  << "/" << 4*tokens*samples << " fixed_changed=0 fixed_vs_original=" << alternative
                  << " max_delta=" << std::hexfloat << max_delta << std::defaultfloat << '\n';
    }
}
} // namespace room219
