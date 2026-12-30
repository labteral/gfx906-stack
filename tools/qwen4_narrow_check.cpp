// CPU harness for qwen4_offline.py. All inputs are synthetic. No HIP runtime.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

static void check(bool ok) {
    if (!ok) std::exit(1);
}

template <class To, class From> static To bits(From x) {
    static_assert(sizeof(To) == sizeof(From));
    To y;
    std::memcpy(&y, &x, sizeof y);
    return y;
}

// Emulate byte-addressed device loads even for unaligned Q8_0 and Q8_1 payloads.
struct __attribute__((packed)) uint4 { uint32_t x, y, z, w; };
struct __attribute__((packed)) uint2 { uint32_t x, y; };
using cudaStream_t = void*;
struct Index { int x; };
static Index blockIdx, threadIdx, gridDim;
static int __lane_id() { return threadIdx.x & 63; }
static int __float_as_int(float x) { return bits<int>(x); }
static float __int_as_float(int x) { return bits<float>(x); }
static uint16_t __ushort_as_half(uint16_t x) { return x; }
static float __half2float(uint16_t x) { return float(bits<_Float16>(x)); }
static void check_launch(const char*) {}

struct Counts {
    int64_t dots = 0, shuffles = 0, loads = 0, shared_writes = 0;
};
static Counts counts;

static int __builtin_amdgcn_sdot4(int a, int b, int c, bool clamp) {
    check(!clamp);
    ++counts.dots;
    for (int i = 0; i < 32; i += 8)
        c += int(int8_t(uint32_t(a) >> i)) * int(int8_t(uint32_t(b) >> i));
    return c;
}

static uint32_t __builtin_amdgcn_perm(uint32_t hi, uint32_t lo, uint32_t selector) {
    const uint64_t table = (uint64_t(hi) << 32) | lo;
    uint32_t out = 0;
    for (int i = 0; i < 32; i += 8) {
        const unsigned byte = (selector >> i) & 255;
        check(byte < 8);
        out |= uint32_t((table >> (8 * byte)) & 255) << i;
    }
    return out;
}

// Six dependent XOR stages. Replay 0 records each lane's first sends.
// Each later replay reads the previous wave snapshot, resolving one more
// stage. Only replay 6 contributes results and operation counts.
constexpr int max_passes = 10;
static int replay, op, barriers;
constexpr int max_ops = max_passes * 64;
static int sends[2][max_ops][64];
static int exchange(int value, int from) {
    check(op < max_ops && unsigned(from) < 64);
    sends[replay & 1][op][__lane_id()] = value;
    const int result = replay ? sends[1 - (replay & 1)][op][from] : 0;
    ++op;
    return result;
}
static int __builtin_amdgcn_ds_swizzle(int x, int pattern) {
    check((pattern & 1023) == 31 && pattern < 32768);
    return exchange(x, __lane_id() ^ (pattern >> 10));
}
static int __builtin_amdgcn_ds_bpermute(int addr, int x) {
    check(addr % 4 == 0);
    return exchange(x, addr / 4);
}
#if STRATA_TEST_DENSE267 == 1
#include "qwen4_dpp266.hpp"
static bool wrong267;
static int __builtin_amdgcn_mov_dpp(int x, int op, int rows, int banks, bool zero) {
    const int peer=peer266(threadIdx.x,op,rows,banks,zero,wrong267);
    return value266(threadIdx.x,op,exchange(x,peer),wrong267);
}
#endif

static float tiles[max_passes][2][64];
static void __syncthreads() { ++barriers; }
struct Scratch {
    auto& operator[](int group) {
        check(unsigned(group) < 2 && barriers / 2 < max_passes);
        if (barriers % 2 == 0) ++counts.shared_writes;
        return tiles[barriers / 2][group];
    }
};

static std::vector<uint8_t> writers;
static float& store(float* y, int t, int row, int T, int n) {
    check(unsigned(t) < unsigned(T) && unsigned(row) < unsigned(n));
    const int i = t * n + row;
    if (replay == 6) check(++writers.at(i) == 1);
    return y[i];
}

using Lane = void (*)(const uint8_t*, const void*, float*, int, int, int);
struct Plan {
    int type, tp, wk, pr, dp, lb, blocks, bytes;
    Lane run;
};
static Plan selected;

template <class D, int TP, int WK, int PR, int DP, int LB, class Q, auto kernel>
static void record(int blocks) {
    static_assert(sizeof(Q) == 36);
    check(!selected.run);
    selected = {D::ID, TP, WK, PR, DP, LB, blocks, D::SB,
                [](const uint8_t* w, const void* x, float* y, int k, int n, int t) {
                    kernel(w, static_cast<const Q*>(x), y, k, n, t);
                }};
}

#define __device__
#define __forceinline__ inline
#define __global__
#define __launch_bounds__(...)
#include "wave.inc"
#include "base.inc"
#include "trial.inc"

static Plan dispatch(bool trial_run, int type, int k, int n, int t) {
    selected = {};
    auto call = trial_run ? trial::gfx906_narrow_mmvq : base::gfx906_narrow_mmvq;
    bool taken = call(type, nullptr, nullptr, nullptr, k, n, t, nullptr);
    check(taken == bool(selected.run));
    return selected;
}

constexpr int formats[] = {8, 12, 13, 23};

static void schedules(const std::string& mode) {
    const bool active = mode == "on" || mode == "filter" || mode == "both";
    int cases = 0, unsafe = 0;
    for (int type : formats) for (int k : {2048, 4096}) for (int t = 1; t <= 4; ++t) {
        const bool skip = mode == "disabled" || (mode == "filter" && type != 12 && type != 23);
        for (int n = 1024; n <= 248320; n += (mode == "on" ? 8 : 824)) {
            const Plan before = dispatch(false, type, k, n, t);
            const Plan after = dispatch(true, type, k, n, t);
            check(bool(before.run) == !skip && bool(after.run) == !skip);
            if (skip) continue;
            const bool edge = type == 13 && k == 4096 && t > 1 && n % 16 == 8;
            // Each block has two adjacent WK=2 teams. Both use the same even stride.
            // Their visit counts differ iff the last pass has no partner.
            check((before.wk == 2 && (n / before.pr) % 2 != 0) == edge);
            check((after.wk == 2 && (n / after.pr) % 2 != 0) == (edge && !active));
            for (bool candidate : {false, true}) {
                const auto& p = candidate ? after : before;
                const bool rows = active && candidate;
                const bool eight = type == 13 && t > 1 && !(rows && edge);
                check(p.type == type && p.wk == k / 2048 && p.pr == (eight ? 8 : 4));
                check(p.tp == (t == 3 && !rows ? 4 : t) && p.blocks == (eight ? 60 : 120));
                const bool shallow = candidate && (mode == "depth" || mode == "both") &&
                                     type == 12 && k == 4096 && t == 4;
                int depth = type == 12 || type == 13 ? 4 : 2;
                if (shallow) depth = 2;
                if (rows && edge) depth = 1;
                check(p.dp == depth && p.pr % p.dp == 0 && p.lb == (eight ? 1 : 2));
            }
            ++cases;
            unsafe += edge;
        }
    }
    for (int type : {8, 12, 13, 14, 23}) for (int k : {512, 2048, 4096, 8192})
        for (int n : {512, 1016, 1023, 1024, 1025, 1031, 1032}) for (int t : {-1, 0, 1, 2, 3, 4, 5, 8}) {
            if (type == 14 || (k != 2048 && k != 4096) || n < 1024 || n % 8 || t < 1 || t > 4)
                check(!dispatch(true, type, k, n, t).run);
        }
    if (mode == "on") check(cases == 989216 && unsafe == 46368);
}

// Exact integer reference for Q8_0. Products and every possible partial
// sum fit in 24 bits. Vary signs by column, output row and input position.
static int x_value(int t, int i) { return (13 * i + i / 7 + 5 * t) % 21 - 10; }
static int w_value(int r, int i) { return (5 * i + i / 11 + 3 * r) % 17 - 8; }

struct Inputs {
    std::vector<uint8_t> weights;
    std::vector<uint32_t> x;

    Inputs(const Plan& p, int k, int n, int t, bool exact)
        : weights(size_t(n) * (k / 256) * p.bytes), x(t * (k / 32) * 9) {
        std::mt19937 gen(0x632441u + 31 * p.type + k + n + t);
        // Finite signed half scales, including zeros and subnormals.
        auto scale = [&]() -> uint16_t {
            static const uint16_t test[] = {0, 0x8000, 1, 0x3ff, 0x400, 0x3c00, 0x3800, 0xb800};
            return gen() % 4 ? uint16_t(0x1800 + gen() % 0x2800) : test[gen() % 8];
        };
        for (auto& word : x) word = gen();
        for (size_t i = 0; i < x.size(); i += 9) {
            x[i] = (x[i] & 0xffff0000u) | (exact ? 0x3c00 : scale());
            if (exact) {
                auto* q = reinterpret_cast<uint8_t*>(x.data() + i + 1);
                const int start = int(i / 9) * 32;
                for (int j = 0; j < 32; ++j) q[j] = uint8_t(x_value(start / k, start % k + j));
            }
        }
        const int stride = p.type == 8 ? 34 : p.bytes;
        for (size_t i = 0; i < weights.size(); i += stride) {
            if (exact) {
                check(p.type == 8);
                const int start = int(i / 34) * 32;
                for (int j = 0; j < 32; ++j) weights[i + 2 + j] = uint8_t(w_value(start / k, start % k + j));
            } else {
                for (int j = 0; j < stride; ++j) weights[i + j] = uint8_t(gen());
            }
            const uint16_t d = exact ? 0x3c00 : scale();
            std::memcpy(&weights[i], &d, 2);
            if (p.type == 12 || p.type == 13) {
                const uint16_t m = scale();
                std::memcpy(&weights[i + 2], &m, 2);
            }
        }
    }
};

// Probe one lane per wave in the synthetic 4096 x 1032 case. No threads
// actually wait here. A divergent block is never used as a numeric oracle.
static void probe_tail(const Plan& p, const Inputs& in, int t, bool fixed) {
    gridDim.x = p.blocks;
    blockIdx.x = 4;
    std::vector<float> out(1032 * t);
    replay = 0;
    for (int wave = 0; wave < 4; ++wave) {
        threadIdx.x = wave * 64;
        op = barriers = 0;
        p.run(in.weights.data(), in.x.data(), out.data(), 4096, 1032, t);
        check(barriers == (fixed || wave < 2 ? 4 : 2));
    }
}

struct Result {
    std::vector<float> y;
    Counts work;
};

static Result evaluate(const Plan& p, const Inputs& in, int k, int n, int t) {
    counts = {};
    std::vector<float> y(n * t, NAN);
    writers.assign(y.size(), 0);
    gridDim.x = p.blocks;
    for (blockIdx.x = 0; blockIdx.x < p.blocks; ++blockIdx.x) {
        int syncs = -1;
        for (auto& tile : tiles) for (auto& team : tile) std::fill_n(team, 64, NAN);
        // Producer kw=1 runs before kw=0. The latter writes and reads its
        // own slot and the already complete matching slot from kw=1.
        for (int wave : {1, 0, 3, 2}) {
            const Counts saved = counts;
            int exchanges = -1;
            for (replay = 0; replay <= 6; ++replay) {
                counts = saved;
                for (int lane = 0; lane < 64; ++lane) {
                    threadIdx.x = wave * 64 + lane;
                    barriers = op = 0;
                    p.run(in.weights.data(), in.x.data(), y.data(), k, n, t);
                    if (syncs == -1) syncs = barriers;
                    if (exchanges == -1) exchanges = op;
                    check(barriers == syncs && op == exchanges);
                    counts.shuffles += op;
                }
            }
        }
    }
    for (size_t i = 0; i < writers.size(); ++i) check(writers[i] == 1 && std::isfinite(y[i]));

    // Independent counts include the K formats' activation sums once per
    // launched lane (including lanes with no weight pass).
    const int64_t units = int64_t(n) * (k / 32);
    const int64_t setup = (p.type == 12 || p.type == 13) ? p.blocks * 256 : 0;
    const int slots = p.pr * (p.tp == 3 ? 4 : p.tp);
    int shuffles = 0;
    for (int v = slots, bit = 1; bit < 64; bit *= 2, v /= 2)
        shuffles += v > 4 && p.tp == 3 ? 3 * v / 8 : std::max(1, v / 2);
#if STRATA_TEST_DENSE267 == 1
    // Both candidate sums exchange values until the final pair.
    if (p.run == dispatch(true,p.type,k,n,t).run) shuffles += slots - 2;
#endif
    check(counts.loads == units && counts.dots == (units + setup) * p.tp * 8);
    check(counts.shuffles == units / p.pr * shuffles);
    check(counts.shared_writes == (p.wk == 2 ? 2 * n * p.tp : 0));
    return {std::move(y), counts};
}

static void compare(int type, int k, int n, int t, bool exact = false, bool active = true) {
    const Plan original = dispatch(false, type, k, n, t);
    const Plan changed = dispatch(true, type, k, n, t);
    const bool tail = original.wk == 2 && (n / original.pr) % 2;
    const int control_n = tail ? n + 8 : n;
    const Plan control = dispatch(false, type, k, control_n, t);
    Inputs inputs(control, k, control_n, t, exact);
    if (tail) {
        check(n == 1032);
        probe_tail(original, inputs, t, false);
        probe_tail(changed, inputs, t, true);
    }
    const Result before = evaluate(control, inputs, k, control_n, t);
    if (tail) inputs.weights.resize(size_t(n) * (k / 256) * changed.bytes);
    const Result after = evaluate(changed, inputs, k, n, t);
    for (int col = 0; col < t; ++col) for (int row = 0; row < n; ++row) {
        const float got = after.y[col * n + row];
        check(bits<uint32_t>(got) == bits<uint32_t>(before.y[col * control_n + row]));
        if (exact) {
            int sum = 0;
            for (int i = 0; i < k; ++i) sum += x_value(col, i) * w_value(row, i);
            check(got == float(sum));
        }
    }
    const auto& a = before.work;
    const auto& b = after.work;
    if (!active || (t != 3 && !tail)) {
        check(b.dots == a.dots && b.shuffles == a.shuffles && b.loads == a.loads && b.shared_writes == a.shared_writes);
        if (!active) return;
    }
    if (t == 3 && !tail) check(b.dots * 4 == a.dots * 3 && b.shuffles < a.shuffles && a.loads == b.loads);
    std::printf("%d,%d,%d,%d,%d,%s,%d,0", type, k, n, t, control_n, exact ? "integer" : "mixed", n * t);
    for (int64_t count : {a.dots, b.dots, a.shuffles, b.shuffles, a.loads, b.loads,
                          a.shared_writes, b.shared_writes})
        std::printf(",%lld", static_cast<long long>(count));
    std::puts("");
}

#if STRATA_TEST_DENSE267 == 1
#include "qwen4_dense267.hpp"
#else
int main(int argc, char** argv) {
    check(argc == 2 && bits<std::array<uint8_t, 4>>(uint32_t(1))[0] == 1);
    const std::string mode(argv[1]);
    schedules(mode);
    if (mode == "default") {
        for (int type : formats) for (int k : {2048, 4096}) compare(type, k, 1024, 3, false, false);
    }
    if (mode == "depth" || mode == "both") {
        for (int n : {1024, 1032, 2048, 4096}) compare(12, 4096, n, 4, false, false);
    }
    if (mode != "on") return 0;
    std::puts("ggml_type,n_in,n_out,T,control_n_out,input,outputs,mismatches,"
              "dot4_base,dot4_trial,shuffles_base,shuffles_trial,weight_units_base,"
              "weight_units_trial,lds_writes_base,lds_writes_trial");
    for (int type : formats) for (int k : {2048, 4096}) {
        for (int t = 1; t <= 4; ++t) compare(type, k, 1024, t);
        compare(type, k, 2048, 3);
    }
    for (int type : formats) compare(type, 2048, 8192, 3);
    for (int t : {2, 3, 4}) compare(13, 4096, 1032, t);
    compare(13, 2048, 1032, 3);
    compare(8, 2048, 1920, 3, true);
    compare(8, 4096, 1928, 3, true);
}
#endif
