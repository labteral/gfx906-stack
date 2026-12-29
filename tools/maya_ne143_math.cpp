// CPU simulation only. maya_ne143_math.py supplies the pinned Maya templates.
// Visit every logical lane serially, record the inputs to lanes_sum and discard
// the epilogues. No GPU shuffles, barriers, activation quantization or timing.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <utility>
#include <vector>

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"
#include "ds4_iq1_codes.hpp"
using namespace maya::ds4::gguf::iq;
using std::fmaf;
using std::min;
static_assert(std::endian::native == std::endian::little && sizeof(int) == 4);
static_assert(std::numeric_limits<float>::is_iec559 && sizeof(float) == 4);

#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __shared__
// Use the pinned round-to-nearest branch on CPU, with contraction disabled.
// Explicit fmaf stays fused. HIP compiler barriers and denorm modes aren't tested.
#define DS4_IQ_STRICT_FP 0
struct alignas(16) int4 { int x, y, z, w; };
struct alignas(8) uint2 { uint32_t x, y; };
struct Dim { int x, y; } blockIdx{}, threadIdx{}, gridDim{};
inline void pdl_wait() {}
inline void pdl_trigger() {}
inline void __syncthreads() {}
inline float __fmul_rn(float a, float b) { return a * b; }
// For these two formats the only explicit add before lanes_sum is PAIR's
// merge, including its zero-initialized inactive slots.
static std::vector<std::array<uint32_t, 2>> addends;
inline float __fadd_rn(float a, float b) {
    addends.push_back({std::bit_cast<uint32_t>(a), std::bit_cast<uint32_t>(b)});
    return a + b;
}
inline float __fsub_rn(float a, float b) { return a - b; }
inline int __popc(uint32_t x) { return std::popcount(x); }
inline uint16_t __ushort_as_half(uint16_t h) { return h; }
inline float __half2float(uint16_t h) {  // finite generated half scales
    const unsigned e = (h >> 10) & 31, m = h & 1023;
    const float f = e ? std::bit_cast<float>(((e + 112) << 23) | (m << 13)) : m * 0x1p-24f;
    return h & 0x8000 ? -f : f;
}
inline int __dp4a(uint32_t a, uint32_t b, int c) {
    for (int j = 0; j < 32; j += 8) c += int8_t(a >> j) * int8_t(b >> j);
    return c;
}

using Bits = std::vector<uint32_t>;
static Bits trace;
template<int RW> float lanes_sum(float v) {
    trace.push_back(std::bit_cast<uint32_t>(v));
    return 0;
}
template<int EPI> float act_out(float, float, float, int) { static_assert(EPI == 0); return 0; }
float act_split(float, float, float, int, int);  // never instantiated
template<int T, bool CT> void load_tab_k(const uint32_t*& tab);
#include "kernels.inc"

template<int T, bool CT> void load_tab_k(const uint32_t*& tab) {
    static_assert(!CT && (T == kIQ1_S || T == kIQ2_XXS));
    // The pinned IQ2 decoder reads uint2 objects through the table pointer.
    static const auto pairs = std::bit_cast<std::array<uint2, 256>>(iq2xxs_grid);
    tab = T == kIQ1_S ? iq1s_grid_gpu : reinterpret_cast<const uint32_t*>(pairs.data());
}

constexpr int embd = 5120, ff = 2304;
static_assert(kGuRW == 1 && kDnRW == 2 && kThreads == 256);
static int fixture;
static size_t comparisons, lane_bits, pair_checks, partial_checks, scalar_checks;

[[noreturn]] static void fail(const char* what, int type, int ne, int live, size_t index,
                              uint32_t expected, uint32_t actual) {
    std::fprintf(stderr, "%s fixture=%d type=%d NE=%d live=%d index=%zu expected=%08x actual=%08x\n",
                 what, fixture, type, ne, live, index, expected, actual);
    std::exit(1);
}

// HIP full grid with RP=1, AH=false, EPI=0. Iterating block then logical thread
// gives [row][lane][live entry][gate,up] or [row][lane][live entry] for down.
template<int T, bool Gate, int NE, bool Pair>
static Bits run(const Args& a, int live, const Bits& ordinary) {
    constexpr int rw = Gate ? kGuRW : Pair ? 4 : kDnRW;
    constexpr int rows = Gate ? ff : embd;
    static_assert(rows % (kWarps * rw) == 0 && !(Gate && Pair));
    const size_t count = rows * (32 / rw) * live * (Gate ? 2 : 1);
    trace.clear();
    trace.reserve(count);
    addends.clear();
    gridDim = {rows / (kWarps * rw), 2};
    for (blockIdx = {0, 1}; blockIdx.x < gridDim.x; ++blockIdx.x)
        for (threadIdx.x = 0; threadIdx.x < kThreads; ++threadIdx.x) {
            if constexpr (Gate) gate_up_kernel<T, NE>(a, gridDim.y);
            else down_kernel<T, NE, 1, false, rw, false, Pair>(a, gridDim.y);
        }
    if (trace.size() != count) fail("lane count", T, NE, live, 0, count, trace.size());
    const size_t merges = Pair ? rows * 8 * NE : 0;
    if (addends.size() != merges) fail("PAIR count", T, NE, live, 0, merges, addends.size());
    if constexpr (Pair) {
        if (ordinary.size() != 2 * count) fail("ordinary count", T, NE, live, 0, 2 * count, ordinary.size());
        // Check each chain against the ordinary NE4 lane even if the two
        // errors would cancel in the folded result.
        for (int r = 0; r < rows; ++r)
            for (int l = 0; l < 8; ++l)
                for (int i = 0; i < NE; ++i)
                    for (int side : {0, 1}) {
                        size_t j = (r * 8 + l) * NE + i;
                        uint32_t want = i < live ? ordinary[(r * 16 + l + 8 * side) * live + i] : 0;
                        if (addends[j][side] != want)
                            fail("PAIR partial", T, NE, live, 2 * j + side, want, addends[j][side]);
                        if (i < live) ++partial_checks;
                    }
    }
    return std::move(trace);
}

// Independently unpack one 32-value dot from ggml's CPU grid/sign tables.
// Use ldexp for the finite half scale, independently of the device shim.
template<int T>
static float scalar_dot(const uint8_t* b, int j, const uint8_t* x) {
    const auto* q = b + 2 + j * (T == kIQ1_S ? 4 : 8);
    uint32_t h = 0;
    if constexpr (T == kIQ1_S) h = b[34 + j * 2] | (b[35 + j * 2] << 8);
    else std::memcpy(&h, q + 4, 4);
    const int scale = 1 + 2 * (T == kIQ1_S ? (h >> 12) & 7 : h >> 28);
    int dot = 0;
    for (int k = 0; k < 32; ++k) {
        const int g = k / 8, t = k % 8;
        int code;
        if constexpr (T == kIQ1_S) {
            unsigned index = q[g] + 256 * ((h >> (3 * g)) & 7);
            code = 8 * int8_t(iq1s_grid[index] >> (8 * t)) + (h >> 15 ? -1 : 1);
        } else {
            code = uint8_t(iq2xxs_grid[q[g]] >> (8 * t));
            if (ksigns_iq2xs[(h >> (7 * g)) & 127] & (1 << t)) code = -code;
        }
        dot += code * int8_t(x[k]);
    }
    const int bits = b[0] | (b[1] << 8), exp = (bits >> 10) & 31;
    float d = std::ldexp(float((bits & 1023) + (exp ? 1024 : 0)), exp ? exp - 25 : -24);
    return ((bits & 0x8000 ? -d : d) / 8) * float(scale * dot);
}

// Sample ordinary NE4 lanes to detect errors common to all capacities.
template<int T, bool Gate>
static void sample(const Args& a, int live, const Bits& ref) {
    constexpr int width = Gate ? embd : ff, rows = Gate ? ff : embd;
    constexpr int lanes = Gate ? 32 : 16, roles = Gate ? 2 : 1;
    const auto* blob = reinterpret_cast<const uint8_t*>(a.grp_ptr[1]);
    for (int row : {0, rows / 2 + 1, rows - 1})
        for (int lane = 0; lane < lanes; ++lane)
            for (int i = 0; i < live; ++i)
                for (int role = 0; role < roles; ++role) {
                    const int entry = a.grp_ent[a.grp_start[1] + i];
                    const int input = Gate ? entry / 8 : entry;
                    const auto* x = reinterpret_cast<const uint8_t*>(Gate ? a.xq : a.hq) + input * width;
                    const auto* d = (Gate ? a.xd : a.hd) + input * (width / 32);
                    const auto* w = blob + a.tr[Gate ? role : 2] + row * (width / 256) * Ty<T>::B;
                    float sum = 0;
                    for (int kb = lane; kb < width / 32; kb += lanes) {
                        const auto* b = w + (kb / 8) * Ty<T>::B;
                        sum = std::fma(d[kb], scalar_dot<T>(b, kb % 8, x + 32 * kb), sum);
                    }
                    size_t n = ((row * lanes + lane) * live + i) * roles + role;
                    if (std::bit_cast<uint32_t>(sum) != ref[n])
                        fail("scalar oracle", T, 4, live, n, std::bit_cast<uint32_t>(sum), ref[n]);
                    ++scalar_checks;
                }
}

template<int T, bool Gate, bool Pair = false>
static Bits compare(const Args& a, int live, const Bits& ordinary = {}) {
    auto ref = run<T, Gate, 4, Pair>(a, live, ordinary);
    const char* name = Gate ? "gate_up" : Pair ? "down PAIR" : "down ordinary";
    for (int ne : {2, 3}) {
        if (live > ne) continue;
        auto test = ne == 2 ? run<T, Gate, 2, Pair>(a, live, ordinary) : run<T, Gate, 3, Pair>(a, live, ordinary);
        for (size_t j = 0; j < ref.size(); ++j)
            if (ref[j] != test[j] || !std::isfinite(std::bit_cast<float>(ref[j])))
                fail(name, T, ne, live, j, ref[j], test[j]);
        ++comparisons;
        lane_bits += ref.size();
    }
    return ref;
}

// Three deterministic banks: mixed bytes, signed-byte endpoints, sparse inputs.
// Values are generated directly in packed form, with one FP32 scale per 32.
template<int T, bool Gate>
static void exercise() {
    constexpr int width = Gate ? embd : ff, rows = Gate ? ff : embd;
    constexpr int inputs = Gate ? 3 : 24;
    constexpr size_t bytes = rows * (width / 256) * Ty<T>::B;
    std::mt19937 rng(143 + fixture * 101 + T + Gate);
    std::vector<uint16_t> weights((Gate ? 2 : 1) * bytes / 2);
    for (size_t j = 0; j < weights.size(); ++j) {
        uint16_t v = uint16_t(rng());
        if (j % (Ty<T>::B / 2) == 0) v = (v & 0x8000) | (v % 0x3c00);
        weights[j] = v;
    }
    std::vector<int4> q(inputs * width / 16);
    std::vector<float> scales(inputs * width / 32);
    for (auto& pack : q) {
        std::array<int8_t, 16> values;
        for (auto& x : values) {
            uint32_t v = rng();
            x = fixture == 1 ? (v & 1 ? -128 : 127) : fixture == 2 && (v & 0x700) ? 0 : int8_t(v);
        }
        pack = std::bit_cast<int4>(values);
    }
    for (auto& s : scales) s = float(rng() & 0xffff) * 0x1p-22f;

    // Select group 1 with a nonzero start. Gate/up indexes token e >> 3,
    // down indexes entry e. Rotate which token gets each active slot.
    unsigned long long ptr[] = {0, reinterpret_cast<uintptr_t>(weights.data())};
    int groups = 2, starts[] = {0, 2, 0}, entries[] = {0, 1, 18, 3, 11};
    std::rotate(entries + 2, entries + 2 + fixture, entries + 5);
    std::vector<float> sink(24 * rows);
    Args a{};
    a.grp_ptr = ptr;
    a.grp_start = starts;
    a.grp_ent = entries;
    a.n_groups = &groups;
    a.n_embd = embd;
    a.n_ff = ff;
    a.tr[1] = bytes;
    a.xq = a.hq = reinterpret_cast<const int8_t*>(q.data());
    a.xd = a.hd = scales.data();
    a.h = a.part = sink.data();
    for (int live = 1; live <= 3; ++live) {
        starts[2] = starts[1] + live;
        auto ordinary = compare<T, Gate>(a, live);
        sample<T, Gate>(a, live, ordinary);
        if constexpr (!Gate) {
            auto pair = compare<T, false, true>(a, live, ordinary);
            // PAIR performs ordinary lanes l + (l+8) before lanes_sum<4>.
            for (size_t j = 0; j < pair.size(); ++j) {
                size_t p = j + (j / (8 * live)) * (8 * live);
                float sum = std::bit_cast<float>(ordinary[p]) + std::bit_cast<float>(ordinary[p + 8 * live]);
                if (std::bit_cast<uint32_t>(sum) != pair[j])
                    fail("PAIR fold", T, 4, live, j, std::bit_cast<uint32_t>(sum), pair[j]);
                ++pair_checks;
            }
        }
    }
}

int main() {
    for (fixture = 0; fixture < 3; ++fixture) {
        exercise<kIQ1_S, true>();
        exercise<kIQ1_S, false>();
        exercise<kIQ2_XXS, false>();
    }
    std::printf("NE143 CPU simulation 5120x2304, NE=2/3 vs 4, live=1..NE, 3 inputs\n"
                "IQ1_S gate/up, IQ1_S and IQ2_XXS down ordinary + PAIR\n"
                "comparisons=%zu raw_lane_values=%zu scalar_checks=%zu pair_folds=%zu pair_active_partials=%zu mismatches=0\n",
                comparisons, lane_bits, scalar_checks, pair_checks, partial_checks);
}
