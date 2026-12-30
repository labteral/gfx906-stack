// Compare the staged IQ2_XXS readers and check each result against signed bytes.
#include "qwen4_dot.hpp"
#include <cstdio>
#include <cstring>

#define __device__
#define __forceinline__ inline
#define STRATA_HIP_GFX906 1
#define __gfx906__ 1
#define STRATA_TEST_SIGN305 1
struct alignas(8) uint2 { uint32_t x, y; };
static unsigned __popc(unsigned x) { return __builtin_popcount(x); }
static float __half2float(uint16_t h) { return widen(h); }
static float __fadd_rn(float a, float b) { return a + b; }
using ggml_half = uint16_t;
constexpr int QK_K = 256;
template<int> struct Split;
template<int> inline constexpr bool kSplit = false;
#include "ref305.inc"
#include "trial305.inc"

static bool equal(float x, float y) { return !std::memcmp(&x, &y, sizeof x); }
static uint32_t next_word() {
    static uint32_t state = 0x7d407c59u;
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}
static int scalar(unsigned index, unsigned mask, int i) {
    const int value = (iq2xxs_grid[index] >> (8*i)) & 255;
    if (value != 8 && value != 25 && value != 43) std::abort();
    bool negate = false;
    for (int j = 0; j < 7; ++j)
        if (i == j || i == 7) negate ^= (mask >> j) & 1;
    return negate ? -value : value;
}

static uint32_t old_grid[512], grid[384];
using Base = Split<16>;

// The 80-item branch reads 10 blocks per row. Compare both inputs to the
// unchanged shuffle loop after adding the two sets of partial sums.
template<int N>
static bool sub16(const block_iq2_xxs* rows, const block_q8_1* x) {
    const auto* a = reinterpret_cast<const uint8_t*>(rows);
    const auto* b = reinterpret_cast<const uint8_t*>(rows + 10);
    int offsets[N];
    for (int c = 0; c < N; ++c) offsets[c] = 80*c;
    for (int t = 0; t < 16; ++t) {
        float s0[N], s1[N], r0[N], r1[N];
        row_dot2_80_sub16<16, N, true, true>(a, b, x, offsets, N, t, s0, s1, old_grid);
        row_dot2_80_sub16<16, N, true, true, 80, Sign305>(a, b, x, offsets, N, t, r0, r1, grid);
        for (int c = 0; c < N; ++c)
            if (!equal(s0[c], r0[c]) || !equal(s1[c], r1[c])) return false;
    }
    return true;
}

int main() {
    static_assert(sizeof(block_iq2_xxs) == 66 && sizeof(uint2) == 8);
    for (int tid = 255; tid >= 0; --tid) {
        old_grid[tid] = uint32_t(iq2xxs_grid[tid]);
        old_grid[256+tid] = uint32_t(iq2xxs_grid[tid] >> 32);
        Sign305::stage(grid, tid);
    }
    // Sweep each sign code and grid entry in every byte position.
    block_iq2_xxs one{};
    for (unsigned v = 0; v < 128; ++v) for (unsigned i = 0; i < 256; ++i) {
        uint32_t indices = 0, aux = 0;
        for (int j = 0; j < 4; ++j) {
            indices |= ((i+j) & 255) << (8*j);
            aux |= ((v+j) & 127) << (7*j);
        }
        std::memcpy(one.qs, &indices, 4);
        std::memcpy(one.qs+2, &aux, 4);
        const auto w = Sign305::load<true>(&one, 0, 0, grid);
        const auto ref = Base::load<true>(&one, 0, 0, old_grid);
        for (int j = 0; j < 4; ++j) for (int k = 0; k < 8; ++k) {
            const int z = 2*j + k/4;
            if (ref.g[z] != w.g[z] || int8_t(uint32_t(w.g[z]) >> (8*(k%4))) !=
                                      scalar((i+j)&255, (v+j)&127, k)) return 2;
        }
    }

    alignas(16) block_iq2_xxs weights[20];
    alignas(16) block_q8_1 x[320];
    unsigned headers = 0, segments = 0, partials = 0, scales = 0;
    for (unsigned bits = 0; bits < 65536; bits += 8) {
        if ((bits & 0x7c00) == 0x7c00) continue;
        for (int b = 0; b < 20; ++b) {
            weights[b].d = uint16_t(bits + (b & 7));
            for (auto& q : weights[b].qs) q = uint16_t(next_word());
        }
        headers += 8;
        for (auto& tile : x) {
            tile.ds = {uint16_t(next_word() & 0xfbffu), uint16_t(next_word())};
            for (auto& q : tile.qs) q = int8_t(next_word());
            tile.qs[0] = -128;
            tile.qs[31] = 127;
        }
        for (int k = 0; k < 64; ++k) {
            const int b = k / 8, iqs = 2*(k % 8);
            const auto& w = weights[b];
            const auto a = Base::load<true>(weights, b, iqs, old_grid);
            const auto r = Sign305::load<true>(weights, b, iqs, grid);
            const auto* q = w.qs + 2*iqs;
            const unsigned aux = q[2] | (unsigned(q[3]) << 16);
            const int scale = 2*int(aux >> 28) + 1;
            scales |= 1u << (scale >> 1);
            if (r.ls != scale || a.ls != scale || !equal(a.dw, r.dw) || !equal(r.dw, widen(w.d))) return 3;
            if (std::memcmp(a.g, r.g, sizeof r.g)) return 4;
            ++segments;
            for (int c = 0; c < 4; ++c) {
                const auto* pos = x + 64*c;
                int sum = 0;
                for (int j = 0; j < 4; ++j) {
                    const unsigned idx = (q[j/2] >> (8*(j%2))) & 255;
                    const unsigned v = (aux >> (7*j)) & 127;
                    for (int z = 0; z < 8; ++z) sum += scalar(idx, v, z) * pos[k].qs[8*j + z];
                }
                const float exact = (widen(w.d) * widen(pos[k].ds.x)) * float(sum * scale / 8);
                const auto* tile = pos + 8*b;
                if (!equal(Base::apply(a, tile, iqs), exact) ||
                    !equal(Sign305::apply(r, tile, iqs), exact)) return 5;
                ++partials;
            }
        }
        if (bits % 256 == 0 && !(sub16<1>(weights, x) && sub16<2>(weights, x) &&
                                  sub16<3>(weights, x) && sub16<4>(weights, x))) return 6;
    }
    if (scales != 65535) return 7;
    std::printf("PASS  sign305 pairs=32768 headers=%u segments=%u partials=%u\n", headers, segments, partials);
}
