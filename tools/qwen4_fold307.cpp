// Feed the staged IQ2_XXS dot products into both reduction orders on a CPU wave.
#include "qwen4_sign305.hpp"
#include "gfx906_wave.hpp"

#define __shfl_xor_sync shuffle
#define __builtin_amdgcn_ds_swizzle swizzle
#define __builtin_amdgcn_mov_dpp dpp
#define __float_as_int(x) (x)
#define __int_as_float(x) (x)
#include "fold257.inc"

template<int N, bool Compact>
static void accumulate(const block_iq2_xxs* rows, const block_q8_1* sx, int wave, int pass,
                       Wave (&a)[N], Wave (&b)[N]) {
    constexpr int TG = 16, nb = 8, xb = 64, NTC = N, kWarps = 8;
    constexpr bool kStageSplit = true;
    using F = Fmt<TG>;
    using GridReader = Sign305;
    const auto* sgrid = Compact ? grid : old_grid;
    for (int id = 0; id < 64; ++id) {
        const int warp = wave*2 + id/32, lane = id%32;
        const int i0 = pass*(2*kWarps) + warp, i1 = i0 + kWarps;
        const auto* w0 = rows + i0*nb;
        const auto* w1 = rows + i1*nb;
        float s0[N], s1[N];
        if constexpr (Compact) {
#include "compact307.inc"
        } else {
#include "base307.inc"
        }
        for (int j = 0; j < N; ++j) {
            a[j].x[id] = s0[j];
            b[j].x[id] = s1[j];
        }
    }
}

static int outputs;

template<int N>
static bool block(const block_iq2_xxs* rows, const block_q8_1* x) {
    for (int wave = 0; wave < 4; ++wave) for (int pass = 0; pass < 4; ++pass) {
        Wave a[N], b[N], compact_a[N], compact_b[N];
        accumulate<N, false>(rows, x, wave, pass, a, b);
        accumulate<N, true>(rows, x, wave, pass, compact_a, compact_b);
        Wave expected[N][2];
        for (int j = 0; j < N; ++j) {
            expected[j][0] = warp_sum(a[j]);
            expected[j][1] = warp_sum(b[j]);
            const auto ca = warp_sum(compact_a[j]), cb = warp_sum(compact_b[j]);
            for (int lane : {0, 32}) {
                if (!same(ca.x[lane], expected[j][0].x[lane]) ||
                    !same(cb.x[lane], expected[j][1].x[lane])) return false;
            }
        }
        fold257(a, b);
        fold257(compact_a, compact_b);
        for (int j = 0; j < N; ++j) for (int lane : {0, 32}) {
            if (!same(a[j].x[lane], expected[j][0].x[lane]) ||
                !same(b[j].x[lane], expected[j][1].x[lane]) ||
                !same(compact_a[j].x[lane], expected[j][0].x[lane]) ||
                !same(compact_b[j].x[lane], expected[j][1].x[lane])) return false;
            outputs += 2;
        }
    }
    return true;
}

int main() {
    stage_grids();
    alignas(16) block_iq2_xxs rows[64*8];
    alignas(16) block_q8_1 x[4*64];
    for (int run = 0; run < 128; ++run) {
        for (auto& b : rows) {
            b.d = uint16_t(next_word() & 0xfbffu);
            for (auto& q : b.qs) q = uint16_t(next_word());
        }
        for (auto& b : x) {
            b.ds = {uint16_t(next_word() & 0xfbffu), uint16_t(next_word())};
            for (auto& q : b.qs) q = run == 0 ? 0 : int8_t(next_word());
        }
        if (!block<1>(rows, x) || !block<2>(rows, x) ||
            !block<3>(rows, x) || !block<4>(rows, x)) return 8;
    }
    if (outputs != 81920) return 9;
    std::printf("PASS  IQ2_XXS: %d pre-activation outputs per variant\n", outputs);
}
