// Host types and table setup for IQ2_XXS reader and fused reduction tests.
#pragma once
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

static uint32_t old_grid[512], grid[384];
using Base = Split<16>;

static void stage_grids() {
    static_assert(sizeof(block_iq2_xxs) == 66 && sizeof(uint2) == 8);
    for (int tid = 255; tid >= 0; --tid) {
        old_grid[tid] = uint32_t(iq2xxs_grid[tid]);
        old_grid[256+tid] = uint32_t(iq2xxs_grid[tid] >> 32);
        Sign305::stage(grid, tid);
    }
}
