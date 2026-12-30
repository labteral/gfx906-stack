// Host emulation of the Qwen 4 gfx906 quantized dot primitives.
#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
using std::size_t;
using std::uint8_t;
using std::uint16_t;
using std::uint32_t;

struct half2 { uint16_t x, y; };
struct float2 { float x, y; };
struct alignas(4) block_q8_1 { half2 ds; int8_t qs[32]; };
static_assert(sizeof(block_q8_1) == 36 && sizeof(int) == 4);
static float widen(uint16_t h) {
    const int e = (h >> 10) & 31;
    if (e == 31) std::abort();
    float f = std::ldexp(float((h & 1023) + (e ? 1024 : 0)), e ? e-25 : -24);
    return h & 0x8000 ? -f : f;
}
static float2 __half22float2(half2 h) { return {widen(h.x), widen(h.y)}; }
static float __low2float(half2 h) { return widen(h.x); }
static int ggml_cuda_dp4a(unsigned a, unsigned b, int c) {
    for (int i = 0; i < 32; i += 8)
        c += int(int8_t(a >> i)) * int(int8_t(b >> i));
    return c;
}
static uint32_t perm291(uint32_t hi, uint32_t lo, unsigned sel) {
    const uint64_t table = (uint64_t(hi) << 32) | lo;
    uint32_t v = 0;
    for (int i = 0; i < 32; i += 8) {
        const unsigned k = (sel >> i) & 255;
        if (k >= 8) std::abort();
        v |= uint32_t((table >> (8*k)) & 255) << i;
    }
    return v;
}

#define __builtin_amdgcn_perm perm291
