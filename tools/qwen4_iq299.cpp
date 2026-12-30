// Compare the actual Split<23> and both optional readers with scalar IQ4_XS.
#include "qwen4_dot.hpp"
#include <cstdio>
#include <cstring>
#include <initializer_list>

#define __device__
#define __forceinline__ inline
#define STRATA_HIP_GFX906 1
#define __gfx906__ 1
#define STRATA_TEST_FOLD257 1
struct int2 { int x, y; };
static int2 make_int2(int a, int b) { return {a, b}; }
static uint16_t __ushort_as_half(uint16_t h) { return h; }
static float __half2float(uint16_t h) { return widen(h); }
using ggml_half = uint16_t;
constexpr int QK_K = 256;
template<int> struct Split;
#include "ref299.inc"

#define STRATA_TEST_IQ299 1
namespace plain {
#include "trial299.inc"
}
#undef STRATA_TEST_IQ299
#define STRATA_TEST_IQ299 2
namespace fused {
#include "trial299.inc"
}
#undef STRATA_TEST_IQ299

static bool equal(float x, float y) { return !std::memcmp(&x, &y, sizeof x); }
static uint32_t next_word() {
    static uint32_t state = 0xc0182beu;
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

int main() {
    static_assert(sizeof(int2) == 8);
    // Vary every adjacent byte pair through all values, including bytes
    // straddling a word rotation. Check the two nibble streams independently.
    for (unsigned p = 0; p < 65536; ++p) {
        uint32_t q = (next_word() & 0xffff0000u) | p;
        for (int rot = 0; rot < 4; ++rot) {
            for (auto v : {plain::decode299(q), fused::decode299(q)}) {
                for (int lane = 0; lane < 4; ++lane) {
                    const unsigned x = q >> (8 * lane);
                    if (int8_t(uint32_t(v.x) >> (8 * lane)) != kvalues_iq4nl[x & 15] ||
                        int8_t(uint32_t(v.y) >> (8 * lane)) != kvalues_iq4nl[(x >> 4) & 15]) return 2;
                }
            }
            q = (q >> 8) | (q << 24);
        }
    }
    // Eight 136-byte blocks per 2,048-wide row. Consecutive rows span all
    // finite binary16 headers. Vary low and high scale fields independently.
    alignas(16) block_iq4_xs weights[8];
    alignas(16) block_q8_1 x[4][64];
    unsigned headers = 0, segments = 0, partials = 0;
    uint64_t covered[8] = {};
    for (unsigned bits = 0; bits < 65536; bits += 8) {
        if ((bits & 0x7c00) == 0x7c00) continue;
        for (int b = 0; b < 8; ++b) {
            auto& w = weights[b];
            w.d = uint16_t(bits + b);
            w.scales_h = uint16_t(next_word());
            for (auto& s : w.scales_l) s = uint8_t(next_word());
            for (auto& q : w.qs) q = uint8_t(next_word());
            ++headers;
        }
        for (auto& pos : x) for (auto& tile : pos) {
            tile.ds = {uint16_t(next_word() & 0xfbffu), uint16_t(next_word())};
            for (auto& q : tile.qs) q = int8_t(next_word());
        }
        for (int k = 0; k < 64; ++k) {
            const int b = k / 8, i = k % 8, iqs = i * 4;
            const auto& w = weights[b];
            const auto a = Split<23>::load<false>(weights, b, iqs, nullptr);
            const auto r = plain::IQ299::load<false>(weights, b, iqs, nullptr);
            const auto f = fused::IQ299::load<false>(weights, b, iqs, nullptr);
            const int scale = ((w.scales_l[i / 2] >> (4 * (i % 2))) & 15) |
                              (((w.scales_h >> (2 * i)) & 3) << 4);
            covered[i] |= uint64_t(1) << scale;
            for (auto v : {a, r, f}) {
                if (v.ls != scale || !equal(v.dw, widen(w.d))) return 3;
                for (int t = 0; t < 16; ++t) {
                    const unsigned byte = w.qs[16*i + t], shift = 8 * (t % 4);
                    if (int8_t(uint32_t(v.v[t/4].x) >> shift) != kvalues_iq4nl[byte & 15] ||
                        int8_t(uint32_t(v.v[t/4].y) >> shift) != kvalues_iq4nl[byte >> 4]) return 4;
                }
            }
            ++segments;
            for (auto& pos : x) {
                int sum = 0;
                for (int t = 0; t < 16; ++t) {
                    const unsigned byte = w.qs[16*i + t];
                    sum += kvalues_iq4nl[byte & 15] * pos[k].qs[t] +
                           kvalues_iq4nl[byte >> 4] * pos[k].qs[16+t];
                }
                const float exact = (widen(w.d) * widen(pos[k].ds.x)) * float(sum * (scale-32));
                const auto* tile = pos + 8*b;
                if (!equal(exact, Split<23>::apply(a, tile, iqs)) ||
                    !equal(exact, plain::IQ299::apply(r, tile, iqs)) ||
                    !equal(exact, fused::IQ299::apply(f, tile, iqs))) return 5;
                ++partials;
            }
        }
    }
    for (auto mask : covered) if (mask != ~uint64_t(0)) return 6;
    std::printf("PASS  iq299 pairs=262144 headers=%u segments=%u partials=%u\n", headers, segments, partials);
}
