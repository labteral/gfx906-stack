// Vega V_PERM_B32, low four source bytes from src1. Only emulate the
// selector classes reached by code294. Check the effective signed weights
// independently with ggml's CPU table, including the zero integer product.
#include <cassert>
#ifndef TEST_GATE295
static size_t permutations;
#endif
static uint32_t perm294(uint32_t src0, uint32_t src1, uint32_t selector) {
    const uint64_t in = (uint64_t(src0) << 32) | src1;
    uint32_t out = 0;
    for (unsigned shift = 0; shift < 32; shift += 8) {
        const unsigned n = (selector >> shift) & 255;
        uint32_t b;
        if (n < 8) b = (in >> (n*8)) & 255;
        else if (n == 8) b = (src1 & 0x8000u) ? 255u : 0u;
        else if (n == 12) b = 0;
        else {
            assert(n == 255 || n == 248);
            b = 255;
        }
        out |= b << shift;
    }
    ++permutations;
    return out;
}

#define __builtin_amdgcn_perm perm294
#ifdef TEST_GATE295
#include "decode255.inc"
#else
#include "decode294.inc"
#endif
#undef __builtin_amdgcn_perm

static void check294(const uint32_t* table) {
    // All 9^4 input words, including adjacent maximum nibbles.
    constexpr uint32_t book[] = {7, 1, 2, 3, 255, 4, 5, 6, 0};
    for (unsigned v = 0; v < 6561; ++v) {
        uint32_t input = 0, expected = 0;
        for (unsigned x = v, j = 0; j < 4; ++j, x /= 9) {
            input |= ((x%3) + ((x/3)%3)*16) << (j*8);
            expected |= book[x%9] << (j*8);
        }
        assert(selector294(input) == expected);
    }
    for (int j = 0; j < 2048; ++j) assert(table[j] == selector294(iq1s_grid_gpu[j]));
    // Isolate each member of each pair. The artificial block only uses ID zero.
    unsigned products = 0;
    for (int pair = 0; pair < 9; ++pair)
        for (int hs = 0; hs < 16; ++hs) {
            uint16_t block[25]{0x3c00};
            block[17] = hs << 12;
            const uint32_t entry = selector294((pair%3 + 16*(pair/3)) * 0x01010101u);
            Sub s{};
            decode294(reinterpret_cast<const uint8_t*>(block), 0, &entry, s);
            for (int side : {0, 1})
                for (int x = -128; x <= 127; ++x) {
                    int4 a{}, b{};
                    (side ? a.y : a.x) = x & 255;
                    const int trit = (side ? pair/3 : pair%3) - 1;
                    const int weight = (8*trit + (hs < 8 ? 1 : -1)) * (2*(hs & 7) + 1);
                    const float expected = float(weight * x) * 0.125f;
                    assert(std::bit_cast<uint32_t>(sub_dot<kIQ1_S>(s, a, b)) == std::bit_cast<uint32_t>(expected));
                    ++products;
                }
        }
    assert(products == 73728);
    uint16_t words[50]{};
    auto* row = reinterpret_cast<uint8_t*>(words);
    unsigned samples = 0, changed = 0;
    for (int ib = 0; ib < 8; ++ib)
        for (int hs = 0; hs < 16; ++hs)
            for (int i = 0; i < 2048; ++i) {
                const int block = (ib + hs + i) & 1;
                auto* b = words + block * 25;
                b[0] = (samples % 0x7c00) | ((samples & 0x10000) >> 1);
                unsigned h = hs << 12, idx[4];
                for (int l = 0; l < 4; ++l) {
                    idx[l] = ((2*l + 1)*i + 317*l + 67*ib + 23*hs) & 2047;
                    reinterpret_cast<uint8_t*>(b)[2 + 4*ib + l] = uint8_t(idx[l]);
                    h |= (idx[l] >> 8) << (3*l);
                }
                b[17 + ib] = h;
                const int kb = 8*block + ib;
                Sub ref{}, got{};
                Raw1 r{};
                iq1_load<kIQ1_S>(row, kb, r);
                iq1_decode<kIQ1_S>(r, kb, iq1s_grid_gpu, ref);
                decode294(row, kb, table, got);
                assert(std::bit_cast<uint32_t>(ref.d) == std::bit_cast<uint32_t>(got.d));
                const int scale = 2*(hs & 7) + 1;
                assert(got.s0 == got.s1 && got.s0 == (hs < 8 ? -scale : scale));
                for (int j = 0; j < 32; ++j) {
                    const int trit = int8_t(iq1s_grid[idx[j/8]] >> (8*(j%8)));
                    const int q = int8_t(uint32_t(got.q[j/4]) >> (8*(j%4)));
                    const int original = scale * (8*trit + (hs < 8 ? 1 : -1));
                    assert(q * got.s0 == original);
                    changed += q * scale != original;
                }
                int4 a{}, z{};
                if (i & 1) a = {-1, 0x7f7f7f7f, int(0x80808080u), -1};
                const auto dot = [&](const Sub& s) {
                    return std::bit_cast<uint32_t>(sub_dot<kIQ1_S>(s, a, z));
                };
                assert(dot(ref) == dot(got));
                ++samples;
            }
    assert(samples == 262144 && changed == samples*16);
    std::printf("PASS  code294 6561 words, %u products, %u subblocks, %u weights, %u wrong scales detected\n",
                products, samples, samples*32, changed);
}
