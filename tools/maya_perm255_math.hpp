// Included by the serial wave harness. Only emulate selectors used by the
// patch. Vega V_PERM_B32 selectors 0..2 index little-endian bytes of src1.
static size_t permutations;
static uint32_t perm255(uint32_t src0, uint32_t src1, uint32_t selectors) {
    check(src0 == src1, "unequal permutation inputs");
    uint32_t out = 0;
    for (unsigned shift = 0; shift < 32; shift += 8) {
        const unsigned n = (selectors >> shift) & 255;
        check(n < 3, "invalid trit");
        out |= ((src1 >> (8 * n)) & 255) << shift;
    }
    ++permutations;
    return out;
}
#ifdef TEST_FILL292
static size_t visits292, blocks292;
static int sequence292[kThreads];
static void record292(int j) {
    const int t = threadIdx.x, n = sequence292[t]++;
    check(n < 8 && j == 4*t + (n/4)*4*kThreads + n%4, "unexpected grid read");
    ++visits292;
}
static void finish292(bool loaded) {
    check(visits292 == (loaded ? 2048u : 0u), "wrong number of grid reads");
    visits292 = 0;
    std::fill_n(sequence292, kThreads, 0);
}
#endif

#ifdef TEST_GATE295
#include "maya_code294_math.hpp"
static size_t tables295;
static void check295(const uint32_t* tab) {
    constexpr uint32_t code[] = {7, 1, 2, 3, 255, 4, 5, 6, 0};
    for (int j = 0; j < 2048; ++j) {
        uint32_t expected = 0;
        for (int k = 0; k < 4; ++k) {
            const int a = int8_t(iq1s_grid[j] >> (8*k)) + 1;
            const int b = int8_t(iq1s_grid[j] >> (8*k + 32)) + 1;
            expected |= code[a+3*b] << (8*k);
        }
        check(tab[j] == expected, "wrong pair byte");
    }
    ++tables295;
}
#else
#define __builtin_amdgcn_perm perm255
#include "decode255.inc"
#undef __builtin_amdgcn_perm
#endif

#ifdef TEST_PERM292
static size_t tables292;
static void check292(const uint32_t* tab) {
    for (int j = 0; j < 2048; ++j)
        for (int i = 0; i < 8; ++i) {
            const int trit = int8_t(iq1s_grid[j] >> (8*i));
            const int selector = (tab[2*j + i/4] >> (8*(i%4))) & 255;
            check(selector == trit + 1, "wrong selector byte");
        }
    ++tables292;
}
#endif

static void grid255() {
    static_assert(sizeof(block_iq1_s) == 50);
#ifdef TEST_PERM292
    alignas(16) uint32_t pairs[4096];
    std::fill_n(pairs, 4096, 0xdeadbeefu);
    for (int t = 0; t < kThreads; ++t) {
        threadIdx.x = t;
        iq1s_table292(pairs);
    }
    check292(pairs);
    finish292(true);
#endif
    // Each of the four fields covers the entire 11-bit grid for each sign,
    // scale and sub-block. Vary its neighbours independently of the unpacker.
    uint16_t words[50]{};
    auto* row = reinterpret_cast<uint8_t*>(words);
    unsigned samples = 0;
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
#ifdef TEST_PERM292
                iq1s_perm292(row, kb, pairs, got);
#else
                iq1s_perm255(row, kb, iq1s_grid_gpu, got);
#endif
                check(std::bit_cast<uint32_t>(ref.d) == std::bit_cast<uint32_t>(got.d) &&
                      ref.s0 == got.s0 && ref.s1 == got.s1 && got.s0 == 2*(hs & 7) + 1, "scale");
                check(std::memcmp(ref.q, got.q, sizeof ref.q) == 0, "packed codes");
                for (int j = 0; j < 32; ++j) {
                    int trit = int8_t(iq1s_grid[idx[j/8]] >> (8*(j%8)));
                    check(int8_t(uint32_t(got.q[j/4]) >> (8*(j%4))) == 8*trit + (hs < 8 ? 1 : -1),
                          "ggml CPU grid");
                }
                ++samples;
            }
    check(permutations == 8*samples, "permutation count");
    std::printf("Byte decoder CPU simulation, %u sub-blocks, %u signed codes, %zu permutations\n",
                samples, 32*samples, permutations);
#ifdef TEST_GATE295
    alignas(16) uint32_t grouped[2048];
    std::fill_n(grouped, 2048, 0xdeadbeefu);
    for (threadIdx.x = 0; threadIdx.x < kThreads; ++threadIdx.x) iq1s_table292(grouped);
    finish292(true);
    check295(grouped);
    check294(grouped);
#endif
}
