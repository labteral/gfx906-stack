// CPU-only replay of the exact table fill and IQ2_XXS unpacker from the patch.
#include "shim.inc"
static Dim blockDim{256, 1};
inline uint2 make_uint2(uint32_t x, uint32_t y) { return {x, y}; }
#include "math.inc"

static void check(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "sign269 %s\n", message);
        std::exit(1);
    }
}

// V_PERM_B32 bytes 0..3 come from src1 and 4..7 from src0.
static uint32_t perm269(uint32_t src0, uint32_t src1, uint32_t selectors) {
    uint64_t palette = (uint64_t(src0) << 32) | src1;
    uint32_t codes = 0;
    for (unsigned shift = 0; shift < 32; shift += 8) {
        unsigned ix = (selectors >> shift) & 255;
        check(ix < 8 && (ix & 3) != 2, "invalid palette index");
        codes |= uint32_t((palette >> (8*ix)) & 255) << shift;
    }
    return codes;
}
#define __builtin_amdgcn_perm perm269
#include "decode269.inc"
#undef __builtin_amdgcn_perm
#include "iq2_fault323.hpp"

static_assert(kThreads == 256 && Ty<kIQ2_XXS>::TAB == 512 && sizeof(block_iq2_xxs) == 66);
static_assert(select269(kIQ2_XXS, 1, 1, false, 2, false, false));
static_assert(!select269(kIQ2_XXS, 1, 1, true, 2, false, false));
static_assert(!select269(kIQ2_XXS, 4, 1, false, 4, true, true));
static_assert(!select269(kIQ2_XXS, 4, 1, false, 2, false, false));
static_assert(!select269(kIQ1_S, 4, 1, false, 4, false, true));

int main() {
    for (int n = 1; n <= 8; ++n)
        check(select269(kIQ2_XXS, n, 1, false, 4, false, true) == (n == 4 || n == 5 || n == 6), "capacity");
    constexpr unsigned guard = 0xa5a5a5a5;
    std::array<uint32_t, 514> storage;
    storage.fill(guard);
    for (threadIdx.x = 0; threadIdx.x < kThreads; ++threadIdx.x) load269(storage.data()+1);
    check(storage.front() == guard && storage.back() == guard, "table guards");
    auto original = std::bit_cast<std::array<uint2, 256>>(iq2xxs_grid);
    std::array<uint2, 256> packed;
    std::memcpy(packed.data(), storage.data()+1, sizeof packed);
    for (unsigned i = 0; i < 256; ++i) {
        uint64_t word = std::bit_cast<uint64_t>(packed[i]);
        for (int b = 0; b < 8; ++b) {
            uint8_t g = iq2xxs_grid[i] >> (8*b);
            check((g == 8 || g == 25 || g == 43) && uint8_t(word >> (8*b)) == (g & 3), "grid byte");
        }
    }

    // Each field covers every grid/sign pair at every scale and sub-block.
    // Neighbours follow different permutations. Alternate the 66-byte blocks.
    alignas(8) uint16_t words[66]{};
    const auto* row = reinterpret_cast<const uint8_t*>(words);
    unsigned samples = 0;
    for (unsigned ib = 0; ib < 8; ++ib)
        for (unsigned hs = 0; hs < 16; ++hs)
            for (unsigned mask = 0; mask < 128; ++mask)
                for (unsigned i = 0; i < 256; ++i) {
                    unsigned block = (ib + hs + mask + i) & 1;
                    auto* b = words + block * 33;
                    b[0] = (samples % 0x7c00) | ((samples & 0x10000) >> 1);
                    unsigned idx[4], signs[4], a0 = 0, a1 = hs << 28;
                    for (unsigned l = 0; l < 4; ++l) {
                        idx[l] = ((2*l+1)*i + 17*ib + 31*l + mask) & 255;
                        signs[l] = ((2*l+3)*mask + 7*l + hs) & 127;
                        a0 |= idx[l] << (8*l);
                        a1 |= signs[l] << (7*l);
                    }
                    std::memcpy(b+1+4*ib, &a0, 4);
                    std::memcpy(b+3+4*ib, &a1, 4);
                    Sub ref{}, got{};
                    unsigned kb = 8*block + ib;
                    decode<kIQ2_XXS>(row, kb, reinterpret_cast<const uint32_t*>(original.data()), ref);
                    unpack269(row, kb, reinterpret_cast<const uint32_t*>(packed.data()), got);
                    check(std::bit_cast<uint32_t>(ref.d) == std::bit_cast<uint32_t>(got.d) &&
                          got.s0 == ref.s0 && got.s1 == ref.s1 && got.s0 == int(2*hs + 1), "scale");
                    if (std::memcmp(ref.q, got.q, sizeof ref.q) != 0) return 2;
                    for (unsigned j = 0; j < 32; ++j) {
                        int g = uint8_t(iq2xxs_grid[idx[j/8]] >> (8*(j%8)));
                        int expected = (ksigns_iq2xs[signs[j/8]] >> (j%8)) & 1 ? -g : g;
                        check(int8_t(uint32_t(got.q[j/4]) >> (8*(j%4))) == expected, "GGML sign");
                    }
                    ++samples;
                }
    auto fault = packed;
    fault[255] = fault[0];
    check(check_iq2_fault323([&](uint32_t ids, uint32_t aux, bool bad, uint32_t* dst) {
        std::memcpy(words+1, &ids, 4);
        std::memcpy(words+3, &aux, 4);
        Sub got{};
        unpack269(row, 0, reinterpret_cast<const uint32_t*>((bad ? fault : packed).data()), got);
        std::memcpy(dst, got.q, 8*sizeof(*dst));
    }), "entry 255 fault");
    std::printf("PASS  sign269 CPU replay, %u sub-blocks, %u signed codes, entry 255 fault detected\n", samples, 32*samples);
}
