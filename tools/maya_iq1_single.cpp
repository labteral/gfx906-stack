// Built by maya_iq1_single.py with the pinned row functions and ggml table.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string_view>
#include <vector>

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"
static_assert(QK_K == 256 && NGRID_IQ1S == 2048);
static_assert(sizeof(block_iq1_s) == 50 && sizeof(block_q8_K) == 292);
static_assert(std::numeric_limits<float>::is_iec559 && sizeof(float) == 4);

#ifdef MAYA_EMULATE
#include "maya_iq1_single_emu.hpp"
// Some x86 standard libraries include real SSE declarations through <random>.
namespace emu {
#define IQ_AVX2
#else
#include <cpuid.h>
#include <immintrin.h>
#define IQ_X86 1
#define IQ_AVX2 __attribute__((target("avx2,fma")))

// Build main at the compiler's default ISA. Only enter the targeted functions
// when both the CPU features and OS support for the YMM state are present.
__attribute__((target("xsave"))) static bool ymm_enabled() { return (_xgetbv(0) & 6) == 6; }
static bool supported() {
    unsigned a, b, c, d;
    constexpr unsigned required = bit_AVX | bit_FMA | bit_F16C | bit_OSXSAVE;
    return __get_cpuid(1, &a, &b, &c, &d) && (c & required) == required && ymm_enabled()
        && __get_cpuid_count(7, 0, &a, &b, &c, &d) && (b & bit_AVX2);
}
#endif

namespace original {
#include "original.inc"
}
namespace disabled {
#include "patched.inc"
}
#define DS4_TEST_IQ1_SINGLE 1
namespace enabled {
#include "patched.inc"
}
#undef DS4_TEST_IQ1_SINGLE
#ifdef MAYA_PAIR248
#ifdef MAYA_EMULATE
inline auto _mm256_load_si256(const void* ptr) {
    if (uintptr_t(ptr)%32) std::abort();
    return load<32>(ptr);
}
inline auto _mm256_permute2x128_si256(__m256i a,__m256i b,int m) {
    if (m!=0x20 && m!=0x31) std::abort();
    return make<uint8_t,32>([&](int i){return (i<16?a:b)[(m&1)*16+(i&15)];});
}
inline __m128 _mm_cvtepi32_ps(__m128i x) {
    const auto v=as<int32_t>(x);
    return {float(v[0]),float(v[1]),float(v[2]),float(v[3])};
}
#endif
#include "maya_pair248.hpp"
namespace pair248 {
using original::g_iq1_fma;
#if DS4_TEST_INDEX259 == 1 && defined(MAYA_PLANES_CHECK)
// Every lane sees the Cartesian product of the full high word and low byte.
// Distinct values in neighboring lanes catch a shuffle from the wrong word.
IQ_F16C void check_indices259() {
    block_iq1_s w{};
    alignas(32) uint16_t ix[64]{};
    for (unsigned h=0; h<65536; ++h) {
        for (int c=0; c<8; ++c) w.qh[c]=uint16_t(h+7919*c);
        for (int b=0; b<256; ++b) {
            for (int j=0; j<32; ++j) w.qs[j]=uint8_t(b+37*j);
            indices259(w,ix+16);
            for (int j=0; j<32; ++j) {
                const int hi=(w.qh[j/4]>>(3*(j%4)))&7;
                if (ix[j+16]!=(w.qs[j]|(hi<<8))) std::abort();
            }
        }
    }
    for (int j=0; j<16; ++j) if (ix[j] || ix[48+j]) std::abort();
    std::fprintf(stderr,"index259 checked 536870912 indices across 32 lanes\n");
}
#endif
#ifdef MAYA_PLANES_CHECK
inline bool used;
inline void pilot(const uint8_t* w,size_t rb,int n,const void* const* act,int nt,
                  float* const* out,int r0,int r1) {
    if (enabled(nullptr) || enabled("") || enabled("0") || enabled("10") || !enabled("1") ||
        dispatch(false,g_iq1_fma,w,rb,n,act,nt,out,r0,r1)) std::abort();
    used=dispatch(true,g_iq1_fma,w,rb,n,act,nt,out,r0,r1);
    if (!used) original::iq1s_rows_n(w,rb,n,act,nt,out,r0,r1);
}
#endif
#if defined(MAYA_PLANES_CHECK) || defined(MAYA_UNTIMED)
inline thread_local size_t blocks_read;
#endif
inline void iq1s_rows_n(const uint8_t* w,size_t rb,int n,const void* const* act,int nt,
                        float* const* out,int r0,int r1) {
    if (nt!=1 || n<1 || n%QK_K || n/QK_K>max_blocks || rb%sizeof(block_iq1_s)) {
        original::iq1s_rows_n(w,rb,n,act,nt,out,r0,r1);
        return;
    }
    const auto fn=(g_iq1_fma&1) ? rows<true> : rows<false>;
#if defined(MAYA_PLANES_CHECK) || defined(MAYA_UNTIMED)
    blocks_read+=size_t(r1-r0)*(n/QK_K);
#endif
    fn(reinterpret_cast<const block_iq1_s*>(w),rb/sizeof(block_iq1_s),n/QK_K,
       static_cast<const block_q8_K*>(act[0]),out[0],r0,r1,g_iq1_fma&2);
}
}
#endif
#ifdef MAYA_PLANES232
#include "maya_planes232_test.hpp"
#endif
#ifdef MAYA_EMULATE
}  // namespace emu
#ifdef MAYA_PAIR248
namespace pair248 = emu::pair248;
#endif
#ifdef MAYA_PLANES232
namespace planes232 = emu::planes232;
#endif
namespace original = emu::original;
namespace disabled = emu::disabled;
namespace enabled = emu::enabled;
#endif

namespace {
struct Case {
    std::string_view name;
    int nt, nb, first, rows, pad;  // pad in whole IQ1_S blocks
};

[[noreturn]] void fail(const Case& c, const char* message, int mode, int t = -1, int r = -1) {
    std::fprintf(stderr, "%s nt=%d nb=%d mode=%d token=%d row=%d %s\n",
                 c.name.data(), c.nt, c.nb, mode, t, r, message);
    std::exit(1);
}

float half(uint16_t h) {
    unsigned exp = (h >> 10) & 31, mantissa = h & 1023;
    float f = exp ? std::bit_cast<float>(((exp + 112) << 23) | (mantissa << 13)) : mantissa * 0x1p-24f;
    return h & 0x8000 ? -f : f;
}

float add_product(float a, float b, float c, bool fused) {
    if (fused) return std::fma(a, b, c);
    volatile float product = a * b;
    return product + c;
}

// Independent scalar decoding. Recompute delta from Q8 bytes, ignoring bsums.
// Each grid code supplies eight signs to two of the eight FP32 lanes.
float reference(const block_iq1_s* w, const block_q8_K* y, int nb, int mode) {
    float a[8]{}, delta = 0;
    for (int i = 0; i < nb; ++i) {
        int32_t dot[8]{}, correction = 0;
        for (int c = 0; c < 8; ++c) {
            unsigned h = w[i].qh[c];
            int scale = 1 + 2 * ((h >> 12) & 7);
            for (int j = 0; j < 4; ++j) {
                unsigned ix = w[i].qs[4 * c + j] + 256 * ((h >> (3 * j)) & 7);
                uint64_t grid = iq1s_grid[ix];
                for (int k = 0; k < 8; ++k) {
                    int q = y[i].qs[c * 32 + j * 8 + k];
                    int s = int8_t(grid >> (8 * k));
                    // PSIGNB negates in eight bits, including the -128 corner.
                    dot[2 * j + k / 4] += scale * int8_t(s * q);
                    correction += (h & 0x8000 ? -scale : scale) * q;
                }
            }
        }
        float d = y[i].d * half(w[i].d);
        for (int l = 0; l < 8; ++l) a[l] = std::fma(d, float(dot[l]), a[l]);
        delta = add_product(d, float(correction), delta, mode & 1);
    }
    for (int l = 0; l < 4; ++l) a[l] = a[l + 4] + a[l];
    float sum = (a[0] + a[2]) + (a[1] + a[3]);
    return add_product(0.125f, delta, sum, mode & 2);
}

void fill(const Case& c, std::vector<block_iq1_s>& weights, std::vector<block_q8_K>& acts) {
    std::mt19937 rng(1214 + c.nb * 17 + c.nt);
    for (auto& x : weights) {
        uint16_t sign_bit = rng() & 0x8000;
        x.d = c.name == "xs" ? uint16_t(0x1800 + rng() % 0xc00) : uint16_t(sign_bit | (rng() % 0x7c00));
        for (auto& q : x.qs) q = uint8_t(rng());
        for (auto& h : x.qh) h = uint16_t(rng());
    }
    for (int r = 0; r < c.rows; ++r) {
        auto& x = weights[(r + c.first) * (c.nb + c.pad)];
        if (c.name == "high_words") {
            // Odd multiplier permutes all 65536 high words across 8192 blocks.
            for (int j = 0; j < 8; ++j) x.qh[j] = uint16_t(40503 * (8u * r + j));
        } else if (c.name == "grid") {
            for (int j = 0; j < 32; ++j) {
                unsigned ix = (r + 37 * j) % 2048;
                x.qs[j] = uint8_t(ix);
                auto& h = x.qh[j / 4];
                int shift = 3 * (j % 4);
                h = uint16_t((h & ~(7 << shift)) | ((ix >> 8) << shift));
            }
        } else if (c.name == "min" || c.name == "max" || c.name == "zero") {
            // Grid 0 and 2047 contain only -1 and +1 respectively. Test both delta signs.
            x.d = 0x3c00;
            for (auto& q : x.qs) q = (r & 1) ? 255 : 0;
            for (auto& h : x.qh) h = 0x7000 | ((r & 1) ? 0xfff : 0) | ((r & 2) ? 0x8000 : 0);
        } else if (c.name == "subnormal") {
            x = {};
            x.d = 0x3c00;
            x.qs[1] = 5;  // grid[5] starts with zero, grid[0] starts with -1
        }
    }
    for (auto& a : acts) {
        a.d = float(int(rng() % 200001) - 100000) * 1.0e-6f;
        for (int j = 0; j < 256; ++j) {
            int q = int(rng() % 256) - 128;
            if (c.name == "grid") q = j - 128;
            if (c.name == "min") q = -128;
            if (c.name == "max") q = 127;
            if (c.name == "zero") q = 0;
            if (c.name == "subnormal") {
                a.d = std::numeric_limits<float>::denorm_min();
                q = j == 0 ? 1 : j == 8 ? 3 : 0;
            }
            a.qs[j] = int8_t(q);
            a.bsums[j / 16] += q;
        }
    }
}

void check(const Case& c) {
    const int stride = c.nb + c.pad, pitch = c.rows + 8;
    const int outputs = c.nt * c.rows, blocks = outputs * c.nb;
    std::vector<block_iq1_s> w((c.first + c.rows) * stride);
    std::vector<block_q8_K> y(c.nt * c.nb);
    fill(c, w, y);
#ifdef MAYA_PLANES232
    const planes232::Bank bank(w);
    auto encoded=bank.at(0), absent=encoded;
#if defined(MAYA_LINE246) || defined(MAYA_TRIT281)
    absent.codes=nullptr;
#else
    absent.meta=nullptr;
#endif
#endif
    std::vector<const void*> ap(c.nt);
    std::vector<float*> op(c.nt);
    for (int t = 0; t < c.nt; ++t) ap[t] = y.data() + t * c.nb;
    const float guard = std::bit_cast<float>(0x7fc01234u);
    std::vector<float> result(c.nt * pitch);
    std::vector<uint32_t> mode_zero(outputs);
    int fa_diffs = 0, ff_diffs = 0;
    for (int mode = 0; mode < 4; ++mode) {
        original::g_iq1_fma = disabled::g_iq1_fma = enabled::g_iq1_fma = mode;
        std::vector<uint32_t> expected(outputs);
        for (int t = 0; t < c.nt; ++t) {
            for (int r = 0; r < c.rows; ++r) {
                float v = reference(&w[(c.first + r) * stride], &y[t * c.nb], c.nb, mode);
                if (!std::isfinite(v)) fail(c, "nonfinite reference", mode, t, r);
                int k = t * c.rows + r;
                expected[k] = std::bit_cast<uint32_t>(v);
                if (mode == 0) mode_zero[k] = expected[k];
                if (mode == 1) fa_diffs += mode_zero[k] != expected[k];
                if (mode == 2) ff_diffs += mode_zero[k] != expected[k];
            }
        }
#ifdef MAYA_EMULATE
        std::vector<emu::Lanes> original_lanes;
#endif
#ifdef MAYA_PAIR248
        const auto functions = std::array{original::iq1s_rows_n, disabled::iq1s_rows_n, enabled::iq1s_rows_n,
                                          pair248::iq1s_rows_n, pair248::pilot};
#elif defined(MAYA_PLANES232)
        const auto functions = std::array{original::iq1s_rows_n, disabled::iq1s_rows_n, enabled::iq1s_rows_n,
                                          planes232::iq1s_rows_n, planes232::iq1s_rows_n};
#else
        const auto functions = std::array{original::iq1s_rows_n, disabled::iq1s_rows_n, enabled::iq1s_rows_n};
#endif
        for (int impl = 0; impl < int(functions.size()); ++impl) {
            std::fill(result.begin(), result.end(), guard);
            for (int t = 0; t < c.nt; ++t) op[t] = result.data() + t * pitch + 4;
#ifdef MAYA_EMULATE
            emu::lanes.clear();
            emu::widenings = 0;
#endif
            const uint8_t* input=reinterpret_cast<const uint8_t*>(w.data());
#ifdef MAYA_PAIR248
            pair248::blocks_read=0;
            const bool paired=impl==3 && c.nt==1 && c.nb<=20;
            const bool pilot=impl==4 && c.nt==1 && (mode&1) && c.rows && !c.pad && (c.nb==9 || c.nb==20);
#endif
#ifdef MAYA_PLANES232
            planes232::blocks_read=0;
            if (impl>=3) input=reinterpret_cast<const uint8_t*>(impl==3 ? &encoded : &absent);
#endif
            functions[impl](input, sizeof(w[0]) * stride, c.nb * QK_K,
                            ap.data(), c.nt, op.data(), c.first, c.first + c.rows);
#ifdef MAYA_PAIR248
            if (pair248::blocks_read!=(paired ? size_t(blocks) : 0)) fail(c,"wrong pair dispatch",mode);
            if (impl==4 && pair248::used!=pilot) fail(c,"wrong pilot dispatch",mode);
#endif
#ifdef MAYA_PLANES232
            if (planes232::blocks_read!=(impl==3 && c.nt==1 ? size_t(blocks) : 0))
                fail(c, "wrong packed dispatch", mode);
#endif
#ifdef MAYA_EMULATE
            bool scaled = impl == 2 && c.nt == 1;
#ifdef MAYA_PAIR248
            scaled |= paired || pilot;
#endif
#ifdef MAYA_PLANES232
            scaled |= impl == 3 && c.nt == 1;
#endif
            size_t expected_widenings = size_t(blocks) * (scaled ? 1 : 8);
#if DS4_TEST_DUO290 == 1
            if (impl == 3 && (mode & 1) && c.nt == 1) {
                // One additional full-width correction per pair and block.
                // Put the observed integer lanes back in the original row order.
                expected_widenings += size_t(c.rows/2)*c.nb;
                const auto paired = emu::lanes;
                if (paired.size() != size_t(blocks)) fail(c, "missing paired block", mode);
                for (int r = 0; r+1 < c.rows; r += 2)
                    for (int p = 0; p < 2; ++p)
                        for (int i = 0; i < c.nb; ++i)
                            emu::lanes[(r+p)*c.nb+i] = paired[r*c.nb+2*i+p];
            }
#endif
            if (emu::widenings != expected_widenings || emu::lanes.size() != size_t(blocks))
                fail(c, "wrong widening or block count", mode);
            if (impl == 0) original_lanes = emu::lanes;
            else if (emu::lanes != original_lanes) fail(c, "different pre-FMA integer lanes", mode);
#endif
            for (int t = 0; t < c.nt; ++t) {
                for (int r = -4; r < c.rows + 4; ++r) {
                    const uint32_t want = r < 0 || r >= c.rows ? std::bit_cast<uint32_t>(guard) : expected[t * c.rows + r];
                    const uint32_t got = std::bit_cast<uint32_t>(op[t][r]);
                    if (want != got) {
                        std::fprintf(stderr, "implementation=%d expected=%08x actual=%08x\n", impl, want, got);
                        fail(c, "output or guard mismatch", mode, t, r);
                    }
                }
            }
        }
    }
    if (c.name == "subnormal" && ff_diffs == 0) fail(c, "final FMA not distinguished", 2);
    if (c.name == "random" && fa_diffs == 0) fail(c, "delta FMA not distinguished", 1);
    std::printf("%s,%d,%d,%d,%d,%d,4,%d,%d,%d,%d\n", c.name.data(), c.nt, c.nb, c.first, c.rows, c.pad,
                4 * outputs, 4 * blocks, fa_diffs, ff_diffs);
}
}  // namespace

int main() {
#ifndef MAYA_EMULATE
    if (!supported()) {
        std::fprintf(stderr, "SKIP native IQ1_S (requires AVX2, FMA, F16C and OS YMM support)\n");
        return 77;
    }
#endif
#if DS4_TEST_INDEX259 == 1 && defined(MAYA_PLANES_CHECK)
    pair248::check_indices259();
#endif
#if defined(MAYA_TRIT281) && defined(MAYA_PLANES_CHECK)
    planes232::check281();
#endif
#if DS4_TEST_SCALES303 && defined(MAYA_PLANES_CHECK)
    unsigned checked = 0;
    for (unsigned h=0; h<65536; ++h) {
        if ((h & 0x7c00)==0x7c00) continue;
        block_iq1_s x{};
        x.d=uint16_t(h);
        for (int c=0; c<8; ++c) x.qh[c]=uint16_t(h+8191*c);
        planes232::Meta m{};
        planes232::Codes code{};
        planes232::encode(x,code,m);
        planes232::validate(x,code,m);
#if DS4_TEST_BUILD242 == 1
        planes232::Meta alt{};
        planes232::Codes fast{};
        planes232::encode242(planes232::grid242(),x,fast,alt);
        if (std::memcmp(&m,&alt,sizeof(m)) || std::memcmp(&code,&fast,sizeof(code))) std::abort();
#endif
#if DS4_TEST_SCALES303 == 76
        if (std::bit_cast<uint32_t>(m.d)!=std::bit_cast<uint32_t>(half(x.d))) std::abort();
#endif
        ++checked;
    }
    if (checked!=63488) std::abort();
#endif
    std::puts("fixture,tokens,blocks,first_row,rows,pad_blocks,modes,outputs,block_results,mode0_vs1,mode0_vs2");
    for (int nt : {1, 2, 3, 5, 9}) check({"startup_shape", nt, 8, 0, 13, 0});
    for (int nb : {9, 20}) {
        check({"xs", 1, nb, 0, nb == 9 ? 5120 : 2304, 0});
        check({"random", 1, nb, 0, 1024, 0});
        check({"band", 1, nb, 13, 64, 1});
        check({"empty", 1, nb, 3, 0, 0});
        for (int nt : {2, 3, 4, 5, 8}) check({"fallback", nt, nb, 5, 17, 2});
    }
    for (int nb : {19, 21, 40, 41}) check({"segment", 1, nb, 1, 23, 1});
    check({"high_words", 1, 1, 0, 8192, 0});
    check({"grid", 1, 1, 0, 2048, 0});
    for (auto name : {"min", "max", "zero"}) check({name, 1, 1, 0, 4, 0});
    check({"subnormal", 1, 1, 0, 1, 0});
#ifdef MAYA_EMULATE
    if (emu::min_pair != -30720 || emu::max_pair != 30480) {
        std::fprintf(stderr, "failed to reach the scaled pair limits\n");
        return 1;
    }
#endif
}
