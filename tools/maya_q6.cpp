// Generated-weight checks. Compile only via maya_q6.py, which extracts Maya's
// original and patched Q6_K branches and stages the private host conversion.
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "reference.inc"

static_assert(std::endian::native == std::endian::little && sizeof(int) == 4);
static void check(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "Q6_K check failed: %s\n", message);
        std::exit(1);
    }
}
static uint32_t bits(float v) { return std::bit_cast<uint32_t>(v); }
static uint32_t next_word() {
    static uint32_t state = 0xc65337acU;
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

#define __global__
#define __device__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define DS4_IQ_STRICT_FP 0
using std::fmaf;
using std::min;
struct alignas(16) int4 { int x,y,z,w; };
struct Dim { int x, y; } blockIdx{}, threadIdx{};
inline void pdl_wait() {}
inline void pdl_trigger() {}
inline float __fmul_rn(float a, float b) { return a * b; }
inline float __fadd_rn(float a, float b) { return a + b; }
inline float __fsub_rn(float a, float b) { return a - b; }
inline float h2f(const uint8_t* src) { return q5k_f16_host(src[0] | (src[1] << 8)); }
inline uint32_t __funnelshift_r(uint32_t a, uint32_t b, uint32_t s) {
    return (uint32_t) ((a | ((uint64_t)b << 32)) >> (s & 31));
}
inline int __dp4a(uint32_t a, uint32_t b, int c) {
    for (int i = 0; i < 32; i += 8) c += (int8_t)(a >> i) * (int8_t)(b >> i);
    return c;
}

// Record the FP32 operands immediately before the unchanged shuffle tree.
// This checks every active lane, even when errors would cancel in the row sum.
static std::vector<uint32_t> operands;
inline float warp_sum(float v) { operands.push_back(bits(v)); return v; }
template<int RW> inline float lanes_sum(float v) { static_assert(RW == 4); return warp_sum(v); }
#define __shared__
inline void __syncthreads() {}
template<int T> inline void load_tab(uint32_t*) { static_assert(T == 14 || T == 0x140006 || T == 0x162006); }
#include "kernels.inc"

static size_t blocks, codes, cases, lane_values, rows, protected_bits;
static void inverse(const uint8_t* src, uint8_t* dst) {
    const bool front = ((uintptr_t)src & 2) != 0;
    const auto* base = src + (front ? 2 : 0);
    std::memset(dst, 0, 192);
    std::memcpy(dst + 192, base + 192, 16);
    std::memcpy(dst + 208, src + (front ? 0 : 208), 2);
    for (int i = 0; i < 256; ++i) {
        const int group = i / 32, quarter = group % 4;
        const int lo = (base[16 * group + i % 16] >> (4 * (i / 16 % 2))) & 15;
        const int hi = (base[128 + 8 * group + i % 8] >> (2 * (i / 8 % 4))) & 3;
        dst[64 * (i / 128) + 32 * (quarter % 2) + i % 32] |= lo << (4 * (quarter / 2));
        dst[128 + 32 * (i / 128) + i % 32] |= hi << (2 * quarter);
    }
}

static void roundtrip(const uint8_t* source, const uint8_t* packed) {
    uint8_t rebuilt[210];
    inverse(packed, rebuilt);
    check(std::memcmp(source, rebuilt, sizeof rebuilt) == 0, "round trip");
    ++blocks;
}

#ifndef TEST_ROW162
static void basis() {
    for (int offset : {0, 2}) {
        alignas(16) uint8_t raw[214], source[210];
        for (int i = 0; i < 210 * 8; ++i) {
            std::memset(raw, 0xa5, sizeof raw);
            std::memset(source, 0, sizeof source);
            source[i/8] = 1U << (i % 8);
            uint8_t* p = raw + offset;
            std::memcpy(p, source, sizeof source);
            pack_q6_140(p, sizeof source, (uintptr_t)p);
            roundtrip(source, p);
            for (int j = 0; j < (int)sizeof raw; ++j)
                if (j < offset || j >= offset + 210) check(raw[j] == 0xa5, "boundary write");
            ++protected_bits;
        }
    }
}

#endif

static void compare_block(const uint8_t* original, const uint8_t* packed, int first = 0) {
#ifdef TEST_ROW162
    alignas(16) uint8_t block[210];
    std::memcpy(block, packed + 16 * first, 128);
    std::memcpy(block + 128, packed + 4096 + 8 * first, 64);
    std::memcpy(block + 192, packed + 6144 + 2 * first, 16);
    std::memcpy(block + 208, packed + 6656 + 2 * (first / 8), 2);
    roundtrip(original, block);
#else
    roundtrip(original, packed);
#endif
    float ref[256];
    q6k_values(original, ref);
    for (int i = 0; i < 8; ++i) {
        Sub u{}, up{}, s{}, sp{};
        decode_q6_u140<kQ6_K>(original, i, u);
        decode_q6_u140<kQ6Packed140>(packed, first+i, up);
        decode<kQ6_K>(original, i, nullptr, s);
        decode<kQ6Packed140>(packed, first+i, nullptr, sp);
        for (const Sub* v : {&u, &up, &s, &sp}) {
            check(v->s0 == (int8_t)original[192+2*i] && v->s1 == (int8_t)original[193+2*i], "scales");
            check(bits(v->d) == bits(h2f(original + 208)), "block scale");
        }
        check(!std::memcmp(u.q, up.q, sizeof u.q) && !std::memcmp(s.q, sp.q, sizeof s.q), "code bytes");
        for (int j = 0; j < 32; ++j) {
            const int a = (uint8_t)((uint32_t)u.q[j/4] >> (8*(j%4)));
            const int b = (int8_t)((uint32_t)s.q[j/4] >> (8*(j%4)));
            check(a <= 63 && b == a-32, "signed offset");
            ++codes;
        }
        for (int j = 0; j < 4; ++j) {
            float a[8], b[8];
            deq8<kQ6_K>(original, i, j, nullptr, a);
            deq8<kQ6Packed140>(packed, first+i, j, nullptr, b);
            check(!std::memcmp(a, b, sizeof a) && !std::memcmp(a, ref + 32*i + 8*j, sizeof a), "prompt FP32");
        }
    }
}

template<int Type, int NC, int R, bool Hold, bool Eight>
static std::vector<uint32_t> run(const uint8_t* weights, MvJob job) {
    Jobs table{};
    job.w = weights;
    job.type = Type;
    table.j[0] = job;
    operands.clear();
    constexpr int stride = Eight ? 4 : (R ? R : 1);
    for (blockIdx.x = 0; blockIdx.x * stride * kWarps < job.n; ++blockIdx.x)
        for (threadIdx.x = 0; threadIdx.x < kThreads; ++threadIdx.x) {
            if constexpr (Eight) mv_q6k_lpr8_kernel<NC, Type>(table);
            else if constexpr (R == 0) mv_kernel<Type, NC>(table);
            else mv_rows_kernel<Type, NC, R, false, Hold>(table);
        }
    check(operands.size() == (size_t)job.n * job.ncol * (Eight ? 8 : 32), "active lanes");
    return operands;
}

template<int NC, int R, bool Hold, bool Eight = false>
static void verify(const uint8_t* a, const uint8_t* b, MvJob job) {
    const auto original = run<kQ6_K, NC, R, Hold, Eight>(a, job);
    const auto trial = run<kQ6Packed140, NC, R, Hold, Eight>(b, job);
    check(original == trial, "decode accumulator");
    ++cases;
    rows += job.n * job.ncol;
    lane_values += trial.size();
}

template<int NC>
static void columns(const uint8_t* a, const uint8_t* b, MvJob job) {
    job.ncol = NC;
    if constexpr (NC == 1 || NC >= 4) verify<NC,0,false>(a,b,job);
    if constexpr (NC <= 8 && NC != 5) {
        verify<NC,2,true>(a,b,job);
        verify<NC,4,(NC == 8)>(a,b,job);
    }
    if constexpr (NC <= 6 && NC != 5) {
        verify<NC,1,true>(a,b,job);
        verify<NC,2,false>(a,b,job);
        if (job.k % 1024) verify<NC,1,true,true>(a,b,job);
        if constexpr (NC == 6) {
            job.ncol = 5;
            verify<NC,2,true>(a,b,job);
            if (job.k % 1024) verify<NC,1,true,true>(a,b,job);
        }
    }
}

#ifndef TEST_ROW162
static void matrix(int k, int offset) {
    constexpr int n = 33;  // tails for groups of 8, 16 and 32 rows
    const size_t stride = k / 256 * 210;
    std::vector<uint8_t> src(n * stride + 4), dst(n * stride + 4);
    uint8_t* a = src.data(), *b = dst.data() + offset;
    check(((uintptr_t)b & 3) == (unsigned)offset, "destination alignment");
    for (size_t p = 0; p < n * stride; p += 210) {
        for (int i = 0; i < 208; ++i) a[p+i] = (uint8_t)next_word();
        const uint16_t fixed[] = {0,0x8000,1,0x8001,0x03ff,0x7bff,0xfbff,0x3c00};
        const uint16_t d = p/210 < 8 ? fixed[p/210] : (uint16_t)(next_word() & 0xfbff);
        std::memcpy(a+p+208,&d,2);
    }
    std::memcpy(b,a,n*stride);
    pack_q6_140(b,n*stride,(uintptr_t)b);
    for (size_t p = 0; p < n*stride; p += 210) compare_block(a+p,b+p);
    std::vector<int4> act(k);
    std::vector<float> scale(k/2), out(n*16);
    for (auto& v : act) v = {(int)next_word(),(int)next_word(),(int)next_word(),(int)next_word()};
    for (float& v : scale) v = (float)(1+(next_word() % 256)) * 0x1p-10f;
    MvJob job{};
    job.k = k; job.n = n; job.ld = stride; job.y = out.data(); job.ycs = n;
    job.xq = reinterpret_cast<const int8_t*>(act.data()); job.xd = scale.data();
    columns<1>(a,b,job); columns<2>(a,b,job); columns<3>(a,b,job); columns<4>(a,b,job);
    columns<5>(a,b,job); columns<6>(a,b,job); columns<8>(a,b,job); columns<16>(a,b,job);
}

int main() {
    basis();
    for (int k : {256,512,768,1280,2304,4096,5120,8192})
        for (int offset : {0,2}) matrix(k, offset);
    std::printf("PASS  %zu basis bits, %zu block inverses, %zu signed/unsigned codes and prompt values, "
                "%zu decode cases, %zu row-column pairs, %zu matching pre-shuffle lane sums\n",
                protected_bits, blocks, codes, cases, rows, lane_values);
}
#endif
