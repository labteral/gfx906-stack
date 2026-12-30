// Test-only scalar definitions for the intrinsics in Maya's IQ1_S row functions.
// Only the operand ranges used here are supported. Fail on saturation or word overflow.
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace emu {
static_assert(std::endian::native == std::endian::little);
template<size_t N> using Bytes = std::array<uint8_t, N>;
using __m128i = Bytes<16>;
using __m256i = Bytes<32>;
using __m128 = std::array<float, 4>;
using __m256 = std::array<float, 8>;
using Lanes = std::array<int32_t, 8>;
inline size_t widenings;
inline int min_pair, max_pair;
inline std::vector<Lanes> lanes;

template<class T, size_t N> auto as(Bytes<N> a) {
    return std::bit_cast<std::array<T, N / sizeof(T)>>(a);
}
template<class T, size_t N, class F> auto make(F f) {
    std::array<T, N / sizeof(T)> r;
    for (size_t i = 0; i < r.size(); ++i) r[i] = static_cast<T>(f(i));
    return std::bit_cast<Bytes<N>>(r);
}
template<class T, size_t N, class F> auto zip(Bytes<N> a, Bytes<N> b, F f) {
    auto x = as<T>(a), y = as<T>(b);
    return make<T, N>([&](int i) { return f(x[i], y[i]); });
}
template<size_t N> auto load(const void* p) {
    Bytes<N> r;
    std::memcpy(r.data(), p, N);
    return r;
}
inline auto _mm_loadu_si128(const void* p) { return load<16>(p); }
inline auto _mm256_loadu_si256(const void* p) { return load<32>(p); }
inline void _mm_storeu_si128(void* p, __m128i a) { std::memcpy(p, a.data(), 16); }
inline void _mm256_store_si256(void* p, __m256i a) { std::memcpy(p, a.data(), 32); }
inline __m256i _mm256_setzero_si256() { return {}; }
inline auto _mm_set1_epi16(int x) { return make<int16_t, 16>([=](int) { return x; }); }
inline auto _mm256_set1_epi16(int x) { return make<int16_t, 32>([=](int) { return x; }); }
inline auto _mm256_set1_epi8(int x) { return make<int8_t, 32>([=](int) { return x; }); }
template<class... T> auto _mm256_setr_epi8(T... a) { return __m256i{uint8_t(a)...}; }
template<class... T> auto _mm256_setr_epi16(T... a) {
    return std::bit_cast<__m256i>(std::array<int16_t, 16>{int16_t(a)...});
}
template<class... T> auto _mm256_setr_epi32(T... a) {
    return std::bit_cast<__m256i>(Lanes{int32_t(a)...});
}
inline auto _mm256_set_epi64x(uint64_t d, uint64_t c, uint64_t b, uint64_t a) {
    return std::bit_cast<__m256i>(std::array{a, b, c, d});
}
inline auto _mm256_broadcastsi128_si256(__m128i a) { return std::bit_cast<__m256i>(std::array{a, a}); }
inline auto _mm256_cvtepu8_epi16(__m128i a) { return make<int16_t, 32>([&](int i) { return a[i]; }); }
inline auto _mm256_shuffle_epi8(__m256i a, __m256i m) {
    return make<uint8_t, 32>([&](int i) { return m[i] & 128 ? 0 : a[(i & 16) + (m[i] & 15)]; });
}
template<size_t N> auto shuffle(Bytes<N> a, int mask) {
    auto x = as<uint32_t>(a);
    return make<uint32_t, N>([&](int i) { return x[(i & 4) + ((mask >> (2 * (i % 4))) & 3)]; });
}
inline auto _mm_shuffle_epi32(__m128i a, int m) { return shuffle(a, m); }
inline auto _mm256_shuffle_epi32(__m256i a, int m) { return shuffle(a, m); }
inline auto unpack(__m128i a, __m128i b, int offset) {
    auto x = as<int16_t>(a), y = as<int16_t>(b);
    return make<int16_t, 16>([&](int i) { return (i % 2 ? y : x)[offset + i / 2]; });
}
inline auto _mm_unpacklo_epi16(__m128i a, __m128i b) { return unpack(a, b, 0); }
inline auto _mm_unpackhi_epi16(__m128i a, __m128i b) { return unpack(a, b, 4); }
inline auto _mm_hadd_epi16(__m128i a, __m128i b) {
    auto x = as<int16_t>(a), y = as<int16_t>(b);
    return make<int16_t, 16>([&](int i) {
        const auto& v = i < 4 ? x : y;
        return v[2 * (i % 4)] + v[2 * (i % 4) + 1];
    });
}
inline auto _mm_and_si128(__m128i a, __m128i b) { return zip<uint32_t>(a, b, [](auto x, auto y) { return x & y; }); }
inline auto _mm_or_si128(__m128i a, __m128i b) { return zip<uint32_t>(a, b, [](auto x, auto y) { return x | y; }); }
inline auto _mm256_and_si256(__m256i a, __m256i b) { return zip<uint32_t>(a, b, [](auto x, auto y) { return x & y; }); }
inline auto _mm256_or_si256(__m256i a, __m256i b) { return zip<uint32_t>(a, b, [](auto x, auto y) { return x | y; }); }
inline auto _mm_srli_epi16(__m128i a, int n) { return make<uint16_t, 16>([&](int i) { return as<uint16_t>(a)[i] >> n; }); }
inline auto _mm256_srli_epi16(__m256i a, int n) { return make<uint16_t, 32>([&](int i) { return as<uint16_t>(a)[i] >> n; }); }
inline auto _mm256_mullo_epi16(__m256i a, __m256i b) {
    return zip<uint16_t>(a, b, [](unsigned x, unsigned y) { return x * y; });
}
inline int sign(int x, int s) { return s < 0 ? -x : s == 0 ? 0 : x; }
inline auto _mm_sign_epi16(__m128i a, __m128i b) { return zip<int16_t>(a, b, sign); }
inline auto _mm256_sign_epi8(__m256i a, __m256i b) { return zip<int8_t>(a, b, sign); }
inline auto _mm_add_epi32(__m128i a, __m128i b) { return zip<uint32_t>(a, b, [](auto x, auto y) { return x + y; }); }
inline auto _mm256_add_epi32(__m256i a, __m256i b) { return zip<uint32_t>(a, b, [](auto x, auto y) { return x + y; }); }
inline auto _mm256_add_epi8(__m256i a, __m256i b) { return zip<uint8_t>(a, b, [](int x, int y) { return x + y; }); }
inline auto _mm256_add_epi16(__m256i a, __m256i b) {
    return zip<int16_t>(a, b, [](int x, int y) {
        int s = x + y;
        if (std::abs(s) > 30720) std::abort();
        min_pair = std::min(min_pair, s);
        max_pair = std::max(max_pair, s);
        return s;
    });
}
template<int limit> inline auto maddubs(__m256i a, __m256i b) {
    static_assert(limit < 32768);
    auto y = as<int8_t>(b);
    return make<int16_t, 32>([&](int i) {
        int j = 2 * i;
        int s = a[j] * y[j] + a[j + 1] * y[j + 1];
        if (std::abs(s) > limit) std::abort();
        return s;
    });
}
#ifdef MAYA_SIGNS263
inline auto _mm256_maddubs_epi16(__m256i a, __m256i b) { return maddubs<2*43*128>(a,b); }
#else
inline auto _mm256_maddubs_epi16(__m256i a, __m256i b) { return maddubs<2*15*128>(a,b); }
#endif
template<size_t N> auto madd(Bytes<N> a, Bytes<N> b) {
    auto x = as<int16_t>(a), y = as<int16_t>(b);
    return make<int32_t, N>([&](int i) {
        int j = 2 * i;
        return x[j] * y[j] + x[j + 1] * y[j + 1];
    });
}
inline auto _mm_madd_epi16(__m128i a, __m128i b) { return madd(a, b); }
inline auto _mm256_madd_epi16(__m256i a, __m256i b) { ++widenings; return madd(a, b); }

inline auto _mm_cvtsi32_si128(int x) { return std::bit_cast<__m128i>(std::array{x, 0, 0, 0}); }
inline int _mm_cvtsi128_si32(__m128i a) { return as<int32_t>(a)[0]; }
inline __m128 _mm_cvtph_ps(__m128i a) {
    __m128 result;
    for (int i = 0; i < 4; ++i) {
        int h = as<uint16_t>(a)[i], e = (h >> 10) & 31;
        if (e == 31) std::abort();  // only finite test inputs
        float v = std::ldexp(float((h & 1023) + (e ? 1024 : 0)), e ? e - 25 : -24);
        result[i] = h & 32768 ? -v : v;
    }
    return result;
}
inline __m256 _mm256_cvtepi32_ps(__m256i a) {
    lanes.push_back(as<int32_t>(a));
    __m256 r;
    for (int i = 0; i < 8; ++i) r[i] = float(lanes.back()[i]);
    return r;
}
inline __m256 _mm256_setzero_ps() { return {}; }
inline __m256 _mm256_set1_ps(float x) { __m256 r; r.fill(x); return r; }
inline __m256 _mm256_fmadd_ps(__m256 a, __m256 b, __m256 c) {
    for (int i = 0; i < 8; ++i) c[i] = std::fma(a[i], b[i], c[i]);
    return c;
}
inline __m128 _mm256_extractf128_ps(__m256 a, int half) {
    return {a[4 * half], a[4 * half + 1], a[4 * half + 2], a[4 * half + 3]};
}
inline auto _mm256_castps256_ps128(__m256 a) { return _mm256_extractf128_ps(a, 0); }
inline __m128 _mm_movehl_ps(__m128 a, __m128 b) { return {b[2], b[3], a[2], a[3]}; }
inline __m128 _mm_movehdup_ps(__m128 a) { return {a[1], a[1], a[3], a[3]}; }
inline __m128 _mm_add_ps(__m128 a, __m128 b) {
    for (int i = 0; i < 4; ++i) a[i] += b[i];
    return a;
}
inline __m128 _mm_add_ss(__m128 a, __m128 b) { a[0] += b[0]; return a; }
inline float _mm_cvtss_f32(__m128 a) { return a[0]; }
}  // namespace emu
