// CPU regression for the extracted Strata 0012 source and the optional packed reader.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define __global__
#define __device__
#define __forceinline__ inline
#define __launch_bounds__(x)
using int4 = int __attribute__((ext_vector_type(4)));
using uint2 = unsigned __attribute__((ext_vector_type(2)));
#include "qwen4_q6.hpp"

static void check(bool valid, const char* message) {
    if (!valid) { std::fprintf(stderr, "%s\n", message); std::exit(1); }
}

static float __low2float(unsigned ds) {
    return float(__builtin_bit_cast(_Float16, static_cast<unsigned short>(ds)));
}

static int STRATA_DP4A(unsigned a, unsigned b, int c) {
    for (int s = 0; s < 32; s += 8)
        c += int(int8_t(a >> s)) * int(int8_t(b >> s));
    return c;
}

static struct { int x; } blockIdx, threadIdx;
static int op;
static float sends[16][8 * 4 * 4 * 4];
// Only lane 0 stores. Visit g=15..0 so each contributing partner has
// already sent its value. After stage off only lanes g < off contribute.
static float __shfl_xor(float value, int off, int width) {
    const int g = threadIdx.x % 16;
    check(width == 16 && off == (8 >> (op % 4)) && op < 8 * 4 * 4 * 4, "unexpected butterfly");
    const int slot = op++;
    sends[g][slot] = value;
    return g < off ? sends[g ^ off][slot] : 0.0f;
}

static std::vector<unsigned char> writes;
static float& output(float* y, std::size_t i) {
    check(i < writes.size() && ++writes[i] == 1, "output index or duplicate store");
    return y[i];
}

#include "control.inc"
#include "packed.inc"

// Direct scalar decoder in logical input order, independent of lane packing.
static int weight(const Q6KBlock& w, int i) {
    const int half = i / 128, q = (i / 32) % 4, j = i % 32;
    const int lo = (w.ql[64*half + 32*(q%2) + j] >> (4*(q/2))) & 15;
    const int hi = (w.qh[32*half + j] >> (2*q)) & 3;
    return lo + 16*hi - 32;
}

// Recreate the 64 original accumulators, including the two separate
// four-byte dots and the exact six-stage sum for the writer.
static float reference(const Q6KBlock* w, const Q81Block* x) {
    float a[64] = {};
    for (int b = 0; b < 8; ++b) {
        for (int j = 0; j < 32; ++j) {
            float sum = 0;
            for (int offset : {0, 64}) {
                const int i = 128*(j/16) + 4*(j%16) + offset;
                const auto& q = x[8*b + i/32];
                int dot = 0;
                for (int k = 0; k < 4; ++k)
                    dot += weight(w[b], i+k) * int(q.qs[i%32 + k]);
                sum += __low2float(q.ds) * (dot * w[b].scales[i/16]);
            }
            a[32*(b%2) + j] += float(w[b].d) * sum;
        }
    }
    for (int off = 32; off; off /= 2)
        for (int i = 0; i < off; ++i) a[i] += a[i+off];
    return a[0];
}

// Invert the permutation by destination byte, including raw half bits.
static void roundtrip(const Q6KBlock* w, const Q6Row& p) {
    for (int b = 0; b < 8; ++b) {
        Q6KBlock out;
        std::memcpy(out.ql, p.low + b*8, sizeof out.ql);
        std::memcpy(&out.d, &p.d[b], sizeof out.d);
        for (int j = 0; j < 16; ++j)
            out.scales[j] = int8_t(p.scales[8*b + 4*(j/8) + j%4] >> ((j & 4) ? 8 : 0));
        const auto* h = reinterpret_cast<const unsigned char*>(&p.high);
        for (int j = 0; j < 64; ++j) {
            const int pos = 64*b + 32*(j/32) + 8*((j/16)%2) + j%8, s = 2*((j/8)%2);
            out.qh[j] = ((h[pos] >> s) & 0x33) | (((h[pos+16] >> s) & 0x33) << 2);
        }
        check(!std::memcmp(&out, w+b, sizeof out), "row round trip");
    }
}

static void test_bits() {
    Q6KBlock w[8] = {};
    Q6Row p;
    auto* bytes = reinterpret_cast<unsigned char*>(&w);
    for (unsigned i = 0; i < 8*sizeof w; ++i) {
        bytes[i/8] = 1u << (i%8);
        pack_q6(w, p);
        roundtrip(w, p);
        bytes[i/8] = 0;
    }
    for (unsigned i = 0; i < 65536; i += 8) {
        for (unsigned b = 0; b < 8; ++b) {
            const uint16_t bits = i+b;
            std::memcpy(&w[b].d, &bits, 2);
        }
        pack_q6(w, p);
        roundtrip(w, p);
    }
}

template<int T, int RR, class F, class W>
static std::vector<float> run(F kernel, const W* w, const Q81Block* x, int n) {
    std::vector<float> y(T*n);
    writes.assign(T*n, 0);
    for (blockIdx.x = 0; blockIdx.x * (16*RR) < n; ++blockIdx.x)
        for (threadIdx.x = 255; threadIdx.x >= 0; --threadIdx.x) {
            op = 0;
            kernel(w, x, y.data(), 2048, n);
            check(op == 16*T*RR, "shuffle count");
        }
    for (auto count : writes) check(count == 1, "missing output");
    return y;
}

static uint16_t finite_half(unsigned bits) {
    return uint16_t((bits & 0x7c00) == 0x7c00 ? bits ^ 0x0400 : bits);
}

template<int T, int RR> static void compare(int rows, bool repack) {
    std::mt19937 rng(906 + T);
    Q81Block x[T*64];
    for (auto& q : x) {
        q.ds = rng();
        q.ds = (q.ds & 0xffff0000u) | finite_half(q.ds);
        for (auto& v : q.qs) v = int8_t(rng());
    }
    uint64_t hash = 14695981039346656037ull;
    // Stream full-size cases in whole workgroups to bound host storage.
    for (int start = 0; start < rows; start += 512) {
        const int n = std::min(rows-start, 512);
        std::vector<Q6KBlock> w(8*n);
        std::vector<Q6Row> p(repack ? n : 0);
        for (auto& b : w) {
            for (int j = 0; j < 208; j += 4) {
                const uint32_t word = rng();
                std::memcpy(reinterpret_cast<unsigned char*>(&b) + j, &word, 4);
            }
            const uint16_t bits = finite_half(rng());
            std::memcpy(&b.d, &bits, 2);
        }
        if (repack) {
            for (int i = 0; i < n; ++i) {
                pack_q6(w.data()+8*i, p[i]);
                roundtrip(w.data()+8*i, p[i]);
            }
        }
        const auto a = run<T,RR>(control::q6k_wide_kernel<T,RR>, w.data(), x, n);
        std::vector<float> b;
        if (repack) b = run<T,RR>(packed::q6k_wide_kernel<T,RR>, p.data(), x, n);
        for (int i = 0; i < n; ++i) for (int t = 0; t < T; ++t) {
            const float ref = reference(w.data()+8*i, x+64*t);
            const int j = t*n+i;
            check(std::isfinite(ref) && !std::memcmp(&ref, &a[j], 4), "0012 vs scalar");
            if (repack) check(!std::memcmp(&a[j], &b[j], 4), "0012 vs repack");
            hash = (hash ^ __builtin_bit_cast(uint32_t, a[j])) * 1099511628211ull;
        }
    }
    std::printf("%d,%d,%d,%d,%016llx\n", T, RR, rows, T*rows, (unsigned long long)hash);
}

template<int T> static void cases(bool repack) {
    compare<T,1>(65, repack);
    compare<T,2>(T == 4 ? 248320 : 65, repack);
    compare<T,4>(65, repack);
    if constexpr (T < 8) cases<T+1>(repack);
}

int main(int argc, char** argv) {
    static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__);
    const bool repack = argc == 2 && !std::strcmp(argv[1], "--repack");
    check(argc == 1 || repack, "expected --repack or no option");
    if (repack) test_bits();
    std::puts("columns,rr,rows,outputs,fp32_hash");
    cases<1>(repack);
}
