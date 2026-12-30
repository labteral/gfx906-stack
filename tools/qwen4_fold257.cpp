// Run the actual scalar helpers as lockstep vectors of 64 CPU floats.
// Only lanes 0 and 32 write gate/up pairs in the selected Strata kernel.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <initializer_list>

struct Wave { float x[64]; };
static Wave operator+(const Wave& a, const Wave& b) {
    Wave r;
    for (int i = 0; i < 64; ++i) r.x[i] = a.x[i] + b.x[i];
    return r;
}
static void operator+=(Wave& a, const Wave& b) { a = a + b; }
static Wave shuffle(unsigned mask, const Wave& a, int bit) {
    if (mask != 0xffffffffu || bit < 1 || bit > 16) std::abort();
    Wave r;
    for (int i = 0; i < 64; ++i) r.x[i] = a.x[i ^ bit];
    return r;
}
static Wave swizzle(const Wave& a, unsigned op) {
    if (op & ~32767u) std::abort();
    Wave r;
    const int keep = op & 31, set = (op >> 5) & 31, flip = (op >> 10) & 31;
    for (int i = 0; i < 64; ++i) r.x[i] = a.x[(i & 32) + (((i & keep) | set) ^ flip)];
    return r;
}
static Wave dpp(const Wave& a, int op, int rows, int banks, bool zero) {
    if (rows != 15 || banks != 15 || !zero) std::abort();
    Wave r{};
    for (int i = 0; i < 64; ++i) {
        const int row = i & ~15, n = i & 15, offset = op & 15;
        if (op < 256) r.x[i] = a.x[(i & ~3) + ((op >> (2 * (i & 3))) & 3)];
        else if ((op & ~15) == 0x120 && offset) r.x[i] = a.x[row + ((n + 16 - offset) & 15)];
        else if ((op & ~15) == 0x100 && offset) {
            if (n + offset < 16) r.x[i] = a.x[i + offset];
        } else std::abort();
    }
    return r;
}

#define __shfl_xor_sync shuffle
#define __builtin_amdgcn_ds_swizzle swizzle
#define __builtin_amdgcn_mov_dpp dpp
#define __float_as_int(x) (x)
#define __int_as_float(x) (x)
#include "fold257.inc"

static bool same(float a, float b) { return std::memcmp(&a, &b, sizeof(a)) == 0; }
static unsigned checks, writes;
template<int K> static void verify(Wave& v) {
    const Wave out = add257<K>(v);
    for (int base : {0, 32}) for (int j = base; j < base + K; ++j) {
        if (!same(out.x[j], v.x[j] + v.x[j + K])) std::exit(2);
        ++checks;
    }
    v = out;
}

static uint32_t state = 0x54651u;
static float sample(int run, int i) {
    if (run < 64) return run == i ? 1.f : -0.f; // every source, including the other half
    if (run == 64) return -0.f;
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    // Include cancellation and differing exponents. Keep every intermediate finite.
    return std::ldexp(float(int(state & 0x7fff) - 16384), int(state >> 25) - 86);
}
template<int N> static void test() {
    for (int run = 0; run < 1024; ++run) {
        Wave a[N], b[N], expected[N][2];
        for (int j = 0; j < N; ++j) {
            for (int i = 0; i < 64; ++i) {
                a[j].x[i] = sample(run, i);
                b[j].x[i] = sample(run, 63 - i);
            }
            expected[j][0] = warp_sum(a[j]);
            expected[j][1] = warp_sum(b[j]);
            for (Wave v : {a[j], b[j]}) {
                verify<16>(v);
                verify<8>(v);
                verify<4>(v);
                verify<2>(v);
                verify<1>(v);
            }
        }
        fold257(a, b);
        for (int j = 0; j < N; ++j) for (int lane : {0, 32}) {
            if (!same(a[j].x[lane], expected[j][0].x[lane]) ||
                !same(b[j].x[lane], expected[j][1].x[lane])) std::exit(3);
            writes += 2;
        }
    }
}

int main() {
    test<1>(); test<2>(); test<3>(); test<4>();
    if (writes != 40960 || checks != 31 * writes) return 4;
    std::printf("PASS  fold257 CPU wave64, %u live intermediate sums, %u gate/up outputs\n", checks, writes);
}
