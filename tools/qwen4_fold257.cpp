// Run the actual scalar helpers as lockstep vectors of 64 CPU floats.
// Only lanes 0 and 32 write gate/up pairs in the selected Strata kernel.
#include "gfx906_wave.hpp"

#define __shfl_xor_sync shuffle
#define __builtin_amdgcn_ds_swizzle swizzle
#define __builtin_amdgcn_mov_dpp dpp
#define __float_as_int(x) (x)
#define __int_as_float(x) (x)
#include "fold257.inc"

static unsigned checks, writes;
template<int K> static void verify(Wave& v) {
    const Wave out = add257<K>(v);
    for (int base : {0, 32}) for (int j = base; j < base + K; ++j) {
        if (!same(out.x[j], v.x[j] + v.x[j + K])) std::exit(2);
        ++checks;
    }
    v = out;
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
