// Replay the Q4_K down writer, including a partial pair and displaced destinations.
#include "gfx906_wave.hpp"
#include <algorithm>
#include <array>
using std::size_t;
static int tid;
static float operator*(const Wave& v, float scale) { return v.x[tid] * scale; }
struct Layout { size_t n_embd; };

#define __shfl_xor_sync shuffle
#define __builtin_amdgcn_ds_swizzle swizzle
#define __builtin_amdgcn_mov_dpp dpp
#define __float_as_int(x) (x)
#define __int_as_float(x) (x)
#include "fold278.inc"

static unsigned sums, outputs, guards;

template<int Bit> static void step(Wave& in) {
    const Wave out = add278<Bit>(in);
    for (int base : {0, 32}) for (int j = base; j < base+Bit; ++j) {
        if (!same(out.x[j], in.x[j] + in.x[j+Bit])) std::exit(2);
        ++sums;
    }
    in = out;
}

template<int N> static void replay() {
    const int dst[] = {2, 5, 0, 3, 1, 4};
    for (int run = 0; run < 1024; ++run) {
        Wave a[N], b[N];
        for (int j = 0; j < N; ++j) {
            for (int i = 0; i < 64; ++i) {
                a[j].x[i] = sample(run, i);
                b[j].x[i] = sample(run, 63-i);
            }
            for (Wave v : {a[j], b[j]}) {
                step<16>(v); step<8>(v); step<4>(v); step<2>(v); step<1>(v);
            }
        }
        // Every lane is exercised on the one-hot cases. For the longer random
        // tests only the two writers matter, with both full and partial pairs.
        for (tid = 0; tid < 64; tid += run < 65 ? 1 : 32) {
            const int r0 = 1 + (tid >> 5), r1 = r0 + 8;
            for (const bool two : {false, true}) {
                const Layout layout{two ? 16u : 8u};
                std::array<float, 112> ref, trial;
                constexpr float marker = 0x1.345p+100f;
                ref.fill(marker);
                trial.fill(marker);
                const int c0 = 1 + (run & 1);
                original(a, b, ref.data(), layout, dst, c0, r0, r1, two, tid & 31);
                candidate(a, b, trial.data(), layout, dst, c0, r0, r1, two, tid & 31);
                unsigned changed = 0;
                for (size_t i = 0; i < ref.size(); ++i) {
                    if (!same(ref[i], trial[i])) std::exit(3);
                    if (ref[i] == marker) ++guards;
                    else ++changed;
                }
                if (changed != unsigned((tid % 32 == 0) * (1 + two) * N)) std::exit(4);
                outputs += changed;
            }
        }
    }
}

int main() {
    replay<1>(); replay<2>(); replay<3>(); replay<4>();
    if (sums != 1269760 || outputs != 61440 || !guards) return 5;
    std::printf("PASS  fold278 %u partials, %u FP32 outputs, %u guards\n", sums, outputs, guards);
}
