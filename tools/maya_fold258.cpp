// Compare the active Maya epilogues at the store lanes, before activation.
#include "gfx906_wave.hpp"

static unsigned shifts, writes, holes, unchanged;
static Wave update(int old, Wave x, int op, int rows, int banks, bool bound) {
    // Maya only uses this form for quad permutations. Every source is in bounds.
    if (old || bound || op >= 256) std::abort();
    return dpp(x, op, rows, banks, true);
}
static Wave move258(Wave x, int op, int rows, int banks, bool bound) {
    ++shifts;
    return dpp(x, op, rows, banks, bound);
}

#define __builtin_amdgcn_ds_swizzle swizzle
#define __builtin_amdgcn_mov_dpp move258
#define __builtin_amdgcn_update_dpp update
#define __builtin_bit_cast(type, value) (value)
#include "fold258.inc"

#if DS4_TEST_GATE258 == 1
constexpr bool gate_on = true, down_on = false;
#elif DS4_TEST_DOWN258 == 1
constexpr bool gate_on = false, down_on = true;
#else
constexpr bool gate_on = true, down_on = true;
#endif

template<int RW> static void check(Wave input, Wave got, bool live, bool selected) {
    const Wave ref = lanes_sum<RW>(input);
    for (int lane = 0; lane < 64; lane += 32 / RW) {
        if (!same(live ? ref.x[lane] : -99.f, got.x[lane])) std::exit(2);
        if (!live) ++holes;
        else if (selected) ++writes;
        else ++unchanged;
    }
}

template<int T, int NE, int G, int D, bool Persistent, bool GP, bool DP, bool Selected>
static void replay() {
    for (int run = 0; run < 256; ++run) {
        Wave g[NE], u[NE], d[NE], out[NE][3];
        for (int i = 0; i < NE; ++i) for (int lane = 0; lane < 64; ++lane) {
            g[i].x[lane] = sample(run, (lane + i) % 64);
            u[i].x[lane] = sample(run, 63 - lane);
            d[i].x[lane] = sample(run, lane);
        }
        for (int ne = 0; ne <= NE; ++ne) {
            for (auto& row : out) for (auto& v : row) for (float& x : v.x) x = -99.f;
            shifts = 0;
            gate<T, NE, G, Persistent, GP>(g, u, ne, out);
            down<T, NE, D, Persistent, DP>(d, ne, out);
            const unsigned active = Selected ? unsigned(ne) * (4 * gate_on + (D == 2 ? 2 : 1) * down_on) : 0;
            if (active != shifts) std::exit(3);
            for (int i = 0; i < NE; ++i) {
                check<G>(g[i], out[i][0], i < ne, Selected && gate_on);
                check<G>(u[i], out[i][1], i < ne, Selected && gate_on);
                check<D>(d[i], out[i][2], i < ne, Selected && down_on);
            }
        }
    }
}

template<int N> static void shapes() {
    replay<19, N, 1, 4, true, false, true, true>();
    replay<16, N, 2, N == 1 ? 2 : 4, false, true, N != 1, true>();
}
int main() {
    shapes<1>(); shapes<4>(); shapes<5>(); shapes<6>();
    replay<19, 8, 1, 4, true, false, true, false>();
    replay<16, 8, 2, 4, false, true, true, false>();
    replay<19, 4, 1, 2, false, false, false, false>();
    replay<16, 4, 1, 2, false, false, false, false>();
    std::printf("PASS  fold258 CPU wave64 gate=%d down=%d, %u active values, %u fallback values, %u padding checks\n",
                gate_on, down_on, writes, unchanged, holes);
    if (!writes || !unchanged || holes != 634880 || holes != writes + unchanged) return 4;
}
