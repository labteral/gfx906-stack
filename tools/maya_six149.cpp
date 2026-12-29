// Built by maya_six149.py from the original and patched GGUF source slices.
// Simulate each 128-thread block serially, with thread zero publishing first.
// Check the control flow at the barrier, not concurrent execution or PCIe.
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <vector>

static void check(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "six149: %s\n", message);
        std::exit(1);
    }
}

#define __device__
#define __forceinline__ inline
#define __global__
#define __launch_bounds__(n)
#define __shared__ static
static int fmas, adds;
static float __fmaf_rn(float a, float b, float c) { ++fmas; return std::fma(a, b, c); }
static float __fadd_rn(float a, float b) { ++adds; return a + b; }
#include "common.inc"

struct dim3 {
    unsigned x, y;
    dim3(unsigned x = 1, unsigned y = 1) : x(x), y(y) {}
};
static dim3 blockIdx, threadIdx;
static int phase;
static void pdl_wait() { check(phase++ == 0, "pdl_wait"); }
static void pdl_trigger() { check(phase++ == 1, "pdl_trigger"); }
static void __syncthreads() { check(phase++ == 2, "flag barrier"); }
struct Request : CombArgs { int T; };
using Kernel = void (*)(CombArgs);
static Kernel selected;
static CombArgs args;
static dim3 grid;
static void pdl_launch(Kernel kernel, dim3 g, unsigned block, size_t smem, int stream, CombArgs c) {
    check(!selected && block == 128 && !smem && stream == 149, "launch parameters");
    grid = g;
    args = c;
    selected = kernel;
}
#include "kernels.inc"

static void dispatch(void (*launch)(const Request&, bool), Kernel expected, const Request& a, bool token) {
    selected = nullptr;
    launch(a, token);
    check(selected == expected && grid.x == unsigned(a.n_embd + 127) / 128 && grid.y == unsigned(a.T),
          "kernel selection/grid");
    check(args.cpu_stride == (token || !a.cpu_stride ? size_t(a.n_embd) : a.cpu_stride) &&
          args.out_stride == (token ? size_t(a.n_embd) : a.out_stride), "row stride");
}

static void execute() {
    for (blockIdx.y = 0; blockIdx.y < grid.y; ++blockIdx.y)
        for (blockIdx.x = 0; blockIdx.x < grid.x; ++blockIdx.x)
            for (threadIdx.x = 0; threadIdx.x < 128; ++threadIdx.x) {
                phase = fmas = adds = 0;
                selected(args);
                check(phase == 3, "missing barrier");
                const bool live = blockIdx.x * 128 + threadIdx.x < unsigned(args.n_embd);
                const bool subtotal = args.cpu_flag && args.cpu_flag[blockIdx.y];
                check(fmas == (live ? args.k : 0) && adds == (live ? 1 + subtotal : 0), "arithmetic count");
            }
}

static std::mt19937 rng(149);
static float sample() { return (int(rng() % 65535) - 32767) * 0x1p-14f; }
static uint32_t bits(float x) { return std::bit_cast<uint32_t>(x); }
static int hits, fallbacks, values, controls, witnesses;

// mode 0 exercises the full layout. Compact negative controls include absent
// flags, all-zero flags, default CPU stride, null shared and per-pick masks.
static void test(int window, int k, int base, int mode, bool masked) {
    const bool token = window == 0;
    const int d = mode ? 192 : 5120, rows = token ? 1 : window;
    const int os = token ? d : d + 19, cs = token || mode == 3 ? d : 8192, ps = d + 7;
    const float poison = std::numeric_limits<float>::quiet_NaN();
    std::vector<unsigned long long> plan(rows * 8, 149);  // padding deliberately non-null
    std::vector<int> flag(rows), pm(rows);
    std::vector<float> w(rows * 8, poison), part(rows * 8 * d, poison), picks(rows * 8 * ps, poison);
    std::vector<float> cpu(rows * cs, poison), sh(rows * d), ref(rows * os + 128, poison), got = ref;
    for (int t = 0; t < rows; ++t) {
        const int mask = base + t;
        flag[t] = mode == 0 ? (mask % 3 != 2 && mask != 63) : mode == 3;
        pm[t] = masked && mode != 2 ? 0x55 : 0;
        for (int r = 0; r < d; ++r) {
            if (flag[t]) cpu[t * cs + r] = sample();
            sh[t * d + r] = sample();
        }
        for (int i = 0; i < k; ++i) {
            const int e = 8 * t + i;
            plan[e] = (mask >> i) & 1;
            w[e] = sample();
            for (int r = 0; r < d; ++r) {
                if (plan[e]) part[e * d + r] = sample();
                else if (pm[t] & (1 << i)) picks[e * ps + r] = sample();
            }
        }
        // Cancellation, a fused residual lost by separate multiply/add, and
        // a case where moving the shared term before the CPU subtotal loses 1.
        if (!mode && mask == 63) {
            for (int i = 0; i < 6; ++i) {
                const int e = 8 * t + i;
                w[e] = i == 1 ? 0x1.000002p0f : 1;
                part[e * d] = i == 0 ? 0x1p24f : i == 2 ? 1 : i == 3 ? -0x1p24f : 0;
                part[e * d + 1] = i == 0 ? -1 : i == 1 ? 0x1.fffffcp-1f : 0;
            }
            sh[t * d] = sh[t * d + 1] = 0;
        }
        if (!mode && mask == 1) {
            w[t * 8] = 1;
            part[t * 8 * d + 2] = 0x1p24f;
            cpu[t * cs + 2] = -0x1p24f;
            sh[t * d + 2] = 1;
        }
    }

    Request a{};
    a.k = k;
    a.T = rows;
    a.n_embd = d;
    a.plan_ptr = plan.data();
    a.plan_w = w.data();
    a.part = part.data();
    a.cpu_flag = mode == 1 ? nullptr : flag.data();
    a.cpu_part = mode == 1 || mode == 2 ? nullptr : cpu.data();
    a.cpu_stride = mode == 3 ? 0 : cs;
    a.cpu_pmask = masked ? pm.data() : nullptr;
    a.cpu_picks = masked || mode == 2 ? picks.data() : nullptr;
    a.cpu_pick_stride = ps;
    a.sh_out = mode == 1 || mode == 3 ? nullptr : sh.data();
    a.out_stride = os;
    a.out = ref.data();
    dispatch(other::launch, other::mx_combine_kernel, a, token);
    dispatch(mixed::launch, mixed::mx_combine_kernel, a, token);
    dispatch(control::launch, control::mx_combine_kernel, a, token);
    execute();
    a.out = got.data();
    bool use = k == 6 && !masked;
    dispatch(trial::launch, use ? trial::mx_combine_six149<6> : trial::mx_combine_kernel, a, token);
    execute();
    if (use) ++hits;
    else ++fallbacks;
    for (int j = 0; j < int(got.size()); ++j) {
        if (j >= rows * os || j % os >= d) {
            check(bits(got[j]) == bits(poison) && bits(ref[j]) == bits(poison), "output padding");
            continue;
        }
        if (!std::isfinite(ref[j]) || bits(ref[j]) != bits(got[j])) {
            std::fprintf(stderr, "token=%d k=%d mask=%d mode=%d masked=%d r=%d expected=%08x actual=%08x\n",
                         token, k, base + j/os, mode, masked, j%os, bits(ref[j]), bits(got[j]));
            std::exit(1);
        }
    }
    if (use) values += rows * d;
    else controls += rows * d;
    if (!mode) for (int t = 0; t < rows; ++t) {
        if (base+t == 63) {
            check(bits(got[t*os]) == bits(0.0f) && got[t*os+1] == -0x1p-46f, "plan order or FMA");
            witnesses += 2;
        }
        if (base+t == 1) {
            check(got[t*os+2] == 1, "CPU/shared order");
            ++witnesses;
        }
    }
}

int main() {
    // Both launch sites see all 64 presence masks once at full width.
    for (int m = 0; m < 64; ++m) test(0, 6, m, 0, false);
    int start = 0;
    for (int rows : {1, 2, 3, 4, 5, 6, 7, 8, 12, 16}) {
        test(rows, 6, start, 0, false);
        start += rows;
    }
    for (int window : {0, 3})
        for (int k = 1; k <= 8; ++k)
            for (bool masked : {false, true})
                for (int mode = 1; mode <= 3; ++mode) test(window, k, 0xaa, mode, masked);
    check(start == 64 && witnesses == 6 && hits == 80 && fallbacks == 90, "case coverage");
    std::printf("PASS CPU FP32 bitwise, six149 launches=%d values=%d fallback launches=%d values=%d "
                "other/mixed dispatches=%d order checks=%d\n", hits, values, fallbacks, controls,
                2 * (hits + fallbacks), witnesses);
}
