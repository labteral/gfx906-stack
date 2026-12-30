// CPU simulation only. The pinned group kernel loads shared memory before
// lane zero runs. Quantization suspends all lanes at each shuffle and barrier.
#include <algorithm>
#include <bit>
#include <cmath>
#include <coroutine>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <type_traits>
#include <vector>

using std::min;
using Plan = unsigned long long;
using cudaStream_t = int;
struct dim3 {
    unsigned x, y, z;
    dim3(unsigned x=1, unsigned y=1, unsigned z=1) : x(x), y(y), z(z) {}
};
static dim3 blockIdx, threadIdx, blockDim(32);
static void check(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "live152: %s block=(%u,%u,%u) thread=%u\n", message,
                     blockIdx.x, blockIdx.y, blockIdx.z, threadIdx.x);
        std::exit(1);
    }
}

#define __global__
#define __device__
#define __forceinline__ inline
#define __shared__ static
#define MAYA_GRID_CONSTANT
#define __syncthreads() ((void)0)
#include "support.inc"
#undef __syncthreads
static_assert(kWinEnt == 128 && kMaxEnt == 16 && sizeof(iq::Args) == 144);
static_assert(sizeof(MoeWin) == 152 && sizeof(x3::ExpertLayout) == 104 && sizeof(x3::WinArgs) == 4152);
static_assert(offsetof(x3::WinArgs, plan_ptr) == 32 && offsetof(x3::WinArgs, h) == 112 &&
              offsetof(x3::WinArgs, lay) == 152 && offsetof(x3::WinArgs, n_ff) == 4116);

struct Task {
    struct promise_type {
        Task get_return_object() { return {std::coroutine_handle<promise_type>::from_promise(*this)}; }
        std::suspend_never initial_suspend() noexcept { return {}; }
        std::suspend_always final_suspend() noexcept { return {}; }
        void return_void() {}
        void unhandled_exception() { std::abort(); }
    };
    std::coroutine_handle<> h;
};
static uint32_t input[256], snapshot[256];
static int offsets[256], phase;
template<class T> struct Exchange {
    T value;
    int offset;
    bool await_ready() const noexcept { return false; }
    void await_suspend(std::coroutine_handle<>) const noexcept {
        offsets[threadIdx.x] = offset;
        input[threadIdx.x] = std::bit_cast<uint32_t>(value);
    }
    T await_resume() const noexcept { return std::bit_cast<T>(snapshot[threadIdx.x ^ offset]); }
};
#define __shfl_xor_sync(mask, v, o) (co_await Exchange<decltype(v)>{v, o})
#define __syncthreads() (co_await Exchange<int>{0, 0})
#if TEST_WAVE222
static Exchange<int> swizzle222(int value, unsigned ctrl) {
    check(ctrl == 0x101f, "unexpected DS permutation");
    const unsigned i = threadIdx.x & 31;
    const unsigned src = ((i & (ctrl & 31)) | ((ctrl >> 5) & 31)) ^ (ctrl >> 10);
    return {value, int(i ^ src)};
}
static Exchange<int> dpp222(int value, unsigned ctrl, int row, int bank, bool bound) {
    check(row == 15 && bank == 15 && !bound && ctrl <= 255, "unexpected DPP permutation");
    const unsigned i = threadIdx.x & 3;
    return {value, int(i ^ ((ctrl >> (2*i)) & 3))};
}
static Exchange<int> read222(int value, unsigned src) {
    check(src < 64, "read outside wave");
    return {value, int(threadIdx.x ^ src)};
}
constexpr int live_threads = 64;
#else
constexpr int live_threads = 256;
#endif
static void pdl_wait() { check(phase++ == 0, "wait"); }
static void pdl_trigger() { check(phase++ == 1, "trigger"); }
static float __fadd_rn(float a, float b) { return a + b; }
static float __fmul_rn(float a, float b) { return a * b; }
static float __fdiv_rn(float a, float b) { return a / b; }
static unsigned block_threads = 256;

struct Scratch { int8_t* hq; float* hd; };
enum Path { none, q8, generic, live };
static Path path;
static dim3 grid;
static std::function<Task()> invoke;
using Generic = Task (*)(const float*, size_t, int, int8_t*, float*);
using Live = Task (*)(const float*, int8_t*, float*, const Plan*);
template<class F, class... A>
static void pdl_launch(F fn, dim3 g, int threads, size_t smem, int stream, A... args) {
    static_assert(std::is_same_v<F, Generic> || std::is_same_v<F, Live>);
    check(path == none && threads == (std::is_same_v<F, Live> ? live_threads : 256) &&
          !smem && stream == 152, "launch ABI");
    block_threads = threads;
    grid = g;
    path = std::is_same_v<F, Live> ? live : generic;
    invoke = [=] { return fn(args...); };
}
// Q8_1 is an unchanged fallback. Observe dispatch without evaluating its arithmetic.
static void q8_quant(const float*, size_t, int rows, int k, int8_t*, float*, int stream) {
    check(path == none && stream == 152, "Q8_1 dispatch");
    grid = dim3(k/32, rows);
    path = q8;
}
#include "kernels.inc"

using Dispatch = void (*)(const x3::WinArgs&, Scratch*, int);
static int selectors;
static void select_path(Dispatch dispatch, const x3::WinArgs& a, Scratch sc, Path want) {
    path = none;
    dispatch(a, &sc, 152);
    check(path == want, "wrong selector");
    if (want == live) check(grid.x == 9 && grid.y == 6 && grid.z == unsigned(a.T), "live grid");
    else check(grid.x == unsigned(a.n_ff / (want == q8 ? 32 : 256)) && grid.y == unsigned(8*a.T) &&
               grid.z == 1, "fallback grid");
    ++selectors;
}

static void block(bool active) {
    Task lanes[256];
    const unsigned n = block_threads;
    for (unsigned j = 0; j < n; ++j) {
        threadIdx.x = j;
        phase = 0;
        lanes[j] = invoke();
        auto h = lanes[j].h;
        check((h && !h.done()) == active && phase == 2, "nonuniform or wrong early exit");
        if (!active && h) h.destroy();
    }
    if (!active) return;
    // Two exchanges per XOR offset, then two block barriers. XOR offsets
    // below 32 stay in the same logical half-wave on the HIP compatibility path.
    // The single wave transposes four columns, reduces three pairs of values
    // and indices, then reads lane zero from each group of eight.
    constexpr int perm[] = {2,2,4,4,1,1,4,4,2,2};
    for (int step = 0; step < (n == 64 ? 18 : 12); ++step) {
        std::copy_n(input, n, snapshot);
        for (unsigned j = 0; j < n; ++j) {
            threadIdx.x = j;
            const int expected = n == 256 ? 16 >> (step/2) : step < 10 ? perm[step] : int(j) ^ ((step-10)*8);
            check(!lanes[j].h.done() && offsets[j] == expected, "shuffle/barrier sequence");
            lanes[j].h.resume();
        }
    }
    for (unsigned j = 0; j < n; ++j) {
        check(lanes[j].h.done(), "extra suspension");
        lanes[j].h.destroy();
    }
}

static void execute(const bool* needed = nullptr) {
    for (blockIdx.z = 0; blockIdx.z < grid.z; ++blockIdx.z)
        for (blockIdx.y = 0; blockIdx.y < grid.y; ++blockIdx.y)
            for (blockIdx.x = 0; blockIdx.x < grid.x; ++blockIdx.x)
                block(!needed || needed[8*blockIdx.z + blockIdx.y]);
}

constexpr int K = 2304;
struct Window {
    Plan plan[kWinEnt]{}, ptr[kWinEnt]{};
    int start[kWinEnt+1]{}, ent[kWinEnt]{}, count = -1;
    x3::WinArgs a{};
    Window(int t, int down) {
        a.T = t;
        a.k = 6;
        a.n_embd = 5120;
        a.n_ff = K;
        a.lay.fmt = kFmtMXFP4;
        a.lay.gg_type[0] = a.lay.gg_type[1] = iq::kIQ1_S;
        a.lay.gg_type[2] = down;
        a.grp_ptr = ptr;
        a.grp_start = start;
        a.grp_ent = ent;
        a.n_groups = &count;
        a.plan_ptr = plan;
    }
    void group(bool* needed) {
        MoeWin w{};
        w.T = a.T; w.k = a.k; w.plan_ptr = plan;
        w.grp_ptr = ptr; w.grp_start = start; w.grp_ent = ent; w.n_groups = &count;
        for (int j = 31; j >= 0; --j) {
            threadIdx.x = j;
            moe_win_group_kernel(w);
        }
        iq::Args ia{};
        ia.grp_ptr = ptr; ia.grp_start = start; ia.grp_ent = ent; ia.n_groups = &count;
        check(count >= 0 && count <= 6*a.T && start[0] == 0, "group bounds");
        for (int g = 0; g < 6*a.T; ++g) {
            const uint8_t* blob;
            int lo, hi;
            check(iq::group(ia, g, blob, lo, hi) == (g < count), "IQ group predicate");
            if (g >= count) continue;
            check(lo >= 0 && lo < hi && hi <= 6*a.T, "group extent");
            for (int m = lo; m < hi; ++m) {
                int e = ent[m];
                check(e >= 0 && e < 8*a.T && !needed[e] && uintptr_t(blob) == plan[e], "group entry");
                needed[e] = true;
            }
        }
        for (int e = 0; e < 8*a.T; ++e)
            check(needed[e] == ((e&7) < 6 && plan[e] != 0), "group/plan mismatch");
    }
};

static void fallback_checks(bool q8k) {
    Window w(3, iq::kIQ1_S);
    auto check_route = [&](x3::WinArgs a) {
        Path expected = mx_role(a.lay, false) || !q8k || a.n_ff % 256 ? q8 : generic;
        select_path(control::dispatch, a, {}, expected);
        select_path(trial::dispatch, a, {}, expected);
    };
    for (int k = 1; k <= 8; ++k) if (k != 6) {
        auto a = w.a; a.k = k; check_route(a);
    }
    auto a = w.a;
    a.T = 1; check_route(a);
    a.T = 17; check_route(a); // selector only, outer win_experts rejects it
    a = w.a; a.n_embd = 4096; check_route(a);
    a = w.a; a.n_ff = 2048; check_route(a);
    a.n_ff = 2240; check_route(a);
    a = w.a; a.mix.n = 1; check_route(a);
    a = w.a; a.lay.fmt = 0; check_route(a);
    for (int i = 0; i < 3; ++i) for (int type : {0, iq::kIQ4_NL}) {
        a = w.a; a.lay.gg_type[i] = type; check_route(a);
    }
    a = w.a; a.grp_ptr = nullptr; check_route(a);
    a = w.a; a.grp_start = nullptr; check_route(a);
    a = w.a; a.grp_ent = nullptr; check_route(a);
    a = w.a; a.n_groups = nullptr; check_route(a);
    a = w.a; a.plan_ptr = nullptr; check_route(a);
    a = w.a; a.cpu_pmask = w.ent; check_route(a);
    for (int down : {iq::kIQ1_S, iq::kIQ2_XXS}) {
        a = w.a; a.lay.gg_type[2] = down;
        select_path(other::dispatch, a, {}, q8k ? generic : q8);
        select_path(mixed::dispatch, a, {}, q8k ? generic : q8);
        select_path(trial::dispatch, a, {}, q8k ? live : q8);
    }
}

enum Pattern { crossed, full, empty, unique, last };
static int windows, positions, used, skipped, fallback_rows;
static std::mt19937 rng(152);
static void compare(int t, int down, Pattern pattern, int base) {
    Window w(t, down);
    const int rows = 8*t;
    for (int e = 0; e < rows; ++e) {
        int i = e&7, token = e/8;
        int mask = pattern == crossed ? (base+token)%64 : pattern == empty ? 0 :
                   pattern == last ? (token == t-1 ? 32 : 0) : 63;
        // High bits only, deliberately non-null padding, expert groups that
        // change slot across tokens, and a distinct-expert worst case.
        int id = pattern == unique ? e+1 : 1 + (i + 5*token)%6;
        if (i >= 6 || (mask & (1<<i))) w.plan[e] = Plan(id) << 32;
    }
    bool needed[kWinEnt]{};
    w.group(needed);
    const int n = rows*K;
    constexpr uint32_t poison = 0x7fc00152u;
    std::vector<float> h(n), dr(n/32, std::bit_cast<float>(poison)), dt = dr;
    std::vector<int8_t> qr(n, -128), qt = qr;
    for (int i = 0; i < n; ++i) h[i] = (int(rng()%65535)-32767) * 0x1p-10f;
    for (int e = 0; e < rows; ++e) {
        float* p = h.data()+e*K;
        std::fill_n(p, 256, -0.0f);
        p[256+29] = e&1 ? -127 : 127;
        p[256+31] = p[256+32] = p[256+255] = -p[256+29];
        p[256+17] = 2.5f;
    }
    w.a.h = h.data();
    select_path(control::dispatch, w.a, {qr.data(), dr.data()}, generic);
    execute();
    const bool active = t >= 2;
    select_path(trial::dispatch, w.a, {qt.data(), dt.data()}, active ? live : generic);
    execute(active ? needed : nullptr);
    for (int e = 0; e < rows; ++e) {
        bool written = !active || needed[e];
        const int j = e*K;
        check(qr[j] == 0 && dr[j/32] == 0 && qr[j+285] == -127 && qr[j+287] == 127 &&
              qr[j+288] == 127 && qr[j+273] == (e&1 ? 2 : -2), "zero/tie/nearest-even witness");
        for (int i = j; i < j+K; ++i)
            check(qr[i] != -128 && qt[i] == (written ? qr[i] : -128), "int8 value or skipped store");
        for (int i = j/32; i < (j+K)/32; ++i)
            check(std::isfinite(dr[i]) && std::bit_cast<uint32_t>(dt[i]) ==
                  (written ? std::bit_cast<uint32_t>(dr[i]) : poison), "FP32 scale or skipped store");
        if (!active) ++fallback_rows;
        else if (written) ++used;
        else ++skipped;
    }
    if (active) { ++windows; positions += t; }
}

#if TEST_WAVE222
static void check_ties() {
    // Every pair of positions ties for the largest magnitude. The winning
    // signed value gives an exact scale of +/-1. All other inputs are halfway
    // between adjacent integers, so nearbyint is an independent reference.
    Window w(2, iq::kIQ1_S);
    w.plan[0] = 1;
    alignas(16) float x[256], d[8];
    int8_t q[256];
    w.a.h = x;
    select_path(trial::dispatch, w.a, {q, d}, live);
    blockIdx = dim3(0, 0, 0);
    int ties = 0;
    for (int i = 0; i < 256; ++i) {
        for (int j = i+1; j < 256; ++j) {
            for (int t = 0; t < 256; ++t) x[t] = float(t%250) - 124.5f;
            const float scale = (i+j)&1 ? -1.0f : 1.0f;
            x[i] = -127.0f*scale;
            x[j] = 127.0f*scale;
            std::fill_n(q, 256, int8_t(-128));
            std::fill_n(d, 8, 0.0f);
            block(true);
            for (float v : d) check(v == scale, "first signed maximum");
            for (int t = 0; t < 256; ++t)
                check(q[t] == int(std::nearbyint(x[t]*scale)), "nearest-even integer");
            ++ties;
        }
    }
    check(ties == 32640, "tie coverage");
    std::printf("PASS %d opposite-sign ties and %d independent quantized bytes\n", ties, 256*ties);
}
#endif

int main() {
    const char* setting = std::getenv("DS4_IQ_Q8K");
    fallback_checks(!setting || std::atoi(setting) != 0);
    std::printf("PASS DS4_IQ_Q8K=%s dispatches=%d\n", setting ? setting : "unset", selectors);
    if (setting) return 0;
#if TEST_WAVE222
    check_ties();
#endif
    for (int down : {iq::kIQ1_S, iq::kIQ2_XXS}) {
        int base = 0;
        for (int t = 2; t <= kMaxEnt; ++t) {
            compare(t, down, crossed, base);
            base += t;
        }
        for (Pattern pat : {full, empty, unique, last}) compare(16, down, pat, 0);
        compare(1, down, last, 0);
    }
    check(used+skipped == positions*8 && fallback_rows == 16 && windows == 38, "coverage");
    std::printf("PASS windows=%d positions=%d live_rows=%d untouched_rows=%d live_int8=%d "
                "live_fp32_scales=%d one_position_fallback_rows=%d\n",
                windows, positions, used, skipped, used*K, used*(K/32), fallback_rows);
}
