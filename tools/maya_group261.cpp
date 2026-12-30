// Run the three extracted HIP bodies one block at a time. Each software lane
// suspends at a collective. Resolve it from the actual arguments of all lanes.
#include <algorithm>
#include <array>
#include <bit>
#include <coroutine>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <utility>
#include <vector>

using U64 = unsigned long long;
struct { int x; } threadIdx, blockDim;

static void check(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "group261: %s\n", message);
        std::exit(2);
    }
}

enum Op { Barrier, Vote, Read };
struct Request { Op op; unsigned value = 0; int lane = 0; };

struct Lane {
    struct promise_type {
        Request request{};
        U64 result = 0;
        Lane get_return_object() { return Lane{std::coroutine_handle<promise_type>::from_promise(*this)}; }
        std::suspend_always initial_suspend() noexcept { return {}; }
        std::suspend_always final_suspend() noexcept { return {}; }
        void unhandled_exception() { std::abort(); }
        void return_void() {}
        struct Reply : std::suspend_always {
            promise_type* caller;
            U64 await_resume() const { return caller->result; }
        };
        Reply yield_value(Request r) { request = r; return Reply{{}, this}; }
    };
    using Handle = std::coroutine_handle<promise_type>;
    Handle h;
    explicit Lane(Handle p) : h(p) {}
    Lane(Lane&& l) noexcept : h(std::exchange(l.h, {})) {}
    ~Lane() { if (h) h.destroy(); }
};

unsigned prefix(unsigned bits, int lane, unsigned init) {
    U64 mask = (1ull << std::clamp(lane, 0, 32)) - 1;
    return init + std::popcount(bits & mask);
}

#define __shared__ static
#define MAYA_GRID_CONSTANT
#define __launch_bounds__(...)
#define __syncthreads() (co_yield Request{Barrier})
#define __ballot(x) (co_yield Request{Vote, unsigned(bool(x))})
#define __builtin_amdgcn_readlane(x,i) (co_yield Request{Read, (x), (i)})
#define __builtin_amdgcn_mbcnt_lo(mask,init) prefix(mask, threadIdx.x, init)
#define __builtin_amdgcn_mbcnt_hi(mask,init) prefix(mask, threadIdx.x - 32, init)
#define __HIP_DEVICE_COMPILE__ 1
#define __gfx906__ 1
#define MAYA_HIP_ARCHS "gfx906"
#include "group261.inc"

static void run(Lane (*kernel)(gf::MoeWin), gf::MoeWin w, int n, bool reverse) {
    blockDim.x = n;
    std::vector<Lane> lanes;
    lanes.reserve(n);
    for (int i = 0; i < n; ++i) lanes.emplace_back(kernel(w));
    int calls = 0;
    for (;;) {
        int done = 0;
        for (int j = 0; j < n; ++j) {
            threadIdx.x = reverse ? n-1-j : j;
            auto h = lanes[threadIdx.x].h;
            h.resume();
            done += h.done();
        }
        if (done == n) break;
        check(!done && ++calls <= 1+3*64, "divergent lanes or stalled grouping");
        Request r = lanes[0].h.promise().request;
        U64 result = 0;
        for (int i = 0; i < n; ++i) {
            Request q = lanes[i].h.promise().request;
            check(q.op == r.op && q.lane == r.lane, "nonuniform collective");
            if (r.op != Barrier) check(n == 64 && q.lane >= 0 && q.lane < n, "bad wave index");
            if (r.op == Vote) result |= U64(q.value) << i;
            if (r.op == Read && i == q.lane) result = q.value;
        }
        for (auto& lane : lanes) lane.h.promise().result = result;
    }
    const int expected = n == 64 ? 1 + 3 * *w.n_groups : n == 32 ? 1 : 2;
    check(calls == expected, "collective count");
}

struct Result {
    std::array<U64,65> ptr;
    std::array<int,66> start;
    std::array<int,65> ent;
    int groups = -1;
    Result() { ptr.fill(0xfacefeed); start.fill(-2); ent.fill(-3); }
    bool operator==(const Result&) const = default;
    gf::MoeWin view(int t, int k, const U64* plan) {
        gf::MoeWin w;
        w.T = t; w.k = k; w.plan_ptr = plan;
        w.grp_ptr = ptr.data(); w.grp_start = start.data();
        w.grp_ent = ent.data(); w.n_groups = &groups;
        return w;
    }
};

struct Shape {
    struct { int seqs = 1; } o;
    struct { int nrow = 0; bool par = false; } wp;
    struct { int n_exp = 384; bool mtp = false; } l;
    struct { int nl = 40; } g;
    struct { int fmt = gg::kFmtMXFP4; } lay;
    std::vector<int> devs{0}, rank131{1};
    int nm = 1, D = 5120, FF = 2304;
    bool lead = true, cache123 = true, ln_win = true;
    bool eligible(int mode261, gf::MoeWin mw) const {
        const int T = mw.T;
#include "eligible261.inc"
        return eligible261;
    }
};

static void guards() {
    check(select261("1", nullptr) == 1 && select261("0","1") == 2 &&
          select261("1","0") == 1 && select261(nullptr,"1") == 2, "valid mode");
    for (const char* x : {"", "11", "true", "1 ", " 1", "-1"}) {
        check(!select261(x, "1") && !select261("1", x), "malformed mode");
    }
    check(!select261(nullptr,nullptr) && !select261("0","0") && !select261("1","1"), "fallback mode");
    Result out;
    U64 p = 0;
    auto w = out.view(2, 6, &p);
    for (int m : {1,2}) {
        for (int t = 0; t <= 16; ++t) {
            w.T = t;
            check(Shape{}.eligible(m,w) == (t >= 2 && t <= 8), "window bounds");
        }
        w.T = 8;
        check(!Shape{}.eligible(0,w), "control route");
#define FALLBACK(expr) do { Shape s; auto a = w; expr; check(!s.eligible(m,a), #expr); } while (0)
        FALLBACK(s.o.seqs=2); FALLBACK(s.wp.nrow=1); FALLBACK(s.wp.par=true); FALLBACK(s.l.mtp=true);
        FALLBACK(s.lead=false); FALLBACK(s.nm=2); FALLBACK(s.devs.clear()); FALLBACK(s.cache123=false);
        FALLBACK(s.rank131.clear()); FALLBACK(s.ln_win=false); FALLBACK(s.g.nl=39); FALLBACK(s.D=4096);
        FALLBACK(s.FF=1024); FALLBACK(s.l.n_exp=256); FALLBACK(a.k=8); FALLBACK(s.lay.fmt=-1);
        FALLBACK(a.plan_ptr=nullptr); FALLBACK(a.grp_ptr=nullptr); FALLBACK(a.grp_start=nullptr);
        FALLBACK(a.grp_ent=nullptr); FALLBACK(a.n_groups=nullptr);
#undef FALLBACK
    }
}

// Independent, stable reference. Padding has real, non-zero poison values.
static Result reference(const std::vector<U64>& plan, int k) {
    Result out;
    int used = 0;
    out.groups = 0;
    for (int i = 0; i < int(plan.size()); ++i) {
        if (i%8 >= k || !plan[i]) continue;
        auto end = out.ptr.begin() + out.groups;
        if (std::find(out.ptr.begin(), end, plan[i]) != end) continue;
        out.ptr[out.groups] = plan[i];
        out.start[out.groups++] = used;
        for (int j = i; j < int(plan.size()); ++j)
            if (j%8 < k && plan[j] == plan[i]) out.ent[used++] = j;
    }
    out.start[out.groups] = used;
    return out;
}

int main(int argc, char**) {
    static_assert(gf::kWinEnt == 128);
    guards();
    std::mt19937_64 rnd(0x906261);
    unsigned windows = 0, groups = 0, entries = 0;
    auto compare = [&](const std::vector<U64>& plan, int k, bool rev) {
        int t = int(plan.size()) / 8;
        const auto want = reference(plan,k);
        Result serial, parallel, wave;
        run(gf::moe_win_group_kernel, serial.view(t,k,plan.data()), 32, rev);
        run(gf::moe_win_group_par_kernel, parallel.view(t,k,plan.data()), gf::kWinEnt, rev);
        run(group261_kernel, wave.view(t,k,plan.data()), 64, rev);
        check(serial == want, "serial tables");
        check(parallel == want, "parallel tables");
        check(wave == want, "wave tables");
        ++windows;
        groups += want.groups;
        entries += want.start[want.groups];
    };
    if (argc == 2) {
        for (int t; (t = std::getchar()) != EOF;) {
            check(2 <= t && t <= 8, "invalid replay window");
            std::vector<U64> plan(8*t, ~0ull);
            for (int j = 0; j < t*6; ++j) {
                int id = std::getchar();
                check(0 <= id && id <= 6*t, "truncated replay or bad ordinal");
                plan[8*(j/6)+j%6] = id ? (U64(id)<<32) | 0x1000 : 0;
            }
            compare(plan, 6, windows & 1);
        }
        check(!std::ferror(stdin) && windows, "unreadable replay");
        std::printf("%u %u %u\n", windows, groups, entries);
        return 0;
    }
    for (int t = 2; t <= 8; ++t) {
        for (int trial = 0; trial < 1536; ++trial) {
            const int k = trial < 1280 ? 6 : 8;  // stress the primitive up to lane 63
            std::vector<U64> plan(t*8);
            for (int e = 0; e < t*8; ++e) {
                U64 p = rnd();
                if (e%8 < k) {
                    switch (trial % 12) {
                    case 0: p = 0; break;
                    case 1: p = ~0ull; break;
                    case 2: p = (U64(e+1)<<32) | 2; break;
                    case 3: p = (U64(e%2)<<63) | (e/2+1); break;
                    case 4: p = (e == trial/12 % (t*8)) ? 1 : 0; break;
                    case 5: p = e%4 + 1; break;
                    case 6: p = 1ull << (e%64); break;
                    case 7: p = rnd()%7 << 32; break;
                    case 8: p = rnd()%33; break;
                    case 9: p = (e == 0 || e == t*8-3) ? ~0ull : 0; break;
                    case 10: p = (rnd()%3) ? 0 : (1ull<<63) | (rnd()%6); break;
                    }
                }
                plan[e] = p;
            }
            compare(plan, k, (trial/12) & 1);
        }
    }
    std::printf("PASS  group261 CPU serial, parallel, wave64: %u windows, %u groups, %u entries\n",
                windows, groups, entries);
}
