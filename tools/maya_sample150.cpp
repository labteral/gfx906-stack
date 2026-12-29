// Host fixture for maya_sample150.py. The verifier extracts the real observer
// sites, GGUF dispatch, sum and window wait from the disposable source tree.
// Synthetic inputs and integer stream ticks only. No HIP runtime or timing claims.
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

using cudaStream_t = int;
using cudaEvent_t = int*;
constexpr int cudaSuccess = 0;
static int ticks, created, destroyed, records, reads, fault;
static bool complete;
static unsigned long long fingerprint = 0;
static void work(int cost) {
    ticks += cost;
    fingerprint = fingerprint * 131 + cost;
}
int cudaSetDevice(int id) { assert(id == 3); return 0; }
int cudaEventCreate(cudaEvent_t* e) {
    if (fault == 1 && created == 4) return 1;
    *e = new int(-1);
    ++created;
    return 0;
}
int cudaEventRecord(cudaEvent_t e, int s) {
    assert(!complete && s == 7 && e);
    *e = ticks;
    ++records;
    return fault == 2 && records == 12;
}
int cudaEventElapsedTime(float* t, cudaEvent_t a, cudaEvent_t b) {
    assert(complete && *a >= 0 && *b >= *a);
    *t = float(*b - *a);
    ++reads;
    return fault == 3 && reads == 11;
}
int cudaEventDestroy(cudaEvent_t e) { delete e; ++destroyed; return 0; }

#if DS4_TEST_SAMPLE150 == 1
#include "ds4_sample150.cuh"
#endif
namespace maya::ds4 {
constexpr int kRing = 64;
struct Inputs {
    int k = 2, n_embd = 1, n_ff = 1, T = 1, lay = 0, limit = 0;
    int x_stride = 1, out_stride = 1, cpu_stride = 1, cpu_pick_stride = 1;
    int grp_ptr{}, grp_start{}, grp_ent{}, n_groups{}, xq{}, xd{}, hq{}, hd{};
    float *h{}, *out{}, *part{};
    const float *x{}, *sh_out{}, *plan_w{}, *cpu_part{}, *cpu_picks{};
    const unsigned long long* plan_ptr{};
    const int *cpu_flag{}, *cpu_pmask{};
    const unsigned* wait_ptr{};
    unsigned wait_val{};
};
namespace x3 { using MoeArgs = Inputs; using WinArgs = Inputs; }
namespace graphs { struct Dyn {}; }

namespace gg {
constexpr int kMaxEnt = 16, kFmtMXFP4 = 2;
using MxArgs = Inputs;
using Scratch = Inputs;
Scratch sc;
Scratch* scratch(int) { return &sc; }
bool mx_geometry(const char*, int, int, int) { return true; }
bool mx_role(int, bool) { return false; }
MxArgs mx_args(int, int, int, int) { return {}; }
void check(const char*) {}
void iq_act_quant(const float*, size_t, int, int, int, int, int) { work(1); }
void q8_quant(const float*, size_t, int, int, int, int, int) { std::abort(); }
struct GateUpK {};
struct DownK {};
template<class K> void launch_groups(MxArgs, int, int, int, int) { std::abort(); }
namespace iq {
using Args = Inputs;
void gate_up(const Args&, int, int, int) { work(2); }
void down(const Args&, int, int, int) { work(5); }
}
bool iq_args(int, int, int, int, iq::Args&, const char*, bool) { return true; }

// Run the original sum for a single embedding component per row. The
// readiness flag is already set when the real window wait executes.
#define __device__
#define __forceinline__ inline
#define __global__
#define __launch_bounds__(x)
#define __shared__
float __fmaf_rn(float a, float b, float c) { return std::fma(a, b, c); }
float __fadd_rn(float a, float b) { return a + b; }
void __syncthreads() {}
void __threadfence_system() {}
void pdl_wait() {}
void pdl_trigger() {}
struct dim3 {
    unsigned x, y;
    dim3(unsigned x = 0, unsigned y = 0) : x(x), y(y) {}
} blockIdx, threadIdx;
void pdl_launch(void (*fn)(const unsigned*, unsigned), int grid, int threads, int, int, const unsigned* p, unsigned v) {
    assert(grid == 1 && threads == 32 && *p == v);
    fn(p, v);
    work(7);
}
template<class F, class A> void pdl_launch(F fn, dim3 grid, int threads, int, int, A a) {
    assert(grid.x == 1 && threads == 128);
    for (blockIdx.y = 0; blockIdx.y < grid.y; ++blockIdx.y) fn(a);
    work(8);
}
#include "gg.inc"
}  // namespace gg

struct Layer { int il; bool mtp = false; };
struct Mats { size_t bytes[3] = {17, 16, 1}; };  // 64 bytes after per-matrix rounding
Mats lane_mats(Layer) { return {}; }

struct Fixture {
    struct Plan { unsigned seq[40]{}; bool async = true; } wplan;
    struct { int seqs = 1; } o;
    struct { int nl = 40, n_exp = 384, k_exp = 6; } g;
    struct Lane { bool direct = false; };
    std::vector<Lane> ln_dev{Lane{}};
    std::vector<int> devs{3}, rank131{1};
    bool cache123 = true, ln_win = true, ln_zc_nowait = false, moe_token_path = true;
    bool prof_on = false, layout_probe = false, graphs_on = false, rh_lead = false;
    int helper_id = -1;
    bool part_link() { return false; }
    unsigned next = 0;
    #include "member.inc"

    void forward(int i, int T, bool graphs_step, bool spec_win) {
        complete = false;
        #include "begin.inc"
        for (int il = 0; il < 40; ++il) {
            Layer l{il};
            auto& wp = wplan;
            const int mi = 0, nm = 1, s = 7;
            struct { int id = 3; float *xg, *sh_out, *moe_out; } d{};
            const unsigned sq = wp.seq[il] = ++next;
            unsigned seq = sq + (fault == 4 ? kRing : 0);
            unsigned ns = (i + il) % (T <= 2 ? 6 * T + 1 : 17);
            unsigned assigned = (6 * T - ns) % 19;
            if (fault == 6) assigned = 257;
            if (fault == 7) ns = 17;
            std::vector<int> picks(assigned);
            #include "select.inc"
            work(1);
            #include "attention.inc"
            work(2);
            #include "shared.inc"
            float x[16]{}, part[128]{}, weights[128]{}, cpu[16]{}, sh[16]{}, y[16]{};
            unsigned long long plan[128]{};
            int flags[16]{};
            for (int t = 0; t < T; ++t) {
                plan[8*t] = plan[8*t+1] = 1;
                part[8*t] = float(i + t);
                part[8*t+1] = float(il);
                weights[8*t] = 0.25f;
                weights[8*t+1] = -0.5f;
                flags[t] = t % 2;
                cpu[t] = 0.125f;
                sh[t] = 1.0f;
            }
            Inputs a;
            a.x = x; a.h = d.xg = x; a.out = d.moe_out = y; a.sh_out = d.sh_out = sh;
            a.plan_w = weights; a.plan_ptr = plan; a.cpu_part = cpu; a.cpu_flag = flags;
            a.part = gg::sc.part = part;
            a.T = T; a.wait_ptr = &sq; a.wait_val = sq;
            if (T == 1) {
                auto ma = a;
                gg::moe_gate_up(ma, x, x, s);
                #include "resident.inc"
                #include "publish1.inc"
                work(4);
                #include "fetch1.inc"
                gg::moe_gate_up(ma, x, x, s);
                #include "gate.inc"
                const bool lead = true, zc_nowait = false, rhd = false, late = false;
                work(7);
                if (fault != 5) {
                    #include "wait.inc"
                }
                const bool mx = true;
                if (false) {
                #include "token.inc"
            } else {
                // A third of the assignments reuse an expert for another row.
                const int n_u = static_cast<int>(ns + assigned - assigned/3);
                #include "publish2.inc"
                work(4);
                #include "fetch2.inc"
                work(5);  // grouping
                auto wa = a;
                struct { int fmt = gg::kFmtMXFP4; } lay;
                bool ok_win = false;
                #include "multi.inc"
                assert(ok_win);
            }
            #include "combine.inc"
            work(9);
            #include "post.inc"
            for (int t = 0; t < T; ++t)
                assert(y[t] == (i + t) * 0.25f - il * 0.5f + (t % 2) * 0.125f + 1.0f);
        }
        complete = true;
        #include "collect.inc"
    }

    void run() {
        // An active profiler, multi-device allocation or multi-session step
        // must never advance the eligible counter. Exercise these gates first.
        prof_on = true;
        forward(0, 1, true, false);
        prof_on = false;
        layout_probe = true;
        forward(0, 2, true, true);
        layout_probe = false;
        o.seqs = 2;
        forward(0, 1, true, false);
        o.seqs = 1;
        devs.push_back(4);
        forward(0, 2, true, true);
        devs.pop_back();
        rank131.clear();
        forward(0, 2, true, true);
        rank131.push_back(1);
        g.k_exp = 8;
        forward(0, 1, true, false);
        g.k_exp = 6;
        assert(!records && !created);
        for (int i = 0; i < 640; ++i) {
            if (i % 5 == 0) forward(i, 3, false, false);  // prompt windows
            if (i % 17 == 0) {
                wplan.async = false;
                forward(i, 1, true, false);
                wplan.async = true;
            }
            const int t = i < 320 ? 1 : 2 + i / 8 % 15;
            forward(i, t, t == 1 || i % 3 != 0, t > 1);
        }
        #include "close.inc"
        assert(created == destroyed);
        std::printf("%llu %d %d %d\n", fingerprint, created, records, reads);
    }
};
}  // namespace maya::ds4

int main(int argc, char** argv) {
    fault = argc > 1 ? std::atoi(argv[1]) : 0;
    maya::ds4::Fixture job;
    job.run();
}
