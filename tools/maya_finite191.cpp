// Pinned kernels run as logical lanes. There is no live mailbox or device here.
#include "gfx906_lanes.hpp"
#include <random>
#include "request.inc"
struct alignas(16) float4 { float v[4]; };
static void pdl_wait() {}
static void pdl_trigger() {}
static void route_pair_arrive(const RoutePair& a) { assert(!a.pub_cnt); }
#define __device__
#define __forceinline__ inline
#define __shared__ static
namespace control {
#include "control.inc"
}
namespace trial {
#include "trial.inc"
}

constexpr int cap = 1024, cells = kWin * kPicks;
using Ptr = unsigned long long;
struct Device {
    int ids[cells];
    float w[cells];
    Ptr plan[cells];
};
struct Result {
    Device prompt, published, paired[2];
    int cpu;
    unsigned count[cap];
    alignas(16) Req req, ahead, pair[2];
};
static Result a, b;
alignas(16) static float logits[kWin * cap], x[kWin * 8], bias[cap];
static Ptr vram[cap];
static int n, k, t, limit;
static float threshold;
constexpr float scale = 1.75f;

template<class P, class W, class A, class R>
static void run(Result& r, P prompt, W publish, A ahead, R pair) {
    std::memset(&r, 0x5a, sizeof(r));
    std::fill_n(r.count, cap, 0u);
    r.cpu = 0;
    gridDim.x = kWin;
    gridDim.y = 1;
    blockIdx.x = t;
    blockIdx.y = 0;
    run_block(512, [&] {
        return prompt(logits, bias, n, k, scale, r.prompt.ids, r.prompt.w, nullptr, VlBits{});
    });
    run_block(512, [&] {
        return publish(logits, bias, n, k, scale, vram, x, 8, r.published.ids, r.published.w, r.published.plan,
                       &r.req, nullptr, 0, &r.cpu, threshold, limit, r.count, 0);
    });
    run_block(512, [&] { return ahead(logits, bias, n, k, &r.ahead, kAhead1); });
    gridDim.x = 2;
    gridDim.y = kWin;
    blockIdx.y = t;
    for (int warp : {0, 1}) {
        RoutePair arg{};
        arg.T = kWin;
        arg.logits = arg.a_logits = logits;
        arg.bias = arg.a_bias = bias;
        arg.n = arg.a_n = n;
        arg.k = arg.m = k;
        arg.off = kAhead1;
        arg.route_scale = scale;
        arg.vram = vram;
        arg.x = x;
        arg.dim = 8;
        arg.idx = r.paired[warp].ids;
        arg.w = r.paired[warp].w;
        arg.plan_ptr = r.paired[warp].plan;
        arg.req = &r.pair[warp];
        arg.rs_w = threshold;
        arg.rs_k = limit;
        arg.warp_topk = warp;
        for (int side : {0, 1}) {
            blockIdx.x = side;
            run_block(512, [&] { return pair(arg); });
        }
    }
}

static void verify() {
    float sc[cap], value[cap];
    std::vector<int> order;
    for (int i = 0; i < n; ++i) {
        float v = logits[cap*t+i];
        sc[i] = sqrtf(v > 20.0f ? v : log1pf(expf(v)));
        value[i] = sc[i] + bias[i];
        if (std::isfinite(value[i])) order.push_back(i);
    }
    std::sort(order.begin(), order.end(), [&](int i, int j) {
        return value[i] > value[j] || (value[i] == value[j] && i < j);
    });
    if (int(order.size()) > k) order.resize(k);
    float sum = 0.0f, kept = 0.0f;
    for (int id : order) sum += sc[id];
    bool mask[kPicks] = {}, cpu = false;
    unsigned count[cap] = {};
    for (int i = 0; i < int(order.size()); ++i) {
        const int id = order[i];
        int rank = 0;
        for (int j = 0; j < int(order.size()); ++j)
            rank += sc[order[j]] > sc[id] || (sc[order[j]] == sc[id] && j < i);
        mask[i] = rank == 0 || ((!limit || rank < limit) && sc[id] >= threshold*sum);
        if (mask[i]) {
            kept += sc[id];
            ++count[id];
            cpu |= !vram[id];
        }
    }
    assert(std::equal(count, count+cap, b.count) && b.cpu == cpu);
    for (int i = 0; i < k; ++i) {
        int p = t*kPicks+i;
        const bool ok = i < int(order.size());
        const int id = ok ? order[i] : 0;
        const float w = mask[i] ? sc[id]/(kept + 1e-20f)*scale : 0.0f;
        const float pw = ok ? sc[id]/(sum + 1e-20f)*scale : 0.0f;
        assert(std::isfinite(pw) && std::isfinite(w));
        assert(b.prompt.ids[p] == id && b.prompt.w[p] == pw);
        for (auto* part : {&b.published, &b.paired[0], &b.paired[1]}) {
            assert(part->ids[p] == id && part->w[p] == w);
            assert(part->plan[p] == (mask[i] ? vram[id] : 0));
        }
        for (auto* req : {&b.req, &b.pair[0], &b.pair[1]})
            assert(req->ids[t][i] == (mask[i] ? id : -1) && req->w[t][i] == w);
        for (auto* req : {&b.ahead, &b.pair[0], &b.pair[1]})
            assert(req->ahead[t][kAhead1+i] == (ok ? id : -1));
    }
}

int main() {
    std::mt19937 rng(191);
    int unchanged = 0, changes[4] = {}, padding = 0;
    for (int c = 0; c < 384; ++c) {
        const int kind = c % 16, group = c / 16;
        n = group < 16 ? 384 : group % 2 ? 128 : 1024;
        k = n == 384 ? 6 : n == 128 ? 3 : 8;
        t = (group*3+kind) % kWin;
        threshold = group % 4 >= 2 ? 0.19f : 0;
        limit = group % 4 & 1 ? 2 : 0;
        for (int i = 0; i < n; ++i) {
            vram[i] = (group+i)%3 ? 0 : 0x100000000ull + i*64;
            float& l = logits[t*cap+i];
            l = float(int(rng()%2049)-1024)/32.0f;
            bias[i] = float(int(rng()%33)-16)/32.0f;
            if (kind == 1) l = bias[i] = 0.0f;
            if (kind == 2) l = i % 2 ? 1000 : -1000;
            if (kind == 3) l = i % 64 == 63 ? 10 : -20;
            if (kind == 4) l = 20;
            if (kind == 5) l = (i%2) ? -0.0f : 0.0f;
            if (kind == 6) l = -INFINITY;   // zero after softplus, still a finite score
            if (kind == 7 && (i%2)) l = NAN;   // enough ordinary winners remain
            if (kind == 8) bias[i] = -FLT_MAX;
            if (kind == 9) bias[i] = i == 43 ? 0.0f : -INFINITY;
            if (kind == 10 && i >= k-1) l = NAN;
            if (kind == 11) bias[i] = NAN;
            if (kind == 12 && i == n-1) l = INFINITY;
            if (kind == 13 && i % 2) bias[i] = INFINITY;
            if (kind == 14) l = i == 0 ? 20 : NAN;
            if (kind == 15) bias[i] = i == 32 || i == 64 ? -FLT_MAX : -INFINITY;
        }
        run(a, control::route_kernel, control::route_publish_kernel, control::route_ahead_kernel, control::route_pair_kernel);
        run(b, trial::route_kernel, trial::route_publish_kernel, trial::route_ahead_kernel, trial::route_pair_kernel);
        verify();
        if (kind < 8) {
            assert(!std::memcmp(&a, &b, sizeof(a)));
            ++unchanged;
        } else {
            changes[0] += !!std::memcmp(&a.prompt, &b.prompt, sizeof(a.prompt));
            changes[1] += !!std::memcmp(&a.published, &b.published, sizeof(a.published));
            changes[2] += !!std::memcmp(&a.ahead, &b.ahead, sizeof(a.ahead));
            changes[3] += !!std::memcmp(a.pair, b.pair, sizeof(a.pair));
            for (int j = 0; j < k; ++j) padding += b.ahead.ahead[t][kAhead1+j] < 0;
        }
    }
    assert(unchanged == 192 && *std::min_element(changes, changes+4) > 0 && padding);
    std::printf("PASS  384 rows x 7 blocks per arm, %d unchanged controls, %d padded predictions\n", unchanged, padding);
    std::printf("Corrected rows vs original, prompt %d, publisher %d, lookahead %d, pair %d\n",
                changes[0], changes[1], changes[2], changes[3]);
}
