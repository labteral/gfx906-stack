// Execute the two pinned publish kernels on the same simulated 512-thread block.
#include "gfx906_lanes.hpp"
#include <numeric>
#include <random>
#include "request.inc"
struct alignas(16) float4 { float v[4]; };
static void pdl_wait() {}
static void pdl_trigger() {}
static int active;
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
struct Output {
    int ids[cells], cpu;
    float weights[cells];
    Ptr plan[cells];
    unsigned count[cap];
    alignas(16) Req req;
};
static Output a, b;
alignas(16) static float logits[kWin * cap], x[kWin * kMaxDim + 1], bias[cap], alt[cap];
static Ptr vram[cap];

int main() {
    std::mt19937 rng(190);
    int target = 0, finite = 0, repeated = 0, copied = 0, skipped = 0;
    for (float& v : x) v = (int(rng() % 101) - 50) / 32.0f;
    for (int c = 0; c < 1152; ++c) {
        const int t = (c * 7) % kWin, s = c / kWin, kind = (s + t) % 16;
        const int n = c < 1024 ? 384 : (s % 4 == 0 ? 384 : s % 4 == 1 ? 128 : s % 4 == 2 ? 385 : 1024);
        const int k = c < 1024 ? 6 : (n == 384 ? 8 : n == 128 ? 3 : 6);
        const float prior = (c % 7 == 0 && kind < 10) ? 0.125f : 0.0f;
        const float threshold = (kind < 10 && c % 5 == 0) ? 0.17f : 0.0f;
        const int limit = (kind < 10 && c % 9 == 0) ? 3 : 0;
        const float scale = c % 3 == 0 ? 1.0f : 1.75f;
        const int dim = c % 3 == 0 ? 4096 : c % 3 == 1 ? 17 : 512;
        const float* src = x + (dim == 512);
        const unsigned mask = (c % 3 == 1) ? 0u : (1u << t);
        bool has_req = (s + 2*t) % 9 != 0, check_cpu = has_req && c % 5, count = c % 4;
        const float* other = c % 8 == 3 ? nullptr : alt;
        float* score = logits + t * cap;
        const int storage = (s + 3*t) % 4;
        for (int i = 0; i < n; ++i) {
            vram[i] = storage == 0 || (storage >= 2 && rng() % 2) ? 0 : 0x100000000ull + 64*i;
            score[i] = float(int(rng() % 1025) - 512) / 16;
            bias[i] = float(int(rng() % 33) - 16) / 64;
            alt[i] = -bias[i];
            if (kind >= 6) {
                bias[i] = alt[i] = 0;
                if (kind == 6) score[i] = 0.0f;
                if (kind == 7) score[i] = (i%64 == 63 ? 10 : 1);
                if (kind == 8) score[i] = (i%32 == 31 ? 20 : -100);
                if (kind == 9) score[i] = (i & 1) ? -0.0f : 0.0f;
                if (kind == 10) score[i] = (i < n-k ? -1000 : 1000);
                if (kind == 11) score[i] = (i & 1) ? 20.0f : std::nextafter(20.0f, 21.0f);
                if (kind == 12 && i % 2) score[i] = NAN;
                if (kind == 13) score[i] = NAN;
                if (kind == 14 && i != 43) bias[i] = alt[i] = -INFINITY;
                if (kind == 15) bias[i] = alt[i] = -FLT_MAX;
            }
        }
        active = 0;
        blockIdx.x = t;
        gridDim.x = kWin;
        auto execute = [&](Output& out, auto kernel) {
            std::memset(&out, 0x5a, sizeof(out));
            std::fill_n(out.count, cap, 0u);
            out.cpu = c % 13 == 0 ? 1 : 0;
            const int syncs = run_block(512, [&] {
                return kernel(logits, bias, n, k, scale, vram, src, dim, out.ids, out.weights, out.plan,
                              has_req ? &out.req : nullptr, other, mask, check_cpu ? &out.cpu : nullptr,
                              threshold, limit, count ? out.count : nullptr, prior);
            });
            assert(syncs == 2);
        };
        execute(a, control::route_publish_kernel);
        execute(b, trial::route_publish_kernel);
        assert(std::memcmp(&a, &b, sizeof(a)) == 0);
        const bool eligible = n == 384 && k == 6;
        assert(active == (eligible ? 64 : 0));
        target += eligible;
        int* ids = b.ids + t*kPicks;
        auto* weights = b.weights + t*kPicks;
        if (kind <= 11) {
            ++finite;
            // Independent full ordering. The device code instead repeats a maximum reduction.
            int order[cap];
            std::iota(order, order + n, 0);
            float sc[cap], rank[cap];
            for (int i = 0; i < n; ++i) {
                sc[i] = sqrtf(score[i] > 20.0f ? score[i] : log1pf(expf(score[i])));
                rank[i] = sc[i] + ((mask && other) ? other[i] : bias[i]);
                if (prior > 0 && vram[i]) rank[i] += prior;
            }
            std::partial_sort(order, order+k, order+n, [&](int i, int j) {
                return rank[i] > rank[j] || (rank[i] == rank[j] && i < j);
            });
            assert(std::equal(order, order+k, ids));
            float sum = 0.0f;
            for (int r = 0; r < k; ++r) sum += sc[ids[r]];
            float kept_sum = 0.0f;
            bool keep[kPicks], cpu = false;
            for (int r = 0; r < k; ++r) {
                int pos = 0;
                for (int j = 0; j < k; ++j)
                    pos += sc[ids[j]] > sc[ids[r]] || (sc[ids[j]] == sc[ids[r]] && j < r);
                keep[r] = !pos || ((!limit || pos < limit) && sc[ids[r]] >= threshold * sum);
                if (keep[r]) kept_sum += sc[ids[r]];
            }
            for (int r = 0; r < k; ++r) {
                const int ix = ids[r];
                const float w = keep[r] ? sc[ix] / (kept_sum + 1e-20f) * scale : 0.0f;
                assert(weights[r] == w && b.plan[t*kPicks+r] == (keep[r] ? vram[ix] : 0));
                assert(b.count[ix] == (count && keep[r]));
                cpu |= keep[r] && vram[ix] == 0;
                if (has_req) {
                    assert(b.req.ids[t][r] == (keep[r] ? ix : -1));
                    assert(b.req.w[t][r] == w);
                }
            }
            assert(b.cpu == (c % 13 == 0 || (check_cpu && cpu)));
            if (cpu && has_req) {
                assert(!std::memcmp(src + t*dim, b.req.x[t], dim*sizeof(float)));
                ++copied;
            } else {
                const auto* bytes = reinterpret_cast<const unsigned char*>(b.req.x[t]);
                assert(std::all_of(bytes, bytes + dim*sizeof(float), [](auto v) { return v == 0x5a; }));
                ++skipped;
            }
        } else if (kind == 13) {
            for (int r = 0; r < k; ++r) assert(!weights[r] && ids[r] == 0);
        } else if (kind == 14) {
            // Document the upstream sentinel collision. Never accept this as a quality pass.
            assert(std::all_of(ids, ids+k, [](int id) { return id == 43; }));
            ++repeated;
        }
    }
    assert(target == 1024 && finite == 864 && repeated == 72 && copied && skipped);
    std::printf("PASS  %d eligible, 128 fallback, %d independent rankings, %d copies, %d skips\n",
                target, finite, copied, skipped);
    std::printf("EDGE  %d single-valid rows repeat an ID in both paths\n", repeated);
}
