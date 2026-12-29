// Feed the original and trial host code the same synthetic windows. Substitute
// a CPU stream recorder and a sorted list for device scheduling and radix sort.
#if CHECK_POINT167
#define DS4_TEST_POINT167 1
#define MAYA_USE_HIP 1
#define MAYA_HIP_WAVE64 1
#include "point167.hpp"
#else
#include "maya/kernels/sampler.hpp"
#endif
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>

static void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

struct Trace {
    int launches = 0, waits = 0, reads = 0, writes = 0, width = 0;
    size_t sent = 0, received = 0;
    int picks[16] = {};
} trace;

namespace maya::kernels {
static uint32_t __umulhi(uint32_t a, uint32_t b) {
    return uint32_t((uint64_t(a) * b) >> 32);
}
#include "draw166.inc"

template<int MODE, bool POINT = false>
void sample(const float* logits, int V, int t, const SamplerParams& p, int* out,
            SpecList* ql, const int* draft) {
    constexpr int KMAX = 64;
    const int k = std::min(V, p.top_k > 0 && p.top_k < 64 ? p.top_k : 64);
    const float inv_t = p.temperature > 0.0f ? 1.0f / p.temperature : 0.0f;
    std::array<int, 96> sel_ids{};
    std::array<float, 64> sel_logit{};
    check(V > 0 && V <= 96 && !p.greedy, "wrong sample shape");
    const auto* row = logits + size_t(t) * V;
    std::iota(sel_ids.begin(), sel_ids.begin() + V, 0);
    std::partial_sort(sel_ids.begin(), sel_ids.begin() + k, sel_ids.begin() + V,
        [=](int a, int b) { return row[a] == row[b] ? a < b : row[a] > row[b]; });
    for (int i = 0; i < k; ++i) sel_logit[i] = row[sel_ids[i]];
    struct { int x; } threadIdx{0};
#if CHECK_POINT167
    // Only the serial post-selection chain runs here. It has a single writer.
    if constexpr (POINT) {
#define __shared__
#include "sample167.inc"
#undef __shared__
    } else
#endif
    {
#include "sample166.inc"
    }
}

#if CHECK_POINT167
static int row167;
template<int MODE, bool POINT>
void sampler_body167(const float* logits, int V, int n, const int* history, int h, const SamplerParams& p,
                     int* out, SpecList* q, const int* draft) {
    static_assert(MODE == 2 && POINT, "point kernel mode");
    check(n == 6 && !history && !h && !q && draft && row167 < n, "point kernel inputs");
    if (row167 < 5) check(draft[row167] >= 0 && draft[row167] < V, "bad point proposal");
    sample<MODE, POINT>(logits, V, row167, p, out, q, draft);
    trace.picks[row167] = out[row167];
}

void spec_check(const char*, int n, int V, const SamplerParams& p) {
    check(n == 6 && V >= 2 && !p.greedy && p.temperature > 0 && !p.penalty_last_n && !p.logit_bias,
          "point sampler eligibility");
    trace.width = n;
}

void spec_launched(const char*, void*) {
    check(row167 == 6, "incomplete point launch");
    ++trace.launches;
}
#include "launch167.inc"
#undef DS4_TEST_POINT167
#endif

void sample_tokens(const float* logits, int n, int V, const int*, int, const SamplerParams& sp,
                   int* out, void*) {
    check(n == 1, "bonus launch count");
    ++trace.launches;
    sample<0>(logits, V, 0, sp, out, nullptr, nullptr);
}

void sample_verify(const float* logits, int n, int V, const SamplerParams& sp, const SpecList* q,
                   const int* draft, int* out, void*, const int*, int) {
    check(n > 0 && n <= 16, "verify width");
    trace.width = n;
    ++trace.launches;
    for (int i = 0; i < n; ++i) {
        check(q[i].n > 0 && q[i].n <= 64 && draft[i] >= 0 && draft[i] < V, "bad draft input");
        sample<2>(logits, V, i, sp, out, const_cast<SpecList*>(q), draft);
        trace.picks[i] = out[i];
    }
}
}  // namespace maya::kernels

enum Copy { cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost };
static int cudaMemcpyAsync(void* dst, const void* src, size_t n, Copy kind, void*) {
    std::memcpy(dst, src, n);
    if (kind == cudaMemcpyHostToDevice) { ++trace.writes; trace.sent += n; }
    else { ++trace.reads; trace.received += n; }
    return 0;
}

static int cudaStreamSynchronize(void*) { ++trace.waits; return 0; }
#define CK(call) check((call) == 0, "API error")
struct Dev {
    void* st = nullptr;
    float* logits = nullptr;
    int id = 0, storage = -1;
    int* tok = &storage;
};

struct State {
    using SpecList = maya::kernels::SpecList;
    static_assert(sizeof(SpecList) == 776 && sizeof(int) == 4, "unexpected sampler ABI");
    static constexpr int kWin = 16, head_dev = 0, p0 = 5;
    std::array<SpecList, kWin> h_specq{};
    SpecList d_specq[kWin] = {};
    int d_ints[64] = {}, h_idx[96] = {};
    struct Devices : std::array<Dev, 2> {
        size_t count = 1;
        size_t size() const { return count; }
    } devs{};
    std::vector<int> drafts;
    Dev& hd = devs[0];
    struct { int seqs = 1; } o;
    struct { int nl = 40, dim = 5120, n_mtp = 3, vocab = 64; } g;
    struct Fly { int window = 0; } fly;
    int n = 5, V = 64, m = 0, next = -1, lp_k = -1, pen_n = 0;
    float temperature = .6f, top_p = .95f, min_p = 0;
    int top_k = 20;
    uint64_t counter = 0, seed = 0;
    bool drafts_q = false, peer = true;
    const float* cur_bias = nullptr;
    const float& dq_temp = temperature;
    const float& dq_top_p = top_p;
    const int& dq_top_k = top_k;
    const float& dq_min_p = min_p;
    const uint64_t& dq_seed = seed;
    const uint64_t& dq_counter = counter;
    bool peer_ok() const { return peer; }
    Fly fly_cfg() const { return fly; }
    int fly_apply(int accepted, int, int*, const int*, float, const float*, Dev&) { return accepted; }
    void cudaSetDevice(int) {}
    const int* pen_rows(int64_t, int, maya::kernels::SamplerParams&, int& h) { h = 0; return nullptr; }
    int tok_back(Dev& d) {
        int value = -1;
        CK(cudaMemcpyAsync(&value, d.tok, 4, cudaMemcpyDeviceToHost, d.st));
        CK(cudaStreamSynchronize(d.st));
        return value;
    }
#include "row166.inc"

    bool original() {
#include "original166.inc"
        return true;
    }
#define DS4_TEST_BONUS166 0
#define DS4_TEST_POINT167 0
    bool disabled() {
        {
#include "trial166.inc"
        }
        return true;
    }
#undef DS4_TEST_BONUS166
#undef DS4_TEST_POINT167
#define DS4_TEST_POINT167 1
#define DS4_TEST_BONUS166 1
#define MAYA_USE_HIP 1
    bool candidate() {
        {
#include "trial166.inc"
        }
        return true;
    }
};

int main(int argc, char** argv) {
    check(argc == 3, "expected flag and case count");
    const bool active = std::atoi(argv[1]);
    const int cases = std::atoi(argv[2]);
    std::mt19937 gen(166);
    int eligible = 0, full = 0, positions[6] = {};
    int bonus_ids[2] = {};
    for (int i = 0; i < cases; ++i) {
        State s;
        const int guard = i % 4 == 3 ? 1 + (i / 4) % 13 : 0;
        const int vocab[] = {2, 7, 32, 63, 64, 87};
        const int k[] = {0, 1, 2, 20, 32, 64, 73};
        s.n = guard == 1 ? 1 + int(gen() % 15) : 5;
        if (guard == 1 && s.n == 5) ++s.n;
        s.g.vocab = s.V = guard == 2 ? 1 : vocab[gen() % 6];
        s.seed = uint64_t(gen()) << 32;
        s.seed |= gen();
        s.counter = i % 17 ? uint64_t(gen()) * 65537 : UINT64_MAX - 2;
        s.temperature = i % 5 == 0 ? 1.f : (i % 7 == 0 ? .03f : .6f);
        s.top_k = k[gen() % 7];
        s.top_p = i % 7 == 0 ? 1.f : (i % 3 == 0 ? .15f : .95f);
        s.min_p = i % 6 == 0 ? .13f : 0.f;
        s.drafts_q = guard == 3;
        if (guard == 4) ++s.o.seqs;
        if (guard == 5) ++s.g.nl;
        if (guard == 6) ++s.g.dim;
        if (guard == 7) --s.g.n_mtp;
        if (guard == 8) ++s.pen_n;
        if (guard == 9) ++s.lp_k;
        if (guard == 10) s.fly.window = 2;
        if (guard == 11) s.peer = false;
        if (guard == 13) s.devs.count = 2;
        std::vector<float> logits((s.n + 1) * s.V);
        for (auto& f : logits) f = (int(gen() % 65) - 32) * .125f;
        s.hd.logits = logits.data();
        if (guard == 12) s.cur_bias = logits.data();
        // Force each prefix length, then exercise random proposals, ties and filters.
        const int prefix = (i / 4) % 6;
        if (i % 4 == 0) s.top_k = 1;
        for (int j = 0; j < s.n; ++j) {
            const int d = gen() % s.V;
            s.drafts.push_back(d);
            if (i % 4 == 0)
                logits[j * s.V + (j < prefix ? d : (d + 1) % s.V)] = 100.f;
            if (i % 4 == 1) logits[j * s.V + d] = 100.f;
            // Prepare non-point lists for the separate sampled-draft fallback.
            if (s.drafts_q) {
                auto& q = s.d_specq[j];
                q.n = 2;
                q.ids[0] = d;
                q.ids[1] = (d + 1) % s.V;
                q.p[0] = q.p[1] = .5;
            }
        }
        auto run = [&](auto fn) {
            s.m = 0;
            s.next = -1;
            trace = {};
            std::fill_n(s.h_idx, 96, -2);
            std::fill_n(s.d_ints, 64, -3);
            check((s.*fn)() == s.peer, "peer check lost");
            return trace;
        };
        const Trace base = run(&State::original);
        const int next = s.next, m = s.m;
        if (i % 4 == 0) check(m == prefix, "controlled prefix");
        const bool ok = guard == 0 || guard == 11;
        for (auto fn : {&State::disabled, &State::candidate}) {
            const bool on = active && ok && fn == &State::candidate;
            const Trace t = run(fn);
            check(next == s.next && m == s.m, "changed next token or prefix");
            check(std::equal(base.picks, base.picks + s.n, t.picks), "verify picks changed");
            check(t.width == s.n + int(on), "wrong eligibility");
            const int skipped = on && s.peer && m == s.n;
            check(t.launches + skipped == base.launches && t.waits + skipped == base.waits &&
                  t.reads + skipped == base.reads, "wrong launch or wait count");
            check(t.received == base.received + 4 * (on - skipped), "wrong read size");
#if CHECK_POINT167
            check(t.writes == (on ? 0 : base.writes) && t.sent == (on ? 0 : base.sent), "point input copies");
            if (on) {
                check(base.writes == 2 && base.sent == 3900 && t.received == 24, "point transfer sizes");
                check(std::all_of(s.d_ints + 32, s.d_ints + 48, [](int x) { return x == -3; }),
                      "point wrote device proposal IDs");
#else
            check(t.writes == base.writes && t.sent == base.sent + on * (sizeof(State::SpecList) + 4),
                  "wrong transfer size");
            if (on) {
                check(s.d_ints[32 + s.n] == 1 && s.d_specq[s.n].n == 1 && s.d_specq[s.n].ids[0] == 0,
                      "last row must use the ordinary draw");
#endif
                auto p = maya::kernels::SamplerParams{};
                p.counter = s.counter + s.n;
                p.seed = s.seed;
                p.top_k = s.top_k;
                p.top_p = s.top_p;
                p.min_p = s.min_p;
                p.temperature = s.temperature;
                int ordinary = -1;
                maya::kernels::sample<0>(s.hd.logits + s.n * s.V, s.V, 0, p, &ordinary, nullptr, nullptr);
                check(t.picks[s.n] == ordinary, "ordinary draw differs");
                if (ordinary < 2) ++bonus_ids[ordinary];
            }
        }
        if (ok) {
            ++eligible;
            if (s.peer) {
                ++positions[m];
                full += m == 5;
            }
        }
    }
    if (cases >= 48) {
        for (int n : positions) check(n, "missed prefix");
        if (active) check(bonus_ids[0] && bonus_ids[1], "missing ordinary ID cases");
    }
    std::printf("cases=%d eligible=%d full=%d on=%d\n", cases, eligible, full, int(active));
}
