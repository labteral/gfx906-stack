// CPU-only host scheduler replay. No weights, GPU, service, or test data in files.
#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <numeric>
#include <random>
#include <utility>
#include <vector>
#ifdef NDEBUG
#error "Run with assertions enabled"
#endif
#ifndef TIME_MASK208
#define CHECK_VOTE_DECISIONS
#endif
#include "types.inc"

struct Fixture {
    struct LaneTake { bool warm = false; };
    struct Device { bool direct = false; };
    struct Options { int seqs = 1; } o;
    std::array<Device, 1> ln_dev;
    std::vector<int> devs{0};
    int ln_cls[1] = {};
    bool cache123 = true, ln_land = true;
    std::atomic<bool> lend_held{false};
    const Input& input;
    const std::vector<int16_t>& rank131;
    std::array<Layer, 40> layers;
    const bool original, on, audit;
#ifdef CHECK_VOTE_DECISIONS
    size_t visit = 0, comparisons = 0, checks = 0, hits = 0, masked = 0;
#endif
    explicit Fixture(const Input& data, bool base, bool enabled, bool check)
        : input(data), rank131(data.table), original(base), on(enabled), audit(check) {
        for (int i = 0; i < 40; ++i) layers[i].init(input.slots[i], input.fixed[i]);
    }
    static bool lane_streamable(const Layer&, int) { return true; }
    static bool lane_warm(const Layer&, int) { return true; }
#include "old_dst.inc"
#include "land.inc"
    const Mask208* current = nullptr;

    unsigned long long reserve(Layer& l, int e, int q, unsigned seq, const int (*ids)[kPicks], int T) {
        if (original) return old_dst(l, e, q, seq, ids, T);
#ifdef CHECK_VOTE_DECISIONS
        Layer ref = l;
        const size_t start = comparisons;
        const auto expected = old_dst(ref, e, q, seq, ids, T);
        // Only charge comparisons to eligible visits, including the first matching ID.
        if (!current) comparisons = start;
#endif
        const auto dst = land_dst(l, e, q, seq, ids, T, current);
#ifdef CHECK_VOTE_DECISIONS
        assert(dst == expected && l.rc_land == ref.rc_land);
        assert(l.rc_lseq == ref.rc_lseq && l.rc_lq == ref.rc_lq);
#endif
        return dst;
    }
#include "assign.inc"
    void lane_take_win(Layer& l, int, Picks& picks, LaneTake& lt, unsigned seq,
                       const int (*ids)[kPicks], int T, const Mask208* mask = nullptr) {
#include "order.inc"
        assert(lt.warm && n_cold == 0 && n_u == (int)ex.size());
#ifdef CHECK_VOTE_DECISIONS
        const bool eligible = !original && (on || audit) && !rank131.empty() && cache123 && l.rc_n &&
            l.n_exp == 384 && T > 1 && T <= kWin && l.k_exp == 6 && !l.mtp && o.seqs == 1 && devs.size() == 1;
        assert(eligible == (mask != nullptr));
        if (mask) {
            assert(mask->on == on && mask->audit == audit);
            bool ref[384]{};
            for (int t = 0; t < T; ++t)
                for (int i = 0; i < l.k_exp; ++i) ref[ids[t][i]] = true;
            assert(std::equal(ref, ref+384, mask->hit));
            ++masked;
        }
#endif
        current = mask;
        assign(l, ex, seq, ids, T);
        current = nullptr;
    }
    void lane_take(Layer& l, int, Picks& picks, LaneTake&, unsigned seq, const int (*ids)[kPicks]) {
        assert(!current);
        Picks ex;
        for (auto p : picks) ex.emplace_back(-1, p.first);
        assign(l, ex, seq, ids, 1);
    }
    void replay() {
#include "visits.inc"
                if (original) {
#include "old_serve.inc"
                } else {
#include "serve.inc"
                }
            }
            next += w % 4;
        }
#ifdef CHECK_VOTE_DECISIONS
        assert(visit == input.decisions.size() && !current);
#endif
    }
};

#ifdef CHECK_VOTE_DECISIONS
void guards(const Input& data) {
    // Independent of the warm trace. Include non-streamable states, hits in
    // the last row, stale candidates outside the bitmap and simultaneous owners.
    Fixture f(data, false, true, false);
    std::mt19937 rng(208);
    auto& l = f.layers[0];
    for (int i = 0; i < 8192; ++i) {
        const int T = 2 + i%15;
        Record r;
        Fixture::Mask208 mask{};
        mask.on = true;
        for (int t = 0; t < T; ++t)
            for (int j = 0; j < 6; ++j) {
                const int e = (t == T-1 && j == 5) ? 383 : int(rng()%380);
                r.ids[t][j] = e;
                mask.hit[e] = true;
            }
        f.current = &mask;
        l.init(1+i%29, 0);
        l.seen123.assign(384, 1);
        l.scores131.assign(384, -750);
        for (int j = 0; j < l.rc_n; ++j) {
            l.rc_fill[j] = rng()%7 == 0 ? 380 : -1;
            l.rc_land[j] = rng()%7 == 0 ? 381 : -1;
            l.rc_exp[j] = int(rng()%386)-1;
            l.rc_stamp[j] = rng()%3;
        }
        l.rc_exp[0] = 383;
        l.rc_fill[0] = l.rc_land[0] = -1;
        if (l.rc_n > 1 && i%4 == 0) l.rc_exp[1] = i%8 ? 384 : -1;
        f.lend_held = i%31 == 0;
        f.ln_dev[0].direct = i%31 == 1;
        l.sw_in = i%31 == 2 ? 382 : -1;
        f.ln_land = i%31 != 3;
        l.nm = i%31 == 4 ? 2 : 1;
        f.cache123 = i%5 != 0;
        auto dst = f.reserve(l, 382, 0, unsigned(i+1), r.ids, T);
        assert(dst != 1 && (i%31 >= 5 || !dst));
        f.current = nullptr;
    }
}
int main(int argc, char** argv) {
    assert(argc == 4);
    Input input;
    guards(input);
    Fixture f(input, false, std::atoi(argv[1]), std::atoi(argv[2]));
    if (std::atoi(argv[3]) == 1) f.o.seqs = 2;
    if (std::atoi(argv[3]) == 2) f.devs.push_back(1);
    if (std::atoi(argv[3]) == 3) for (auto& l : f.layers) l.mtp = true;
    f.replay();
    for (auto& l : f.layers) std::printf("%d,%d,%d,%d\n", l.host, l.pulls, l.admissions, l.cpu);
    std::printf("%zu,%zu,%zu,%zu\n", f.masked, f.comparisons, f.checks, f.hits);
}
#else
long long ns(clockid_t id) {
    timespec t;
    assert(!clock_gettime(id, &t));
    return 1000000000LL * t.tv_sec + t.tv_nsec;
}
int main() {
    Input input;
    assert(!input.table.empty());
    const int rows = std::accumulate(input.widths.begin(), input.widths.end(), 0);
    std::puts("round,position,policy,windows,rows,wall_ns,cpu_ns,host,pulls,admissions,cpu_picks");
    for (int rep = -2; rep < 12; ++rep) {
        for (int pos = 0; pos < 2; ++pos) {
            const bool base = (rep%2 == 0) == (pos == 0);
            Fixture f(input, base, !base, false);
            const auto t0 = ns(CLOCK_MONOTONIC), c0 = ns(CLOCK_THREAD_CPUTIME_ID);
            f.replay();
            const auto cpu = ns(CLOCK_THREAD_CPUTIME_ID)-c0, wall = ns(CLOCK_MONOTONIC)-t0;
            int host = 0, pulls = 0, admitted = 0, picks = 0;
            for (const auto& l : f.layers) {
                host += l.host;
                pulls += l.pulls;
                admitted += l.admissions;
                picks += l.cpu;
            }
            if (rep >= 0)
                std::printf("%d,%d,%s,%zu,%d,%lld,%lld,%d,%d,%d,%d\n", rep, pos, base ? "rank131" : "mask208",
                            input.widths.size(), rows, wall, cpu, host, pulls, admitted, picks);
        }
    }
}
#endif
