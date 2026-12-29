// CPU replay of the actual Maya score lookup, call site, tie breaks and landing code.
// The runner passes synthetic or local-only inputs through stdin. Emit counts only.
#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <numeric>
#include <utility>
#include "maya_policy_cpu.hpp"
#ifdef COMPARE_VOTES
#include "reference.inc"
#endif
#if !defined(COMPARE_VOTES) && !defined(ADMIT172)
#define CHECK_VOTE_DECISIONS
#endif
#ifdef NDEBUG
#error "Run with assertions enabled"
#endif

namespace pcie {
#include "allowed.inc"
}
constexpr int kWin = 16, kPicks = 8;
using Picks = std::vector<std::pair<int, int>>;
struct Record { int ids[kWin][kPicks]{}; };
struct Layer {
    int k_exp = 6, n_exp = 384, rc_n = 0, fixed = -1;
    int dev = 0, nm = 1, sw_in = -1;
    bool mtp = false;
    std::vector<int> rc_fill, rc_land, rc_exp, rc_lq;
    std::vector<unsigned> rc_lseq, rc_stamp;
    std::vector<unsigned long long> rc_pin;
#include "lookup.inc"
    int host = 0, pulls = 0, admissions = 0, cpu = 0;
    void init(int slots, int base) {
        assert(slots > 0 && slots < 384 && base >= 0 && base < 384);
        rc_n = slots;
        fixed = base;
        rc_exp.assign(slots, -1);
        rc_land = rc_fill = rc_lq = rc_exp;
        rc_lseq.assign(slots, 0);
        rc_stamp = rc_lseq;
        rc_pin.resize(slots);
        std::iota(rc_pin.begin(), rc_pin.end(), 1);
    }
};
struct Input {
    std::array<int, 40> slots, fixed, mixed;
    std::vector<int16_t> table;
    std::vector<Record> routes;
    std::vector<int> widths;
#ifdef CHECK_VOTE_DECISIONS
    struct Expected { std::vector<int> selected, cache; };
    std::vector<Expected> decisions;
#endif
    static int word() {
        int a = std::getchar(), b = std::getchar();
        assert(a >= 0 && b >= 0);
        return a + 256*b;
    }
    Input() {
        const int n = word();
        assert(n > 0 && n <= 2000);
        for (int i = 0; i < 40; ++i) {
            slots[i] = word();
            fixed[i] = word();
            mixed[i] = word();
        }
        if (word()) {
            table.resize(40*385*384);
            assert(std::fread(table.data(), sizeof(int16_t), table.size(), stdin) == table.size());
        }
        routes.resize(40*n);
        for (int w = 0; w < n; ++w) {
            const int width = word();
            assert(width >= 1 && width <= kWin);
            widths.push_back(width);
            for (int li = 0; li < 40; ++li)
                for (int t = 0; t < width; ++t)
                    for (int i = 0; i < 6; ++i) {
                        auto& id = routes[40*w+li].ids[t][i];
                        id = word();
                        assert(id < 384);
                    }
        }
#ifdef CHECK_VOTE_DECISIONS
        decisions.resize(routes.size());
        for (auto& visit : decisions)
            for (auto* values : {&visit.selected, &visit.cache}) {
                int count = word();
                assert(count <= 384);
                for (int i = 0; i < count; ++i) values->push_back(word());
            }
#endif
        assert(std::getchar() == EOF);
    }
};

struct Fixture {
    struct LaneTake { bool warm = false; };
    struct Device { bool direct = false; };
    std::array<Device, 1> ln_dev;
    bool cache123 = true, ln_land = true;
    std::atomic<bool> lend_held{false};
    const Input& input;
    const std::vector<int16_t>& rank131;
    std::array<Layer, 40> layers;
    int ln_cls[1] = {};
#ifdef CHECK_VOTE_DECISIONS
    size_t visit = 0;
#endif
#ifdef ADMIT172
    Admission *admission = nullptr;
#endif
    explicit Fixture(const Input& data) : input(data), rank131(data.table) {
        for (int i = 0; i < 40; ++i) layers[i].init(input.slots[i], input.fixed[i]);
    }
    static bool lane_streamable(const Layer&, int) { return true; }
    static bool lane_warm(const Layer&, int) { return true; }
#include "land.inc"

    // Model warm RAM and immediate completion at the end of each layer.
    // The transfer count uses the same integer cost units as the Python replay.
    void assign(Layer& l, const Picks& ex, unsigned seq, const int (*ids)[kPicks], int T) {
        const bool mixed = input.mixed[&l - layers.data()] != 0;
        const int misses = int(ex.size());
        int planned = 0, best = 1000000000;
        for (int n = 0; n <= std::min(16, misses); ++n) {
            const int host = n < misses ? (mixed ? 132 : 133) + (mixed ? 305 : 265) * (misses - n) : 0;
            const int link = n ? (mixed ? 27 : 28) + (mixed ? 652 : 606) * n : 0;
            const int cost = std::max(host, link) + (mixed ? 18 : 19)*n;
            if (cost < best) best = cost, planned = n;
        }
        l.host += misses;
        l.pulls += planned;
#ifdef ADMIT172
        if (admission) admission->account(int(&l - layers.data()), mixed, T, ex, planned, best);
#endif
        for (int q = planned; q < misses; ++q) l.cpu -= ex[q].first;
        for (int q = 0; q < planned; ++q) {
            const auto dst = land_dst(l, ex[q].second, q, seq, ids, T);
            if (dst) {
                assert(l.rc_land.at(dst-1) == ex[q].second && l.rc_lseq[dst-1] == seq && l.rc_lq[dst-1] == q);
#ifdef ADMIT172
                // In this fixture land_dst only reserves a slot. Undo the
                // reservation before any copy, keeping the pull fully charged.
                if (admission && admission->bypass(int(&l - layers.data()), l, int(dst-1),
                                                   ex[q].second, -ex[q].first, ids, T)) {
                    l.rc_land[dst-1] = -1;
                    continue;
                }
#endif
                ++l.admissions;
            }
        }
        for (int s = 0; s < l.rc_n; ++s) {
            if (l.rc_land[s] < 0) continue;
            const int e = l.rc_land[s];
            assert(e != l.fixed && std::find(l.rc_exp.begin(), l.rc_exp.end(), e) == l.rc_exp.end());
            l.rc_exp[s] = e;
            l.rc_stamp[s] = seq;
            l.rc_land[s] = -1;
        }
#ifdef CHECK_VOTE_DECISIONS
        // Check the exact ordered pull list and the set of occupied slots
        // after every visit, including the final window and pure hits.
        const auto& ref = input.decisions.at(visit++);
        assert(int(ref.selected.size()) == planned);
        for (int q = 0; q < planned; ++q) assert(ref.selected[q] == ex[q].second);
        std::vector<int> cached;
        for (int e : l.rc_exp) if (e >= 0) cached.push_back(e);
        std::sort(cached.begin(), cached.end());
        assert(cached == ref.cache);
#endif
    }

    void lane_take_win(Layer& l, int, Picks& picks, LaneTake& lt, unsigned seq, const int (*ids)[kPicks], int T) {
#include "order.inc"
        assert(lt.warm && n_cold == 0 && n_u == (int)ex.size());
        assign(l, ex, seq, ids, T);
    }
    void lane_take(Layer& l, int, Picks& picks, LaneTake&, unsigned seq, const int (*ids)[kPicks]) {
        Picks ex;
        for (auto p : picks) ex.emplace_back(-1, p.first);
        assign(l, ex, seq, ids, 1);
    }

#ifdef COMPARE_VOTES
    template<class Predictor = gfx906_vote::Stream>
#endif
    void replay(bool expect_vote) {
#include "gate.inc"
        assert(enabled138 == expect_vote);
#ifdef ADMIT172
        if (admission) {
            assert(enabled138);
            history138 = std::make_unique<gfx906_vote::Stream>();
            admission->votes = &history138->state;
        }
#endif
        unsigned next = 1;
        for (size_t w = 0; w < input.widths.size(); ++w) {
            const int T = input.widths[w];
            for (int li = 0; li < 40; ++li, ++next) {
                const auto& r = input.routes[40*w+li];
                auto& l = layers[li];
                Picks picks;
                for (int t = 0; t < T; ++t)
                    for (int i = 0; i < 6; ++i) {
                        int e = r.ids[t][i];
                        if (e == l.fixed) continue;
                        const auto it = std::find(l.rc_exp.begin(), l.rc_exp.end(), e);
                        if (it != l.rc_exp.end()) {
                            l.rc_stamp[it - l.rc_exp.begin()] = next;
#ifdef ADMIT172
                            if (admission) admission->hit(li, e);
#endif
                        } else picks.emplace_back(e, t * kPicks + i);
                    }
                const int lc = 0;
#include "serve.inc"
                assert(l.votes138.empty() && l.seen123.size() == 384);
                if (enabled138) assert(l.scores131.empty());
            }
#ifdef ADMIT172
            if (admission) admission->close();
#endif
            next += w % 4;  // visits to drafter layers between full windows
        }
#ifdef CHECK_VOTE_DECISIONS
        assert(visit == input.decisions.size());
#endif
        assert(bool(history138) == enabled138);
        if (history138) {
            assert(history138->completed == input.widths.size());
            assert(!history138->resets && !history138->skipped);
        }
    }
};

void guards(const Input& data) {
    auto state = std::make_unique<gfx906_vote::Stream>();
    std::vector<uint64_t> out;
    Record r;
    for (int i = 0; i < 6; ++i) r.ids[0][i] = r.ids[1][i] = i;
    auto visit = [&](int layer, unsigned seq, int width = 1, int k = 6, int exp = 384) {
        bool ok = state->submit(layer, seq, width, k, exp, r.ids, out);
        assert(out.size() == (ok ? 384u : 0u));
        return ok;
    };
    assert(!visit(3, 5) && !visit(0, 6, 0) && !visit(0, 7, 17) && !visit(0, 8, 1, 5));
    assert(!visit(0, 9, 1, 6, 128));
    for (int invalid : {-1, 384, 2}) {
        r.ids[0][0] = invalid;
        assert(!visit(0, 11));
    }
    r.ids[0][0] = 0;
    for (int li = 0; li < 40; ++li) assert(visit(li, 12 + li));
    assert(visit(0, 80) && out[0] == 7 && out[6] == 0);
    assert(!visit(1, 82) && !visit(2, 83));
    assert(visit(0, 84) && out[0] == 0 && !visit(1, 85, 2));
    assert(visit(0, ~0u) && visit(1, 0) && !visit(3, 1));
    assert(visit(0, 2) && visit(0, 3) && out[0] == 0);
    Fixture f(data);
    auto& l = f.layers[0];
    l.init(3, 6);
    l.rc_exp = {0, 7, 8};
    l.rc_fill[1] = 5;
    l.rc_land[2] = 1;
    assert(!f.land_dst(l, 4, 0, 1, r.ids, 1));  // hit, in-flight fill, pending landing
    l.rc_land[2] = l.rc_fill[1] = -1;
    l.votes138.resize(384);
    l.votes138[7] = uint64_t(2) << 40;
    l.votes138[8] = 1;
    l.sw_in = 4;
    assert(!f.land_dst(l, 4, 0, 1, r.ids, 1));
    l.sw_in = -1;
    f.lend_held = true;
    assert(!f.land_dst(l, 4, 0, 1, r.ids, 1));
    f.lend_held = false;
    f.ln_dev[0].direct = true;
    assert(!f.land_dst(l, 4, 0, 1, r.ids, 1));
    f.ln_dev[0].direct = false;
    assert(f.land_dst(l, 4, 0, 1, r.ids, 1) == 3);  // exact 64-bit comparison
    l.votes138.clear();
    l.scores131.assign(384, -750);
    l.seen123.assign(384, 1);
    assert(l.hits123(0) == -238 && l.hits123(-1) == 0);
}

#ifndef ADMIT172
int main(int argc, char** argv) {
    assert(argc == 2 || argc == 3);
    Input input;
    guards(input);
#ifdef COMPARE_VOTES
    if (argc == 3) {
        auto ns = [](clockid_t clock) {
            timespec t{};
            assert(!clock_gettime(clock, &t));
            return 1000000000LL * t.tv_sec + t.tv_nsec;
        };
        assert(!input.table.empty());
        const int rows = std::accumulate(input.widths.begin(), input.widths.end(), 0);
        const char* names[] = {"rank131", "reference", "packed"};
        constexpr int orders[][3] = {{0,1,2}, {2,1,0}, {1,2,0}, {0,2,1}, {2,0,1}, {1,0,2}};
        std::puts("round,position,policy,windows,rows,wall_ns,cpu_ns,host,pulls,admissions,cpu_picks");
        for (int rep = -1; rep < 12; ++rep) {
            for (int pos = 0; pos < 3; ++pos) {
                const int mode = orders[rep < 0 ? 0 : rep%6][pos];
                assert(!setenv("DS4_TEST_VOTE138", mode ? "1" : "0", 1));
                Fixture pass(input);
                const auto t0 = ns(CLOCK_MONOTONIC), c0 = ns(CLOCK_THREAD_CPUTIME_ID);
                if (mode == 1) pass.replay<reference_vote::Stream>(true);
                else pass.replay(mode != 0);
                const auto cpu_time = ns(CLOCK_THREAD_CPUTIME_ID)-c0, elapsed = ns(CLOCK_MONOTONIC)-t0;
                int host = 0, pulls = 0, admissions = 0, cpu = 0;
                for (auto& l : pass.layers) {
                    host += l.host;
                    pulls += l.pulls;
                    admissions += l.admissions;
                    cpu += l.cpu;
                }
                if (rep >= 0)
                    std::printf("%d,%d,%s,%zu,%d,%lld,%lld,%d,%d,%d,%d\n", rep, pos, names[mode],
                                input.widths.size(), rows, elapsed, cpu_time, host, pulls, admissions, cpu);
            }
        }
        return 0;
    }
#endif
    Fixture test(input);
    test.replay(std::atoi(argv[1]) == 1);
    for (auto& l : test.layers)
        std::printf("%d,%d,%d,%d\n", l.host, l.pulls, l.admissions, l.cpu);
}
#endif
