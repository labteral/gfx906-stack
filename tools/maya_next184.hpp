// Optional CPU observer for Maya's one-layer GPU lookahead. No transfer or promotion.
#pragma once
#include <cstdio>
#include <cstdlib>

namespace maya::ds4::next184 {
inline bool setting(const char* key) {
    const char* p = std::getenv(key);
    return p && p[0] == '1' && !p[1];
}

struct Probe {
    using Count = unsigned long long;
    const bool enabled = setting("DS4_TEST_NEXT184");
    const bool audit = setting("DS4_TEST_NEXT184_AUDIT");

    // One writer, the service thread. The main thread reads totals only after join.
    struct Cell { Count visits = 0, pulls = 0, raw = 0, used = 0, paid = 0; };
    Cell cells[40][16][4]{};
    Count samples = 0, dropped = 0;
    unsigned expected = 0;
    int layer = -1, width = 0, pick = -1, bucket = 0;
    unsigned char count[384]{}, rank[384]{};

    static bool sample(unsigned seq, int li, int T) {
        return seq && seq != ~0u && seq % 7 == 1 && li >= 0 && li < 39 && T >= 1 && T <= 16;
    }

    template<class Layer, class Req>
    void predict(const Layer& n, const Req& r, unsigned seq) {
        if (!enabled) return;
        ++samples;
        if (expected) { ++dropped; expected = 0; }
        if (!sample(seq, n.il-1, r.T) || n.n_exp != 384 || n.k_exp != 6 ||
            n.slot.size() < 384 || n.ram.size() < 384 || r.na[0] != -6 || r.na[1]) {
            ++dropped;
            return;
        }
        for (int e = 0; e < 384; ++e) {
            if (n.slot[e] < 0 && n.ram[e] < 0) { ++dropped; return; }
            count[e] = rank[e] = 0;
        }
        for (int t = 0; t < r.T; ++t) {
            for (int i = 0; i < 6; ++i) {
                const int e = r.ahead[t][i];
                if (e < 0 || e >= 384) { ++dropped; return; }
                for (int j = 0; j < i; ++j)
                    if (r.ahead[t][j] == e) { ++dropped; return; }
                ++count[e];
                if (!rank[e] || i+1 < rank[e]) rank[e] = (unsigned char)(i+1);
            }
        }
        // Decide before reading any next-layer routes or transfer decisions.
        pick = -1;
        for (int e = 0; e < 384; ++e) {
            if (!count[e] || n.slot[e] >= 0) continue;
            if (pick < 0 || count[e] > count[pick] ||
                (count[e] == count[pick] && rank[e] < rank[pick])) pick = e;
        }
        bucket = pick < 0 ? 0 : count[pick] > 1 ? 1 : rank[pick] == 1 ? 2 : 3;
        expected = seq + 1;
        width = r.T;
        layer = n.il;
    }

    template<class Ids>
    void score(unsigned seq, int li, int T, const Ids ids, int ns, const int* pulled) {
        if (!expected) return;
        const unsigned target = expected;
        expected = 0;
        if (seq != target || li != layer || T != width || ns < 0 || ns > 16 || ns > T*6) {
            ++dropped;
            return;
        }
        bool active[384]{}, taken[384]{};
        for (int t = 0; t < T; ++t) {
            for (int i = 0; i < 6; ++i) {
                const int e = ids[t][i];
                if (e < 0 || e >= 384) { ++dropped; return; }
                for (int j = 0; j < i; ++j)
                    if (ids[t][j] == e) { ++dropped; return; }
                active[e] = true;
            }
        }
        int raw = 0;
        for (int q = 0; q < ns; ++q) {
            const int e = pulled[q];
            if (e < 0 || e >= 384 || !active[e] || taken[e]) { ++dropped; return; }
            taken[e] = true;
            raw += count[e] > 0;
        }
        Cell& cell = cells[li][T-1][bucket];
        ++cell.visits;
        cell.pulls += ns;
        cell.raw += raw;
        cell.used += pick >= 0 && active[pick];
        cell.paid += pick >= 0 && taken[pick];
    }

    void report() const {
        if (!audit) return;
        for (int i = 1; i < 40; ++i)
            for (int t = 1; t <= 16; ++t)
                for (int k = 0; k < 4; ++k) {
                    const Cell& c = cells[i][t-1][k];
                    if (c.visits)
                        std::fprintf(stderr, "next184 %d %d %d %llu %llu %llu %llu %llu\n",
                                     i, t, k, c.visits, c.pulls, c.raw, c.used, c.paid);
                }
        std::fprintf(stderr, "ds4: next184 on=%d samples=%llu dropped=%llu\n",
                     int(enabled), samples, dropped + (expected != 0));
    }
};
}  // namespace maya::ds4::next184
