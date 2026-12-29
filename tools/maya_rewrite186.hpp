// Optional request-local proposal edit. The original model still verifies every token.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace maya::spec {
struct Rewrite186 {
    static constexpr int flank = 8, span = 6, limit = 16;
    using History = std::vector<int32_t>;
    struct Rule {
        int32_t before[span]{}, after[span]{};
        int n = 0, m = 0, left = -1, right = -1, hits = 0;
    };
    Rule rules[limit]{};
    int rule_count = 0, start = 0, seen = 0, pos = -1, run = 0, gap = 0;
    unsigned aligned = 0, learned = 0, changed = 0;
    unsigned used = 0, hit = 0, miss = 0;
    int at = -1;

    static bool ordinary(int32_t id) { return id >= 3 && id < 128000; }

    void reset(size_t n) {
        *this = Rewrite186{};
        if (n <= (1u << 27)) start = seen = (int)n;
    }

    // Only selected linear lookups. A shorter accepted prefix tells us
    // nothing about positions strictly beyond the first disagreement.
    void note(int offered, int accepted, bool tree) {
        if (at < 0 || at >= offered || tree || accepted < 0 || accepted > offered) return;
        ++used;
        hit += accepted > at;
        miss += accepted == at;
    }

    bool applies(const History& h, const Rule& r, int p) const {
        const int stop = p + r.n;
        return p > 0 && p < start && stop <= start &&
               (r.left < 0 || h[p-1] == r.left) && (r.right < 0 || h[p] == r.right) &&
               std::equal(r.before, r.before+r.n, h.begin()+p) &&
               (r.m ? r.after[0] != h[p] : stop < start && h[stop] != h[p]);
    }

    void learn(const History& h, int n, int idx, int m, int left = -1, int right = -1) {
        if (n < 0 || n > span || m < 0 || m > span || (!n && !m)) return;
        for (int i = 0; i < rule_count; ++i) {
            Rule& r = rules[i];
            if (n != r.n || left != r.left || right != r.right ||
                !std::equal(r.before, r.before+n, h.begin()+pos)) continue;
            if (m != r.m || !std::equal(r.after, r.after+m, h.begin()+idx)) {
                std::copy_n(h.begin()+idx, m, r.after);
                r.m = m;
                r.hits = 0;
            }
            if (++r.hits == 2) ++learned;
            return;
        }
        if (rule_count == limit) return;
        Rule& r = rules[rule_count++];
        std::copy_n(h.begin()+pos, n, r.before);
        std::copy_n(h.begin()+idx, m, r.after);
        r.n = n; r.m = m; r.left = left; r.right = right; r.hits = 1;
    }

    void matched(const History& h) {
        for (int i = 0; i < rule_count; ++i)
            if (rules[i].hits && applies(h, rules[i], pos)) rules[i].hits = 0;
        ++pos;
        ++run;
    }

    void detach() { pos = -1; rule_count = run = gap = 0; }

    void observe(const History& h, int idx) {
        if (pos < 0) return;
        if (pos >= start || !ordinary(h[idx]) || !ordinary(h[pos])) { detach(); return; }
        if (!gap && h[idx] == h[pos]) { matched(h); return; }
        if (++gap < flank) return;
        if (gap > flank + span) { detach(); return; }
        // At this point only [0,idx] is committed. Search the earlier prompt only.
        const auto first = h.begin() + idx + 1 - flank;
        const auto stop = h.begin() + std::min(start, pos + flank + span);
        const auto q = std::search(h.begin()+pos, stop, first, first+flank);
        if (q == stop || std::search(q+1, stop, first, first+flank) != stop) return;
        const int n = int(q - (h.begin()+pos)), m = gap - flank;
        if (!std::all_of(h.begin()+pos, q, ordinary)) { detach(); return; }
        if (run >= flank) {
            if (n) learn(h, n, idx+1-gap, m);
            else if (m > 0) {
                learn(h, 0, idx+1-gap, m, h[pos-1], -1);
                learn(h, 0, idx+1-gap, m, -1, h[pos]);
            }
        }
        pos += n + 1;
        run = 1;
        while (run < flank) matched(h);
        gap = 0;
    }

    // A previous prompt match, selected by Maya, locates the source without a file boundary.
    void propose(const History& h, size_t distance, int match, int32_t* buf, int made) {
        at = -1;
        if (!start || h.size() < size_t(seen) || h.size() > (1u << 27)) { reset(0); return; }
        const int n = (int)h.size();
        if (n - seen > 32) detach();
        else for (int j = seen; j < n; ++j) observe(h, j);
        seen = n;
        if (made <= 0 || made > 15 || match < flank || n-start < flank) return;
        if (pos < 0 && distance && distance <= h.size()) {
            const int end = n - (int)distance;
            if (end < flank || end >= start ||
                !std::equal(h.begin()+end-flank, h.begin()+end, h.end()-flank) ||
                !std::all_of(h.end()-flank, h.end(), ordinary)) return;
            pos = end;
            run = flank;
            ++aligned;
        }
        if (pos < 0 || gap || run < flank || pos+made > start || !rule_count ||
            !std::all_of(buf, buf+made, ordinary)) return;
        for (int i = 0; i < made; ++i) {
            const int p = pos+i;
            if (buf[i] != h[p]) return;
            for (int j = 0; j < rule_count; ++j) {
                const Rule& r = rules[j];
                if (r.hits < 2 || !applies(h, r, p)) continue;
                const int next = p+r.n, m = std::min(r.m, made-i);
                const int tail = made-i-m;
                if (next+tail > start || !std::all_of(h.begin()+p, h.begin()+next+tail, ordinary)) continue;
                std::copy_n(r.after, m, buf+i);
                std::copy_n(h.begin()+next, tail, buf+i+m);
                at = i;
                ++changed;
                return;
            }
        }
    }
};
static_assert(sizeof(Rewrite186) <= 1280);
}  // namespace maya::spec
