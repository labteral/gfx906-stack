// CPU replay only. The proposer owns no target and observes committed tokens one by one.
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <vector>
#include "maya/spec/draft_policy.hpp"
#include "maya/spec/suffix_drafter.hpp"
#if DS4_TEST_REWRITE186 == 1
#include "maya_rewrite186.hpp"
#endif
#include "lookup.inc"

using Ids = std::vector<int32_t>;

#if DS4_TEST_REWRITE186 != 1
struct Rewrite {
    static constexpr int flank = 8, span = 6;
    const Ids& src;
    const int end, evidence;
    Ids pending{};
    int pos = 0, run = 0;
    struct Rule {
        Ids old, replacement;
        int left, right, hits;
    };
    std::vector<Rule> rules{};

    bool applies(const Rule& r, int p) const {
        assert(p > 0 && p < end);
        int next = p+int(r.old.size());
        return (r.left < 0 || src[p-1] == r.left) && (r.right < 0 || src[p] == r.right) &&
               next <= end && std::equal(r.old.begin(), r.old.end(), src.begin()+p) &&
               (r.replacement.empty() ? next < end && src[next] != src[p] : r.replacement.front() != src[p]);
    }

    void learn(const Ids& old, const Ids& replacement, int left = -1, int right = -1) {
        for (auto& r : rules) {
            if (r.old == old && r.left == left && r.right == right) {
                if (r.replacement != replacement) {
                    r.replacement = replacement;
                    r.hits = 0;
                }
                ++r.hits;
                return;
            }
        }
        rules.push_back({old, replacement, left, right, 1});
    }

    void matched() {
        // A confirmed copy contradicts a rule even if the policy skipped it.
        if (pos) {
            for (auto& r : rules) if (r.hits && applies(r,pos)) r.hits = 0;
        }
        ++pos;
        ++run;
    }

    void observe(int32_t token) {
        if (pending.empty() && pos < end && token == src[pos]) return matched();
        // Keep one overflow token so long gaps cannot become short edits.
        if (pending.size() > flank+span) pending.erase(pending.begin());
        pending.push_back(token);
        if (pending.size() < flank) return;
        // The last eight *confirmed* tokens must rejoin at an unambiguous offset.
        // Allow a longer forward search to resync without learning a large edit.
        auto right = pending.end()-flank;
        bool small = pending.size() <= flank+span;
        auto stop = src.begin()+std::min(end, pos+flank+(small ? span : 64));
        auto q = std::search(src.begin()+pos, stop, right, pending.end());
        if (q == stop || std::search(q+1, stop, right, pending.end()) != stop) return;
        if (run >= flank && small) {
            Ids old(src.begin()+pos, q), replacement(pending.begin(), right);
            if (!old.empty()) learn(old, replacement);
            else {
                // An insertion needs a stable neighbour. Try both orientations.
                assert(!replacement.empty());
                learn(old, replacement, src[pos-1], -1);
                learn(old, replacement, -1, src[pos]);
            }
        }
        // The first token after an insertion belongs to that observation.
        pos = int(q-src.begin())+1;
        run = 1;
        while (run < flank) matched();
        pending.clear();
    }

    // Keep Maya's proposed width, match score and raw prefix. Only replace
    // the tail at a learned change in a copy aligned with the original file.
    int propose(Ids& buf, int made, int match) const {
        if (!pending.empty() || run < flank || match < flank || pos+made > end || rules.empty()) return -1;
        for (int i = 0; i < made; ++i) {
            int p = pos+i;
            if (buf[i] != src[p]) break;
            for (const auto& r : rules) {
                if (r.hits < evidence || !applies(r,p)) continue;
                int next = p+int(r.old.size());
                int n = std::min(int(r.replacement.size()), made-i);
                if (next+made-i-n > end) continue;
                std::copy_n(r.replacement.begin(), n, buf.begin()+i);
                std::copy_n(src.begin()+next, made-i-n, buf.begin()+i+n);
                assert(buf[i] != src[p]);
                return i;
            }
        }
        return -1;
    }
};

#endif

// All arms share only the immutable prompt and the stream of verified tokens.
// Each freezes the entire draft before the first verification row can be read.
struct Trial {
    Lookup d;
    const int initial;
#if DS4_TEST_REWRITE186 == 1
    const int step;
    const bool original;
    Trial(const Ids& prompt, int budget, int fallback, int mode, int first = -1)
        : d(3, 16, prompt.size()+budget+32), initial(int(prompt.size()) + (first >= 0)),
          step(fallback), original(mode == 0) {
        d.start(prompt);
        if (mode == 2) d.arm186(129280, 1);
        assert(d.anchor135() && d.use186 == (mode == 2));
        if (first >= 0) d.sfx.append(first);
    }
#else
    Rewrite edit;
    const int step;
    const bool anchor;
    Trial(const Ids& prompt, int source_size, int budget, int fallback, bool anchored, int threshold)
        : d(3, 16, prompt.size()+budget+32), initial(int(prompt.size())), edit{prompt,source_size,threshold},
          step(fallback), anchor(anchored) { d.start(prompt); }
#endif
    int j = 0, plain = 0, n = 0, at = -1;
    bool gate = false;
    int rounds = 0, lookups = 0, offered = 0, kept = 0, units = 0, rows = 0;
    int changed = 0, used = 0, hit = 0, miss = 0;

    void propose(int room) {
        if (j) return;  // Still verifying the previous window.
#if DS4_TEST_REWRITE186 == 1
        const int cap = std::min(15, room-1);
        int made = original ? d.sfx.propose(cap, d.buf.data()) : d.propose(cap);
        int match = d.sfx.last_match();
        at = d.edit186.at;
#else
        int made = d.sfx.propose_anchored(std::min(15,room-1), d.buf.data(), anchor ? &d.anchor : nullptr);
        int match = d.sfx.last_match();
        at = edit.evidence ? edit.propose(d.buf, made, match) : -1;
#endif
        changed += at >= 0;
        // Same policy and perfect alternative as 180. choose() is read-only.
        plain = std::min(room,step);
        bool trust = step > 1 && d.draft_ms > 0 && made && d.policy.trust(d.t_mtp,made,match);
        if (!trust) {
            d.t_mtp = plain;
            d.draft_ms = 1;
        }
        gate = !trust && step > 1;
        auto pick = d.policy.choose(d.t_mtp,made,match);
        n = pick.lookup ? pick.t-1 : 0;
        assert(0 <= n && n <= made);
    }

    void verify(int32_t token) {
        if (!j && n && gate && d.buf[0] != token) n = 0;
        if (!j && n) {
            ++lookups;
            offered += n;
            used += at >= 0 && at < n;
        }
        // Only the verifier advances history. A mismatch or bonus row
        // ends a lookup. A plain alternative commits exactly 'plain' rows.
        const bool ok = j < n && d.buf[j] == token;
        if (j < n && j == at) {
            if (ok) ++hit;
            else ++miss;
        }
        kept += ok;
        d.sfx.append(token);
#if DS4_TEST_REWRITE186 != 1
        if (edit.evidence) edit.observe(token);
#endif
        if (ok || (!n && j+1 < plain)) { ++j; return; }
        static const maya::spec::DraftPolicy prior(16);
        const int width = n ? n+1 : plain;
#if DS4_TEST_REWRITE186 == 1
        if (n) d.edit186.note(n, j, false);
#endif
        const double cost = prior.cost_ms(width);
        units += int(20*cost+0.5);
        rows += width;
        d.policy.observe(n > 0,width,j,d.sfx.last_match(),cost);
        ++rounds;
        j = 0;
    }

    void report(int tokens) const {
        assert(!j && int(d.sfx.size()) == initial+tokens);
#if DS4_TEST_REWRITE186 == 1
        assert(int(d.edit186.changed) == changed && int(d.edit186.used) == used &&
               int(d.edit186.hit) == hit && int(d.edit186.miss) == miss);
#endif
        std::cout << tokens << ' ' << rounds << ' ' << lookups << ' ' << offered << ' ' << kept
                  << ' ' << d.anchor.recovered << ' ' << units << ' ' << rows << ' ' << changed
                  << ' ' << used << ' ' << hit << ' ' << miss << '\n';
    }
};

#if DS4_TEST_REWRITE186 == 1
#include "maya_rewrite186_test.hpp"
int main(int argc, char** argv) {
    if (argc == 2 && !std::strcmp(argv[1], "--test")) return test_lookup186();
    const bool prefilled = argc == 2 && !std::strcmp(argv[1], "--prefilled");
    assert(argc == 1 || prefilled);
#else
int main() {
#endif
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    int m, s, n;
    while (std::cin >> m >> s >> n) {
        assert(0 < s && s <= m && n > 0);
        Ids prompt(m);
        for (auto& i : prompt) std::cin >> i;
#if DS4_TEST_REWRITE186 == 1
        int first = -1;
        if (prefilled) {
            std::cin >> first;
            assert(first >= 0 && first < 129280 && n > 1);
            --n;
        }
#endif
        std::vector<Trial> arms;
        arms.reserve(18);
        for (int step : {1,3,5})
#if DS4_TEST_REWRITE186 == 1
            for (int mode = prefilled ? 0 : 1; mode < 3; ++mode)
                arms.emplace_back(prompt, n, step, mode, first);
#else
            for (bool anchor : {false,true})
                for (int threshold : {0,2,3})
                    arms.emplace_back(prompt, s, n, step, anchor, threshold);
#endif
        for (int room = n; room > 0; --room) {
            for (auto& trial : arms) trial.propose(room);
            int32_t token;
            std::cin >> token;
            assert(std::cin);
            for (auto& trial : arms) trial.verify(token);
        }
        for (auto& trial : arms) trial.report(n);
    }
}
