// Build with maya_anchor135.py against the actual Maya lookup and suffix code.
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <random>
#include <vector>
#include "maya/spec/draft_policy.hpp"
#include "maya/spec/suffix_drafter.hpp"
#include "lookup.inc"

using Ids = std::vector<int32_t>;

// Experiment 180 is confined to this replay. The target row occupies one
// position. A complete block therefore has 7, 11 or 15 draft tokens.
struct Ramp {
    int cap = 7;
    void observe(int offered, int kept) {
        assert(0 <= kept && kept <= offered && offered <= cap);
        if (kept < offered) cap = 7;
        else if (offered == cap) cap = std::min(cap+4,15);
    }
};

int propose(Lookup& d, int cap) {
#ifdef ORIGINAL
    return d.sfx.propose(cap, d.buf.data());
#else
    return d.propose(cap);
#endif
}

#ifndef ORIGINAL
void boundaries(bool enabled) {
    Ramp r;
    r.observe(6,6); assert(r.cap == 7);
    r.observe(7,7); assert(r.cap == 11);
    r.observe(7,7); assert(r.cap == 11);
    r.observe(11,11); assert(r.cap == 15);
    r.observe(15,15); assert(r.cap == 15);
    r.observe(14,13); assert(r.cap == 7);
    r.observe(7,0); assert(r.cap == 7);
    assert(Lookup::anchor135() == enabled);
    Lookup d(3, 16, 512);
    // The true source of the second suffix has fallen out of the four-way slot.
    Ids seq{8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25};
    Ids prompt = seq;
    for (int i = 1; i <= 5; ++i)
        prompt.insert(prompt.end(), {100+i, 21,22,23, 200+i});
    for (int edited : {0, 1}) {
        d.start(prompt);
        assert(!d.anchor.size && !d.anchor.gap && !d.anchor.recovered);
        d.sfx.append(seq.data(), 8);
        assert(propose(d, 7) == 7 && d.sfx.last_match() == 8);
        Ids add(seq.begin()+8, seq.begin()+16);
        if (edited) ++add[2];
        d.sfx.append(add.data(), add.size());
        assert(propose(d, 1) == 1);
        assert(d.buf[0] == (enabled && !edited ? 24 : 205));
        assert(d.anchor.recovered == size_t(enabled && !edited));
        assert(propose(d, 0) == 0 && !d.anchor.gap);
    }
    // A longer anchor must never shorten the best match, invent a token,
    // exceed the cap, or replace a normal match of equal length.
    std::mt19937 rng(135);
    for (int run = 0; run < 128; ++run) {
        Ids h;
        d.start(h);
        for (int step = 0; step < 100; ++step) {
            int advance = 1 + rng()%20;
            size_t gap = h.empty() ? 0 : 1 + rng()%h.size();
            while (advance--) {
                int t = gap && rng()%10 ? h[h.size()-gap] : int(rng()%5);
                h.push_back(t);
                d.sfx.append(t);
            }
            int cap = int(rng()%17)-1;
            int32_t ref[16]{};
            const int k = d.sfx.propose(cap, ref);
            const int len = d.sfx.last_match();
            const int n = propose(d, cap);
            assert(n >= 0 && n <= std::max(cap, 0));
            assert(d.sfx.last_match() >= len);
            if (!enabled || d.sfx.last_match() == len) {
                assert(n == k && d.sfx.last_match() == len);
                assert(std::equal(ref, ref+k, d.buf.begin()));
            } else {
                const size_t p = h.size()-d.anchor.gap;
                assert(n && d.sfx.last_match() >= 8 && p+n <= h.size());
                assert(std::equal(d.buf.begin(), d.buf.begin()+n, h.begin()+p));
                assert(std::equal(h.end()-d.sfx.last_match(), h.end(), h.begin()+p-d.sfx.last_match()));
            }
        }
    }
}
#endif

// Teacher-forced text replay. The fallback always commits a fixed number
// of correct tokens. A lookup round spends 1 + offered rows even on a miss.
void replay(const Ids& prompt, const Ids& expected, int fallback, int cap, bool policy = false) {
    Lookup d(3, 16, prompt.size()+expected.size()+32);
    const maya::spec::DraftPolicy prior(16);
    d.start(prompt);
    size_t i = 0, rounds = 0, offered = 0, kept = 0, lookups = 0, recovered = 0;
    size_t units = 0;
    Ramp ramp;
    while (i < expected.size()) {
        const size_t remaining = expected.size()-i;
        const int made = propose(d, (int) std::min<size_t>(cap ? cap : ramp.cap, remaining-1));
        size_t commit = std::min<size_t>(remaining, fallback);
        int n = made >= fallback && d.sfx.last_match() >= 8 ? made : 0;
        if (policy) {
            // In the lookup-only case the alternative is one plain target row.
            // A wider synthetic alternative proposes the correct next tokens.
            // Consult it only at the CLI's first-draft agreement check.
            const int match = d.sfx.last_match();
            const bool trust = fallback > 1 && d.draft_ms > 0 && made && d.policy.trust(d.t_mtp,made,match);
            if (!trust) {
                d.t_mtp = int(commit);
                d.draft_ms = 1;
            }
            n = 0;
            if (made && (trust || fallback == 1 || d.buf[0] == expected[i])) {
                const auto pick = d.policy.choose(d.t_mtp,made,match);
                if (pick.lookup) n = pick.t-1;
            }
            assert(n <= made);
        }
        if (n) {
            int k = 0;
            while (k < n && d.buf[k] == expected[i+k]) ++k;
            commit = k+1;
            ++lookups;
            offered += n;
            kept += k;
            if (!cap) ramp.observe(n,k);
        }
        const int width = n ? n+1 : int(commit);
        const double cost = prior.cost_ms(width);
        const int scaled = int(20*cost+0.5);
        assert(scaled > 0 && scaled/20.0 == cost);
        units += scaled;
        if (policy) d.policy.observe(n > 0,width,int(commit)-1,d.sfx.last_match(),cost);
        ++rounds;
        d.sfx.append(expected.data()+i, commit);
        i += commit;
    }
#ifndef ORIGINAL
    recovered = d.anchor.recovered;
#endif
    assert(i == expected.size() && d.sfx.size() == prompt.size()+i);
    std::cout << i << ' ' << rounds << ' ' << lookups << ' ' << offered
              << ' ' << kept << ' ' << recovered;
#ifdef CHECK_RAMP180
    std::cout << ' ' << units;
#else
    (void) units;
#endif
    std::cout << '\n';
}

int main(int argc, char** argv) {
#ifndef ORIGINAL
    if (argc == 2) { boundaries(std::atoi(argv[1]) == 1); return 0; }
#endif
    int m, n;
    while (std::cin >> m >> n) {
        assert(m > 0 && n > 0);
        Ids a(m), b(n);
        for (auto& i : a) std::cin >> i;
        for (auto& i : b) std::cin >> i;
        assert(std::cin);
        for (int fallback : {1, 3, 5}) {
            for (int cap : {7, 15}) replay(a, b, fallback, cap);
#ifdef CHECK_RAMP180
            for (int cap : {11, 0}) replay(a, b, fallback, cap);
            for (int cap : {7, 15, 11, 0}) replay(a, b, fallback, cap, true);
#endif
        }
    }
}
