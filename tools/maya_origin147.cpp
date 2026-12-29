// CPU fixture for maya_origin147.py. Only the model and clock are simulated.
// The lookup, policy, round and serial observation sites come from the pinned build.
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>
#include "maya/spec/draft_policy.hpp"
#include "maya/spec/suffix_drafter.hpp"

using Seq = std::vector<int>;
double now_ms() {
    static double t = 0;
    return ++t;
}

namespace maya::ds4 {
struct Model {
    Seq context, draft_input, verified;
    int accept = 0, calls = 0;
    bool sampled = false, fail = false, tree = false, alternate = false;
    const Seq& tokens() const { return context; }
    int pos() const { return (int) context.size(); }
    int draft_block() const { return 5; }
    int verify_max() const { return 16; }
    bool drafts_sampled() const { return sampled; }
    bool has_tree_draft() const { return false; }
    bool last_verify_was_tree() const { return tree; }
    int last_verify_T() const { return (int) verified.size() + 1 + tree; }
    void set_tree_lookup(const int*, int, int) { alternate = true; }
    bool step(int, bool, std::string&) { return true; }
    int sample(float, float, int, float, uint64_t, uint64_t) { return 99; }
    bool draft(int, Seq& d, std::vector<float>& c, std::string&, float, float, int, float, uint64_t,
               uint64_t, int, float, float, int) {
        ++calls;
        d = draft_input;
        c.assign(d.size(), 1);
        return true;
    }
    bool verify(int, const Seq& d, float, float, int, float, uint64_t, uint64_t, int& a, int& next,
                std::string&, Seq* = nullptr, int = 0) {
        verified = d;
        assert(accept >= 0 && accept <= (int) d.size());
        a = accept;
        next = 99;
        return !fail;
    }
};
}  // namespace maya::ds4

#include "round.inc"

enum Mode { Alone, Beside, Trusted, Sampled, Disagree, Empty, Disabled, Absent,
            Plain, Miss, Extension, Tree, Failed, Cancel, Periodic, Tie, Longer, Anchor, Twice };

Seq sequence(int n) {
    Seq x(n);
    std::iota(x.begin(), x.end(), 0);
    return x;
}

// Reuse the engine-level lookup across spans. Give the real policy a cheap width
// so it often shortens a 15-position proposal before the first boundary crossing.
void span(Lookup& lookup, Mode mode, int v, int a, int prompt_part, bool recovered = false) {
    maya::ds4::Model m;
    Lookup* lk = mode == Absent ? nullptr : &lookup;
    struct { int lookup; } r{mode == Disabled ? 0 : -1};
    const bool spec = mode == Beside || mode == Trusted || mode == Sampled || mode == Disagree ||
                      mode == Empty || mode == Tree || mode == Extension;
    const bool use = mode == Alone || mode == Beside || mode == Trusted || mode == Periodic ||
                     mode == Tie || mode == Longer || mode == Anchor || mode == Twice || mode == Cancel;
    Seq h = sequence(30);
    for (int i = 0; i < 12; ++i) h.push_back(i);
    int src = 12, boundary = src + prompt_part, room = 16;
    if (mode == Periodic) {
        h.assign(9, 4);
        src = boundary = 8;  // the continuation is the current token
    } else if (mode == Tie || mode == Longer) {
        // Both prior matches have the same continuation. Only the winning offset distinguishes them.
        h = {8,1,2,3,6,7,10,1,2,3,6,7,11,8,1,2,3};
        if (mode == Tie) h[13] = 9;
        src = mode == Tie ? 10 : 4;
        boundary = 7;
        room = 3;
    } else if (mode == Extension) {
        h = {1,2,3,4,5,6,7,8,9,1};
        boundary = 9;
    } else if (mode == Twice) {
        h[21] = 10;
        h[22] = 11;
        h[23] = 99;
    } else if (mode == Miss) {
        h = sequence(21);
    } else if (mode == Plain) {
        room = 1;
    } else if (mode == Anchor) {
        h = sequence(32);
        boundary = 32;
        for (int i = 0; i < 5; ++i) h.insert(h.end(), {40+i,13,14,15,50+i});
        src = recovered ? 16 : (int) h.size() - 1;
        for (int i = 0; i < 16; ++i) h.push_back(i);
        room = 3;
    }
    m.context.assign(h.begin(), h.begin() + boundary);
    lookup.policy = maya::spec::DraftPolicy(16);
    lookup.policy.observe(false, 1, 0, 0, 5);
    for (int i = 0; i < 6; ++i) lookup.policy.observe(true, v+1, v, 12, 0.01);
    lookup.draft_ms = 1;
    lookup.t_mtp = 1;
    lookup.trust_req = mode == Trusted;
    m.accept = a;
    m.sampled = mode == Sampled;
    m.tree = mode == Tree;
    m.fail = mode == Failed;
    if (mode == Extension) m.draft_input = {2,3,4};
    else if (mode != Empty) m.draft_input = {mode == Disagree ? 88 : h[src]};

#include "start.inc"
    if (lk) {
        int stop = (int) h.size() - (mode == Anchor ? 8 : 0);
        lk->sfx.append(h.data() + boundary, stop - boundary);
        if (mode == Anchor) {
#ifdef WITH_ANCHOR
            assert(lk->propose(7) == 7);
#else
            assert(lk->sfx.propose(7, lk->buf.data()) == 7);
#endif
            lk->sfx.append(h.data() + stop, 8);
        }
    }
    unsigned long long counter = 0;
    const char* finish = mode == Cancel ? "cancel" : "length";
    for (int i = 0; i < (mode == Twice ? 2 : 1); ++i) {
        Seq got;
        std::string err;
        int off, acc;
        if (!round(m, h.back(), room, spec, 0.5f, 0, 1, 1, 0, 0, counter, got, off, acc, err,
                   0, r.lookup == 0 ? nullptr : lk)) {
            assert(mode == Failed && !m.verified.empty());
            finish = "cancel";
            break;
        }
#include "record.inc"
        assert(mode != Failed && m.calls == (spec && mode != Trusted));
        assert(m.alternate == (mode == Disagree));
        assert(acc == a && got.size() == size_t(a+1) && got.back() == 99);
        assert(counter == (unsigned long long) (i+1)*(a+1));
        assert(std::equal(got.begin(), got.end()-1, m.verified.begin()));
        if (use) {
            assert(off == v && m.verified == Seq(h.begin()+src, h.begin()+src+v));
        } else if (mode == Sampled || mode == Disagree) {
            assert(off == 1 && m.verified == m.draft_input);
        } else if (mode == Extension) {
            assert(off == 7 && m.verified == Seq(h.begin()+1, h.begin()+8));
        } else if (mode == Tree) {
            assert(off == v+1);
        } else {
            assert(off == 0 && m.verified.empty());
        }
        if (mode == Twice && !i) {
            // The next bonus token completes a different suffix in the generated part.
            assert(a == 0);
            h.push_back(got.back());
            lk->sfx.append(h.back());
            src = 24;
        }
    }
#ifdef WITH_ANCHOR
    if (mode == Anchor) assert(lookup.anchor.recovered == size_t(recovered));
#endif
#include "report.inc"
    assert(lk_w == (mode == Twice ? 2 : int(use || mode == Tree)));
    assert(lk_o == lk_w*v && lk_a == lk_w*a);
    assert(!lk || lk->trusted - lk_t0 == (mode == Trusted));
}

int main(int argc, char**) {
    Lookup lookup(3, 16, 256);
    for (int v = 1; v <= 15; ++v)
        for (int p = 0; p <= v; ++p)
            for (int a = 0; a <= v; ++a) span(lookup, Alone, v, a, p);
    span(lookup, Beside, 4, 3, 2);
    span(lookup, Trusted, 5, 1, 3);
    span(lookup, Periodic, 1, 1, 0);
    span(lookup, Tie, 2, 1, 0);
    span(lookup, Longer, 2, 1, 2);
    span(lookup, Anchor, 2, 2, 0, argc > 1);
    span(lookup, Twice, 3, 0, 3);
    for (Mode mode : {Sampled, Disagree, Empty, Plain, Miss, Extension, Disabled, Absent, Tree, Failed, Cancel})
        span(lookup, mode, 4, 0, 2);
}
