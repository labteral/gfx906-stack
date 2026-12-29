// Real serial round, suffix lookup and policy. Model and clock are deterministic.
#include "maya_round_fixture.hpp"
#include "round.inc"

enum Mode { DS, Plain, Dropped, Beside, Trusted, Alone, Empty, Tree, Cancel, Failed, Extended };

void span(Mode mode, int pos, int v, int a) {
    maya::ds4::Model m;
    Lookup lookup(3, 16, 256);
    Lookup* lk = nullptr;
    if (mode == Alone || mode == Trusted || mode == Beside || mode == Extended) {
        lk = &lookup;
        Seq history(30);
        std::iota(history.begin(), history.end(), 0);
        for (int i = 0; i < 12; ++i) history.push_back(i);
        if (mode == Extended) history = {1,2,3,4,5,6,7,8,9,1};
        lk->start(history);
        lk->policy.observe(false, 1, 0, 0, 5);
        for (int i = 0; i < 6; ++i) lk->policy.observe(true, v+1, v, 12, 0.01);
        lk->draft_ms = 1;
        lk->trust_req = mode == Trusted;
        m.draft_input = mode == Extended ? Seq{2,3,4} : Seq{12};
    } else {
        m.draft_input.assign(v, 12);
        for (int j = 0; j < v; ++j) m.confidences.push_back((float) ((j+a)%11) / 10);
    }
    m.context.resize(pos);
    m.accept = a;
    m.tree = mode == Tree;
    m.fail = mode == Failed;

    struct {
        float conf, temperature = 0, top_p = 1;
        int top_k = 1;
        float min_p = 0;
        unsigned long long seed = 0;
        float cum = 0;
        int lookup = 1;
    } r{mode == Dropped ? 1.0f : 0.0f};
    const int room = 16, tok = 11;
    const bool try_spec = mode != Alone && mode != Plain;
    const float conf_min = 0;
    DraftCost* dc = nullptr;
    const char* finish = mode == Cancel ? "cancel" : "length";
    unsigned long long counter = 0;
    RoundCount142 counts142;
    std::string err;
    long long produced = 1, offered = 0, kept = 0;
#include "init156.inc"
    const double t1 = now_ms();
    for (int i = 0; i < (mode == Empty ? 0 : mode == DS ? 2 : 1); ++i) {
        Seq got;
        int off, acc;
#include "call156.inc"
            assert(mode == Failed);
            finish = "cancel";
            break;
        }
        assert(acc == a && off == (mode == Dropped || mode == Plain ? 0 : mode == Tree ? v + 1 : v));
        assert(got.size() == (size_t) a+1 && got.back() == 99);
        assert(counter == (unsigned long long) (i+1)*(a+1));
        assert(std::equal(got.begin(), got.end()-1, m.verified.begin()));
        counts142.record(off);
        produced += acc + 1;
        offered += off;
        kept += acc;
    }
    assert(mode != Trusted || (m.calls == 0 && lk->trusted == 1));
    const auto lk_w = lookup.windows, lk_o = lookup.offered, lk_a = lookup.accepted, lk_t0 = 0LL;
    counts142.report(produced, offered, kept, now_ms() - t1, m.calls, 0, 0);
#include "report156.inc"
}

int main(int argc, char**) {
    if (argc > 1) {
        for (Mode mode : {Tree, Cancel, Failed}) span(mode, 8192, 4, 0);
        span(Extended, 1, 7, 0);
        return 0;
    }
    for (int p : {0, 8191, 8192, 65535, 65536})
        for (int v = 1; v <= 15; ++v)
            for (int a = 0; a <= v; ++a) span(DS, p, v, a);
    span(Plain, 0, 0, 0);
    span(Dropped, 8192, 2, 0);
    span(Beside, 8192, 4, 3);
    span(Trusted, 65536, 5, 1);
    span(Alone, 0, 4, 0);
    span(Empty, 0, 0, 0);
}
