#define DS4_TEST_ACK177 1
#include "maya_fetch_sim.hpp"

struct Host {
    struct Layer { int k_exp = 6, n_exp = 384, nm = 1; bool mtp = false, helper_tab = false; };
    struct LaneDev { bool direct = false, integrated = false; };
    struct Class { bool ack177 = false; };
    std::array<Class,1> ln_cls{};
    struct { int seqs = 1; } o;
    struct { int nl = 40, n_mtp = 3; } g;
    struct { int n = 0; } ln_job;
    bool cache123 = true, store = false, graphs_on = false, ln_zc = true, ln_zc_all_live = false, ln_pool = true;
    std::vector<int> rank131{1};
    std::atomic<bool> ln_no_done{false};
    int ln_readers = 1, drained = 0;
    void lane_wait() { ++drained; ln_job.n = 0; }
#include "launch.inc"
};

static void guards(bool on) {
    Host h;
    h.start();
    Host::Layer l;
    Host::LaneDev d;
    auto mode = [&](int lc = 0, bool normal = true) { return h.copy177(l,d,lc,normal); };
    assert(h.armed177 == on);
    for (int n = 0; n < 256; ++n) assert(mode() == (on ? 2 : 1));
    h.audit177 = false;
    assert(mode(-1) == 1 && mode(1) == 1 && mode(0,false) == 1);
    d.direct = true;
    assert(mode() == 0);
    d.direct = false;
    for (auto *v : {&h.store,&h.graphs_on,&h.ln_zc,&h.ln_zc_all_live,&l.mtp,&l.helper_tab,
                    &d.integrated,&h.ln_cls[0].ack177}) {
        *v = !*v;
        assert(mode() == 1);
        *v = !*v;
    }
    for (int* v : {&l.nm,&l.k_exp,&l.n_exp}) {
        ++*v;
        assert(mode() == 1);
        --*v;
    }
    h.ln_no_done = true;
    assert(mode() == 1);
    h.ln_job.n = 1;
    h.drain();
    h.drain();
    assert(h.drained == int(on));
    for (int* v : {&h.ln_readers,&h.o.seqs,&h.g.nl,&h.g.n_mtp}) {
        ++*v; h.start();
        assert(!h.ln_cls[0].ack177);
        --*v;
    }
    h.cache123 = false; h.start();
    assert(!h.ln_cls[0].ack177);
    h.cache123 = true;
    h.rank131.clear(); h.start();
    assert(!h.ln_cls[0].ack177);
    for (const char* bad : {"", "01", "1 ", "2", "-1"}) {
        assert(setenv("DS4_TEST_ACK177",bad,1) == 0);
        h.start();
        assert(!h.armed177);
    }
}

int main() {
    bool on = std::getenv("DS4_TEST_ACK177")[0] == '1';
    guards(on);
    const int reference = on ? 1 : 0;
    const Totals a = exercise<false>(reference);
    const Totals b = exercise<true>(reference);
    assert(a.cases == b.cases && a.bytes == b.bytes && a.failed == b.failed);
    assert(!a.early && !b.early && a.barriers == b.barriers);
    std::printf("PASS  copy %d baseline and candidate %u schedules each, %zu bytes checked per arm, %u failed slots\n",
                reference,b.cases,b.bytes,b.failed);
    if (on) {
        const Totals c = exercise<true>(2);
        assert(c.cases == b.cases && c.bytes == b.bytes && c.failed == b.failed);
        assert(c.early && c.barriers < b.barriers);
        std::printf("PASS  %u mode 2 schedules, %u early slots, %zu -> %zu block barriers, no early done\n",
                    c.cases,c.early,b.barriers,c.barriers);
    }
}
