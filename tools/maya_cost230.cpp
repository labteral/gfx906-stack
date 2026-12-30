// Run the two host hooks from the pinned source with a simulated worker.
#include "maya_cost230.hpp"
#include <atomic>
#include <cassert>
#include <limits>
#include <string_view>
#include <vector>

using namespace maya::ds4;
using cost230::Pending;
using cost230::U;

struct Harness {
    cost230::Recorder cost_log230;
    struct Layer { bool mtp=false; int k_exp=6, n_exp=384; } l;
    struct Cls { int fmt230; } ln_cls[2]{{1},{2}};
    bool cache123=true, hon=false, dsk=false, rsk=false;
    std::vector<int> rank131{1};
    struct Job {
        unsigned seq{};
        int n{};
        Cls* cls{};
        bool warm=true;
        std::atomic<unsigned> bad{0};
        double t0{}, t_done{};
    } ln_job;
    std::atomic<bool> ln_no_done{false};

    void answer(Pending p, int li=3) {
        const int lc=p.fmt-1, T=p.width, nslots=p.slots;
        const unsigned next=p.seq;
        const double cpu_begin230=p.start;
        const bool cpu_warm230=p.warm;
        struct { int n_cpu,n_s; bool warm; double c_ms; }
            lt{p.entries,p.pulls,p.warm && p.slots==p.entries,p.duration};
#include "answer.inc"
    }

    void done(Pending p, double start, double end, bool warm=true) {
        ln_job.seq=p.seq;
        ln_job.n=p.pulls;
        ln_job.cls=p.fmt ? &ln_cls[p.fmt-1] : nullptr;
        ln_job.warm=warm;
        ln_job.t0=start;
        ln_job.t_done=end;
#include "complete.inc"
    }
};

static void errors() {
    Harness h;
    auto& r=h.cost_log230;
    r.enabled=true;
    r.table.reset(new cost230::Row[r.bins]{});
    const Pending p{44,1,1,3,3,2,true,101,2};
    const double inf=std::numeric_limits<double>::infinity();
    const double nan=std::numeric_limits<double>::quiet_NaN();
    h.done(p,100,102);
    h.l.mtp=true;
    h.answer(p);
    h.l.mtp=false;
    h.answer(p,40);
    assert(!r.visits && !r.pending.seq);
    for (int i=0; i<24; ++i) {
        auto q=p, j=p;
        double start=100, end=102;
        h.l.k_exp=6;
        h.l.n_exp=384;
        h.hon=h.rsk=h.dsk=false;
        h.cache123=true;
        h.ln_job.bad=0;
        h.ln_no_done=false;
        switch (i) {
            case 0: ++j.seq; break;
            case 1: ++j.pulls; break;
            case 2: ++j.fmt; break;
            case 3: j.fmt=0; break;
            case 4: h.ln_job.bad=1; break;
            case 5: h.ln_no_done=true; break;
            case 6: end=start; break;
            case 7: start=nan; break;
            case 8: end=inf; break;
            case 9: end=60101; break;
            case 10: q.duration=0; break;
            case 11: q.start=inf; break;
            case 12: q.duration=nan; break;
            case 13: q.start=60200; break;
            case 14: q.seq=0; break;
            case 15: q.width=17; break;
            case 16: q.slots=4; break;
            case 17: q.pulls=17; break;
            case 18: h.hon=true; break;
            case 19: h.rsk=true; break;
            case 20: h.dsk=true; break;
            case 21: h.cache123=false; break;
            case 22: h.l.k_exp=7; break;
            case 23: h.l.n_exp=256; break;
        }
        h.answer(q);
        h.done(j,start,end);
        assert(!r.pending.seq && r.invalid==U(i+1));
    }
    r.record(p);
    r.record(p);
    assert(r.pending.seq==p.seq && r.invalid==25);
    for (int i=0; i<r.bins; ++i) assert(!r.table[i].count);
}

int main() {
    Harness h;
    auto& r=h.cost_log230;
    r.start();
    const char* setting=std::getenv("DS4_TEST_COST230");
    assert(r.enabled==(setting && std::string_view(setting)=="1"));
    if (!r.enabled) {
        h.answer({1,1,1,3,3,2,true,101,2});
        assert(!r.table && !r.visits);
        r.finish();
        return 0;
    }
    assert(r.table);
    errors();
    unsigned seq=0;
    U groups=0;
    constexpr U ms=1000000;
    for (int f=1; f<=2; ++f) for (int w=1; w<=16; ++w)
    for (int c=0; c<=6*w; ++c) for (int s=0; s<=std::min(16,6*w-c); ++s)
    for (int reuse=0; reuse<=1; ++reuse) {
        if (!c && !s) continue;
        const int slots=reuse ? std::min(c*std::min(w,8),6*w-s) : c;
        if (reuse && slots<=c) continue;
        auto& row=r.table[r.index(f,w,c,s,reuse)];
        assert(row.count==0);
        ++groups;
        const bool pair=c && s;
        // Transfer ends before, after, with or entirely before the CPU interval.
        for (double end : {102.,104.,103.,100.5}) {
            Pending p{++seq,f,w,c,slots,s,true,101.,2.};
            h.answer(p);
            if (s) {
                assert(r.pending.seq==seq);
                h.done(p,100,end);
            }
            assert(!r.pending.seq && !r.invalid);
            if (!pair) break;
        }
        assert(row.count==(pair ? 4 : 1) && row.picks==row.count*slots);
        assert(row.cpu==(c ? 2*ms*row.count : 0));
        assert(row.transfer==(pair ? 9*ms+ms/2 : s ? 2*ms : 0));
        assert(row.overlap==(pair ? 5*ms : 0) && row.span==(pair ? 13*ms : 2*ms));
        assert(row.cpu_last==(pair ? 2 : 0) && row.transfer_last==(pair ? 1 : 0));
    }
    h.answer({++seq,1,1,0,0,0,true,0,0});
    h.answer({++seq,1,1,1,1,0,false,101,2});
    Pending q{++seq,2,1,3,3,2,true,101,2};
    h.answer(q);
    h.done(q,100,102,false);
    q.seq=++seq;
    h.answer(q);
    assert(r.visits==seq && !r.invalid && r.empty==1 && r.excluded==2 && r.pending.seq==seq);
    r.finish();
    std::printf("%u %llu\n",seq,groups);
}
