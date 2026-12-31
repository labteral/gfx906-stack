// Compare the two public Maya CPU schedules on generated, resident weights.
#include <array>
#include "host.inc"
#ifdef NDEBUG
#error "bands313 requires assertions"
#endif

struct Checked313 : Host {
#ifndef MAYA_REAL_IQ
    std::array<std::atomic<int>,F0+E0> counts{};
    std::atomic<int> gates{0},downs{0};
    void visit(bool gate, int lo, int hi) {
        assert(0<=lo && lo<hi && hi<=(gate?F0:E0));
        for (int j=lo; j<hi; ++j) counts[(gate?0:F0)+j].fetch_add(1,std::memory_order_relaxed);
        (gate ? gates : downs).fetch_add(1,std::memory_order_relaxed);
    }
#endif
};
struct Before : Checked313 {
#include "original.inc"
};
struct After : Checked313 {
#include "variant.inc"
};

struct Test313 {
    static constexpr int stride=E0+16;
    std::vector<uint8_t> matrices[2][3];
    std::vector<float> x = std::vector<float>(kWin*stride);
    unsigned seed=313141u;
    unsigned next() { return seed=1664525u*seed+1013904223; }
    int td, cases=0, changed=0, outputs=0, saved=0;
    explicit Test313(int down):td(down) {
        for (auto& f:x) f=(int(next()>>16)-32768)/32768.f;
        std::fill_n(x.data(),stride,0.f);
        for (auto& mat:matrices) {
            for (int i=0;i<3;++i) {
                size_t block=i==2 && td==16 ? 66 : 50;
                auto& w=mat[i];
                w.resize(size_t(E0)*F0/256*block);
                for (auto& v:w) v=next()>>24;
                for (size_t j=0;j<w.size();j+=block) {
                    const uint16_t scale=0x1400u+(next()>>21);
                    std::memcpy(&w[j],&scale,2);
                }
            }
        }
    }

    void compare(Pool& pool,bool active,int token,const std::string& guard="") {
        Layer l;
        l.ram.assign(384,-1);
        l.lay[2]=td;
        if (guard=="draft") l.il=40;
        if (guard=="last") l.il=39;
        const int ne=guard=="many" ? 2 : 1;
        std::vector<LaneEnt> ents(ne);
        int slots=0;
        for (int j=0;j<ne;++j) {
            auto& e=ents[j];
            e.e=383-j;
            e.slot0=slots;
            e.n=guard=="multi"?2:1;
            for (int t=0;t<e.n;++t) e.tok[t]=(token+t+j)%kWin;
            slots+=e.n;
            if (guard!="missing") l.ram[e.e]=j;
            if (guard=="missing" || guard=="source")
                for (int r=0;r<3;++r) e.src[r]=matrices[j][r].data();
        }
        Before a;
        After b;
        const int ord[2]={0,1};
        auto run=[&](auto& m) {
            m.pools={&pool};
            m.down_size=td==16 ? 66 : 50;
            m.copy_mode=guard!="uncopied";
            m.store=guard=="store";
            m.o.seqs=guard=="concurrent"?2:1;
            m.g.lim=token%2 ? 1.5f : 0.f;
            if (guard=="second_card") m.devs.push_back(1);
            if (guard=="geometry") ++m.g.nl;
            for (int j=0;j<ne;++j)
                for (int r=0;r<3;++r) m.resident[ents[j].e][r]=matrices[j][r].data();
            m.c_xh.assign((kWin+slots+1)*E0,sentinel);
            m.c_xhd.assign((slots+1)*F0,sentinel);
            m.c_yd.assign((slots+1)*E0,sentinel);
            m.cpu_experts_iq(l,x.data(),ents,stride,guard=="order" ? ord : nullptr);
        };
        run(a);
        run(b);
        assert(same(a.c_xh,b.c_xh) && same(a.c_xhd,b.c_xhd) && same(a.c_yd,b.c_yd));
        const int passes=std::getenv("DS4_CPU_FLOW_CHECK") ? 2 : 1;
        if (active) {
            assert(a.jobs==116*passes+1 && b.jobs==100*passes+1);
        } else assert(a.jobs==b.jobs);
#ifndef MAYA_REAL_IQ
        for (int j=0;j<F0+E0;++j) {
            assert(a.counts[j]==ne*passes);
            assert(b.counts[j]==ne*passes);
        }
        if (active) {
            assert(a.gates==36*passes && b.gates==42*passes);
            assert(a.downs==80*passes && b.downs==58*passes);
        }
#endif
        auto end=b.c_yd.begin()+slots*E0;
        assert(std::all_of(b.c_yd.begin(),end,[](float v){return std::isfinite(v) && v!=sentinel;}));
        assert(std::all_of(end,b.c_yd.end(),[](float v){return v==sentinel;}));
        assert(std::all_of(b.c_xhd.end()-F0,b.c_xhd.end(),[](float v){return v==sentinel;}));
        assert(std::all_of(b.c_xh.end()-E0,b.c_xh.end(),[](float v){return v==sentinel;}));
        ++cases;
        changed+=active;
        outputs+=slots*E0;
        saved+=a.jobs-b.jobs;
    }
};
} // namespace maya::ds4

int main(int argc,char** argv) {
    using namespace maya::ds4;
    assert(argc==2);
    const std::string mode(argv[1]);
#ifdef MAYA_REAL_IQ
    gg::iq_cpu_iq1s_rows(true);
#endif
    Pool team(14);
    for (int td:{19,16}) {
        Test313 t(td);
        if (mode=="active") {
            for (int i:{0,1,6,15}) t.compare(team,true,i);
            t.compare(team,true,2,"last");
        } else if (mode=="guards") {
            for (auto guard:{"draft","store","uncopied","concurrent","second_card","geometry","source",
                             "missing","order","multi","many"}) t.compare(team,false,3,guard);
            for (int n:{1,4,14,16}) {
                Pool limited(n-1);
                t.compare(limited,false,4);
            }
        } else {
            assert(mode=="off");
            t.compare(team,false,2);
        }
        std::printf("%d,%d,%d,%d,%d\n",td,t.cases,t.changed,t.outputs,t.saved);
    }
}
