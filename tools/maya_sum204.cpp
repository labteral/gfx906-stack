// Compare the extracted CPU lane and the serial serving loop in both builds.
#include <array>
#include <memory>
#include "host.inc"
}  // namespace maya::ds4
namespace maya::kernels::cpu {
#include "weighted.inc"
}
namespace maya::ds4 {
#ifdef NDEBUG
#error "Assertions required"
#endif

struct Original : Host {
#include "original.inc"
    void finish(Resp& rp,int T,int nslots,const int* tok_of,const float* wv) {
        const int D=g.dim;
        const bool own=false;
#include "original_tail.inc"
    }
};
struct Variant : Host {
    int held=-1, entries=0, groups=0;
#ifndef MAYA_REAL_IQ
    const uint8_t* addr[36]{};
    std::array<std::atomic<int>,36*80> bands{};
    void observe(int sl,int row,const uint8_t* down,const void* act,int ready) {
        assert(ready==1 && sl>=0 && sl<entries && row>=0 && row<E0 && row%64==0);
        assert(down==addr[sl]+row*down_size*(F0/256));
        assert(act==c_xh.data()+(kWin+sl)*E0);
        assert(bands[sl*80+row/64].fetch_add(1,std::memory_order_relaxed)==0);
    }
    void run_nodes(int n,const std::function<void(int)>* f) {
        if (held<0 || n<37*entries+80*groups) return Host::run_nodes(n,f);
        int start=n-37*entries-80*groups;
        assert(start>=0 && start<=kWin);
        std::atomic<int> completed{0};
        std::function<void(int)> delay=[&](int j) {
            if (j==start+36*held)
                while (completed.load()<36*held+3) std::this_thread::yield();
            f[0](j);
            if (j>=start && j<start+36*entries) ++completed;
        };
        Host::run_nodes(n,&delay);
        assert(completed.load()==36*entries);
        held=-1;  // leave the optional independent reference phases alone
    }
#endif
#include "variant.inc"
    void finish(Resp& rp,int T,int nslots,const int* tok_of,const float* wv,const Sum204& sum204) {
        const int D=g.dim;
        const bool own=false;
#include "variant_tail.inc"
    }
};

struct Sample {
    static constexpr int stride=E0+16;
    std::vector<uint8_t> matrices[8][3];
    std::vector<float> x=std::vector<float>(kWin*stride);
    unsigned seed=688191;
    unsigned next() { return seed=seed*1664525u+1013904223u; }
    int td, cases=0, used=0, values=0, removed=0;
    explicit Sample(int down) : td(down) {
        for (auto& f:x) f=(int(next()>>16)-32768)/32768.f;
        for (auto& matrix:matrices) for (int r=0;r<3;++r) {
            auto& w=matrix[r];
            size_t block=r==2 && td==16 ? 66 : 50;
            w.resize(size_t(E0)*F0/256*block);
            for (auto& v:w) v=next()>>24;
            for (size_t j=0;j<w.size();j+=block) {
                const uint16_t scale=0x1400u+(next()>>21);
                std::memcpy(&w[j],&scale,2);
            }
        }
    }

    void test(Pool& pool,int T,int ne,bool enabled,const std::string& guard="",int held=-1,int occupied=0,
              bool timing=false) {
        Layer l;
        l.ram.assign(384,-1);
        l.lay[2]=td;
        if (guard=="draft") l.il=40;
        std::vector<LaneEnt> ents(ne);
        int tok_of[kSlots]{},order[kSlots]{},nslots=0,counts[kWin]{};
        float wv[kSlots]{};
        if (!occupied) occupied=T;
        for (int j=0;j<ne;++j) {
            auto& e=ents[j];
            e.e=2*j+1;
            if (guard=="repeat" && j==4) e.e=ents[3].e;
            if (guard=="reverse") e.e=383-j;
            e.slot0=nslots;
            e.n=1+(guard=="multi" && j==1);
            for (int i=0;i<e.n;++i) {
                int t=guard=="many" ? 0 : (j+i)%occupied;
                if (occupied<T) t=(t+T-1)%T;
                e.tok[i]=t;
                tok_of[nslots]=t;
                wv[nslots]=j%7==3 ? -0.f : (int(next()>>16)-32768)/32768.f;
                ++nslots;
            }
            l.ram[e.e]=j;
            order[j]=ne-1-j;
            if (j==0 && (guard=="external" || guard=="missing")) {
                if (guard=="missing") l.ram[e.e]=-1;
                for (int r=0;r<3;++r) e.src[r]=matrices[0][r].data();
            }
        }
        if (guard=="token") tok_of[0]=1;
        for (int j=0;j<nslots;++j) assert(++counts[tok_of[j]]<=kPicks);
        const int groups=std::count_if(counts,counts+T,[](int n){return n>0;});
        const bool active=enabled && guard.empty() && ne>=7 && pool.size()==15 && T>=2 && T<=6;
        Original a;
        Variant b;
        auto left=std::make_unique<Resp>(),right=std::make_unique<Resp>();
        for (auto& row:left->part) std::fill(row,row+kMaxDim,sentinel);
        left->seq=9876543u;
        *right=*left;
        auto init=[&](auto& m) {
            m.pools={&pool};
            m.g.lim=1.5f;
            m.down_size=td==16 ? 66 : 50;
            m.copy_mode=guard!="uncopied";
            m.store=guard=="store";
            if (guard=="concurrent") m.o.seqs=2;
            if (guard=="second_card") m.devs.push_back(1);
            if (guard=="geometry") ++m.g.nl;
            for (int j=0;j<ne;++j) for (int r=0;r<3;++r)
                m.resident[ents[j].e][r]=matrices[j%8][r].data();
            m.c_xh.assign((kWin+nslots+1)*E0,sentinel);
            m.c_xhd.assign((nslots+1)*F0,sentinel);
            m.c_yd.assign((nslots+1)*E0,sentinel);
        };
        init(a);
        init(b);
        b.held=held;
        b.entries=ne;
        b.groups=groups;
#ifndef MAYA_REAL_IQ
        for (int j=0;j<ne;++j) b.addr[j]=b.resident[ents[j].e][2];
#endif
        const int* hint=guard=="ahead" ? order : nullptr;
#ifdef MAYA_REAL_IQ
        if (timing) {
            assert(active && hint==nullptr);
            for (int pair=-4;pair<24;++pair) {
                std::memset(left->part,0x55,sizeof(left->part));
                std::memset(right->part,0x33,sizeof(right->part));
                Sum204 trial{T,nslots,tok_of,wv,right.get(),false};
                auto time_call=[&](bool fused) {
                    using clock=std::chrono::steady_clock;
                    auto start=clock::now();
                    if (fused) {
                        b.cpu_experts_iq(l,x.data(),ents,stride,nullptr,&trial);
                        b.finish(*right,T,nslots,tok_of,wv,trial);
                    } else {
                        a.cpu_experts_iq(l,x.data(),ents,stride,nullptr);
                        a.finish(*left,T,nslots,tok_of,wv);
                    }
                    return std::chrono::duration_cast<std::chrono::nanoseconds>(clock::now()-start).count();
                };
                const bool first=pair%2!=0;
                const auto t0=time_call(first),t1=time_call(!first);
                assert(trial.done);
                for (int t=0;t<T;++t) if (counts[t]) {
                    assert(right->cpu[t] && left->cpu[t]);
                    assert(!std::memcmp(left->part[t],right->part[t],E0*sizeof(float)));
                }
                if (pair>=0) std::printf("%d,%d,%d,%d,%lld,%lld\n",td,T,ne,pair,
                                        (long long)(first?t1:t0),(long long)(first?t0:t1));
            }
            return;
        }
#else
        assert(!timing);
#endif
        a.cpu_experts_iq(l,x.data(),ents,stride,hint);
        a.finish(*left,T,nslots,tok_of,wv);
        Sum204 context{T,nslots,tok_of,wv,right.get(),false};
        b.cpu_experts_iq(l,x.data(),ents,stride,hint,guard=="absent" ? nullptr : &context);
        assert(b.held<0);
        assert(context.done==active && right->seq==left->seq);
        b.finish(*right,T,nslots,tok_of,wv,context);
        assert(!std::memcmp(left.get(),right.get(),sizeof(Resp)));
        if (active && T==2 && ne==7) {
            // A reordering would still produce plausible numbers. Verify that
            // the fixture can distinguish it, even with the native kernels.
            const float* ys[4];
            float ws[4];
            for (int i=0;i<4;++i) {
                int slot=6-2*i;
                assert(tok_of[slot]==0);
                ys[i]=a.c_yd.data()+size_t(slot)*E0;
                ws[i]=wv[slot];
            }
            std::vector<float> reversed(E0);
            maya::kernels::cpu::exl3_cpu_weighted_sum(ys,ws,4,E0,reversed.data());
            assert(std::memcmp(reversed.data(),right->part[0],E0*sizeof(float))!=0);
        }
        for (int t=0;t<kWin;++t) {
            assert(right->cpu[t]==int(counts[t]>0));
            for (int j=0;j<kMaxDim;++j) {
                const float v=right->part[t][j];
                if (counts[t] && j<E0) { assert(std::isfinite(v) && v!=sentinel); ++values; }
                else assert(v==sentinel);
            }
        }
        assert(!std::memcmp(a.c_xh.data(),b.c_xh.data(),a.c_xh.size()*sizeof(float)));
        assert(!std::memcmp(a.c_xhd.data(),b.c_xhd.data(),a.c_xhd.size()*sizeof(float)));
        const bool flow=std::getenv("DS4_CPU_FLOW_CHECK")!=nullptr;
        const bool audit=std::getenv("DS4_TEST_SUM204_AUDIT")!=nullptr;
        if (!active || flow || audit)
            assert(!std::memcmp(a.c_yd.data(),b.c_yd.data(),a.c_yd.size()*sizeof(float)));
        else assert(std::all_of(b.c_yd.begin(),b.c_yd.end(),[](float v){return v==sentinel;}));
#ifndef MAYA_REAL_IQ
        for (int j=0;j<36*80;++j) assert(b.bands[j].load()==int(active && j<ne*80));
#endif
        const int saved=active ? 80*(ne-groups) : 0;
        if (!audit) assert(a.jobs-b.jobs==saved);
        ++cases;
        used+=active;
        removed+=saved;
    }
};
}  // namespace maya::ds4

int main(int argc,char** argv) {
    using namespace maya::ds4;
    assert(argc==2);
    const std::string mode(argv[1]);
    for (int td:{19,16}) {
        Pool team(14);
        Sample s(td);
#ifdef MAYA_REAL_IQ
        if (mode=="time") {
            for (int width=2;width<=6;++width)
                s.test(team,width,width+5,true,"",-1,width,true);
            continue;
        }
#endif
        if (mode=="active") {
            s.test(team,2,7,true);
            s.test(team,3,11,true);
            s.test(team,4,13,true);
            s.test(team,5,16,true,"",-1,3);
            s.test(team,6,9,true,"",-1,2);
#ifndef MAYA_REAL_IQ
            s.test(team,6,36,true);
            for (int held:{0,3,6}) s.test(team,3,7,true,"",held);
#endif
        } else if (mode=="guards") {
            for (auto reason:{"draft","repeat","reverse","multi","external","missing","uncopied","store",
                              "concurrent","second_card","geometry","ahead","token","absent","many"})
                s.test(team,3,7,true,reason);
            s.test(team,1,6,true);
            s.test(team,2,6,true);
            s.test(team,7,9,true);
            Pool smaller(3);
            s.test(smaller,3,7,true);
        } else {
            assert(mode=="control");
            s.test(team,2,7,false);
        }
        std::printf("%d,%d,%d,%d,%d\n",td,s.cases,s.used,s.values,s.removed);
    }
}
