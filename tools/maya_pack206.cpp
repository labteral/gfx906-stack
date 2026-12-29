// Simulate the pinned lazy stage loop with delayed stream operations.
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <string>
#include <vector>

constexpr int kWin=16, kPicks=8, cudaMemcpyHostToDevice=0, cudaMemcpyDeviceToHost=1;
static float vectors[kWin*5120];
using Scores=std::array<float,kWin>;
using Ids=std::array<int,kWin+1>;
struct Output {
    int length=-1,kept=-1,scored=-1;
    unsigned cumulative=0;
    Scores scores{};
    Ids tokens{};
};
struct Stream {
    std::vector<std::function<void()>> queue;
    int waits=0,calls=0,bytes=0,picked=0;
    int interrupt=-1,corrupt=-1;
    bool broken_head=false;
    const Scores& source;
    struct Head { int st=1; float* x=vectors; float* ao=nullptr; } hd;
    struct Geometry { int nl=40,n_mtp=3; } g;
    struct Options { int seqs=1; } o;
    std::vector<int> devs{0};
    std::string err;
    bool drafts_q=false;
    int D=5120,R=64,d_mk_embed=0,d_conf=0;
    int h_idx[128],d_ints[64];
    float h_w[128],d_confv[16];
    static int token(int i) { return 7121+1382*i; }

    explicit Stream(const Scores& init):source(init) {
        std::fill_n(h_idx,128,-1);
        std::fill_n(h_w,128,-5.f);
        std::fill_n(d_ints,64,-2);
        std::fill_n(d_confv,16,-7.f);
        h_idx[0]=token(0);
    }
    bool head_share(Head&,int,float*,int n,std::string&,bool,int start) {
        assert(start==picked && n>0);
        return !broken_head;
    }
    void picks(int start,int end) {
        queue.emplace_back([=,this] {
            assert(start==picked);
            for (int i=start;i<end;++i) {
                assert(d_ints[i]==token(i));
                d_ints[i+1]=token(i+1);
            }
            picked=end;
        });
    }
    void confidence(const float* x,int,const int* ids,int,int n,int dim,int,float* dest,int stream) {
        const int start=int(ids-d_ints);
        assert(x==hd.x+size_t(start)*dim && stream==hd.st && n>0);
        queue.emplace_back([=,this] {
            assert(start+n<=picked+1);
            for (int i=0;i<n;++i) assert(ids[i]==token(start+i));
            if (dest!=d_confv+start) {
                assert((void*)dest==(void*)(d_ints+picked+1));
                assert(picked+n<=7);
            }
            std::memcpy(dest,source.data()+start,n*4);
        });
    }
    int cudaMemcpyAsync(void* dst,const void* src,size_t n,int kind,int stream) {
        assert(stream==hd.st && n>0 && n%4==0);
        const bool input=kind==cudaMemcpyHostToDevice;
        const bool shadow=dst==h_idx+32 || dst==h_w+32;
        if (input) assert(dst==d_ints && src==h_idx && n==4);
        else if (!shadow) {
            assert(kind==cudaMemcpyDeviceToHost);
            ++calls;
            bytes+=int(n);
            if (interrupt==calls) return 1;
        }
        queue.emplace_back([=,this] {
            std::memcpy(dst,src,n);
            if (!input && !shadow && corrupt==waits)
                static_cast<unsigned char*>(dst)[0]^=1;
        });
        return 0;
    }
    int cudaStreamSynchronize(int stream) {
        assert(stream==hd.st && !queue.empty());
        for (auto& f:queue) f();
        queue.clear();
        return ++waits==-interrupt && interrupt<-1;
    }
};
#define CK(call) do { if ((call)!=0) { err="stream"; return false; } } while (0)
#define RUN bool run(Output& result,int T,int max_n,int max_drafts,int min_n,float conf_min,float cum_min)
struct Original : Stream {
    using Stream::Stream;
    RUN {
        int made=T;
#include "original.inc"
        return true;
    }
};
struct Variant : Stream {
    using Stream::Stream;
    RUN {
        int made=T;
#include "candidate.inc"
        return true;
    }
};

struct Totals {
    int cases=0,active=0,stages=0,before=0,after=0;
    std::array<int,6> cuts{};
    void compare(const Scores& scores,bool on,int T=5,int room=0,int bound=0,int min_n=0,
                 float floor=.5f,float cumulative=.5f,int guard=0) {
        Original a(scores);
        Variant b(scores);
        if (guard==1) a.g.nl=b.g.nl=41;
        if (guard==2) a.g.n_mtp=b.g.n_mtp=2;
        if (guard==3) a.o.seqs=b.o.seqs=2;
        if (guard==4) { a.devs.push_back(1); b.devs.push_back(1); }
        if (guard==5) a.drafts_q=b.drafts_q=true;
        if (guard==6) a.D=b.D=4096;
        Output u,v;
        assert(a.run(u,T,room,bound,min_n,floor,cumulative));
        assert(b.run(v,T,room,bound,min_n,floor,cumulative));
        assert(a.queue.empty() && b.queue.empty() && a.picked==b.picked && a.picked==u.length);
        assert(u.length==v.length && u.scored==v.scored && u.kept==v.kept && u.cumulative==v.cumulative);
        assert(u.tokens==v.tokens && !std::memcmp(u.scores.data(),v.scores.data(),sizeof(u.scores)));
        assert(v.scored<=T && v.scored>=v.length && v.kept<=v.scored);
        for (int i=0;i<=v.length;++i) assert(v.tokens[i]==Stream::token(i));
        assert(!std::memcmp(v.scores.data(),scores.data(),v.scored*4));
        const bool used=on && !guard && T==5;
        assert(a.waits==b.waits && a.waits>0 && a.waits<=3);
        assert(a.calls==a.waits*2 && a.bytes==a.waits*(T*2+1)*4);
        assert(b.calls==(used?a.waits:a.calls));
        assert(b.bytes==(used?(v.length+v.scored)*4:a.bytes));
        for (int i=38;i<128;++i) assert(b.h_idx[i]==-1 && b.h_w[i]==-5.f);
        if (used) {
            for (int i=8;i<64;++i) assert(b.d_ints[i]==-2);
            for (int i=v.length+1;i<=T;++i) assert(b.h_idx[i]==0);
            for (int i=v.scored;i<T;++i) assert(b.h_w[i]==0);
            ++active;
            ++cuts[v.length];
            stages+=b.waits;
            before+=a.bytes;
            after+=b.bytes;
        }
        ++cases;
    }
};
static void faults(bool audit) {
    Scores scores{};
    scores.fill(.98f);
    for (int i=0;i<(audit?3:6);++i) {
        Variant b(scores);
        Output out;
        if (audit) b.corrupt=i;
        else if (i<3) b.interrupt=i+1;
        else if (i<5) b.interrupt=-(i-1);
        else b.broken_head=true;
        assert(!b.run(out,5,0,0,0,.5f,.5f));
        assert(out.length==-1);
        if (audit) assert(b.err=="ds4: pack206 draft readback mismatch");
    }
}
int main(int argc,char** argv) {
    assert(argc==2);
    const std::string mode(argv[1]);
    if (mode=="fault" || mode=="corrupt") {
        faults(mode=="corrupt");
        std::puts("faults rejected");
        return 0;
    }
    const bool on=mode=="active";
    Totals tally;
    Scores scores{};
    const float p[]={0.f,std::nextafter(.5f,0.f),.5f,.8125f,1.f};
    for (int i=0;i<3125;++i) {
        int v=i;
        for (int j=0;j<5;++j) { scores[j]=p[v%5]; v/=5; }
        for (int min_n:{0,1}) {
            tally.compare(scores,on,5,0,0,min_n);
            tally.compare(scores,on,5,0,0,min_n,.5f,.4f);
        }
    }
    for (float v:{-0.f,std::numeric_limits<float>::quiet_NaN(),1.f}) {
        scores.fill(v);
        for (int room=0;room<=6;++room) for (int bound=0;bound<=6;++bound)
            for (int force:{0,1,2,3,5}) tally.compare(scores,on,5,room,bound,force);
    }
    scores.fill(.999f);
    for (int g=1;g<=6;++g) tally.compare(scores,on,5,0,0,0,.5f,.5f,g);
    for (int w:{1,2,3,4,6,16}) tally.compare(scores,on,w);
    if (on) for (int n:tally.cuts) assert(n>0);
    std::printf("%d %d %d %d %d\n",tally.cases,tally.active,tally.stages,tally.before,tally.after);
}
