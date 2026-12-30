#include "qwen4_hc_replay.hpp"

static unsigned flt=0,partial=0,q8_blocks=0;
template<class R>
void same(const R& a,const R& b) {
    assert(a.size()==b.size() && !std::memcmp(a.data(),b.data(),a.size()*sizeof(a[0])));
}
void compare(const Output& a,const Output& b,int flags) {
    same(a.r,b.r);
    same(a.lo,b.lo);
    same(a.rs,b.rs);
    same(a.inj,b.inj);
    same(a.mixed,b.mixed);
    same(a.q8,b.q8);
    flt+=T*(LR+HC+N+(flags&2 ? HC:0)+(flags&1 ? D:0));
    if (flags&4) q8_blocks+=T*(N/32);
    for (int c=0;c<64;++c) {
        for (int i=0;i<16;++i) for (int t=0;t<3;++t) {
            assert(equal(a.part[80*c+i*4+t],b.part[80*c+i*3+t]));
            ++partial;
        }
        if (c<16 && (flags&2)) for (int t=0;t<3;++t) {
            assert(equal(a.part[80*c+64+t],b.part[80*c+64+t]));
            ++partial;
        }
    }
}
int main(int argc,char** argv) {
    assert(argc==2);
    const int want=std::atoi(argv[1]);
    for (int t=1;t<=4;++t) {
        selected=0;
        select_hc(t);
        assert(selected==(t==3 ? want : t));
    }
    if (want==4) return 0;
    int changed=0;
    for (int flags=0;flags<8;++flags) {
        Data d(flags);
        auto base=replay<4>(d,flags);
        auto trial=replay<3>(d,flags);
        compare(base,trial,flags);
        if (flags==7) {
            wrong=true;
            auto bad=replay<3>(d,flags);
            for (int i=0;i<N*T;++i) changed+=!equal(base.mixed[i],bad.mixed[i]);
            assert(changed>0);
        }
    }
    std::printf("PASS  eight HC windows: %u FP32 outputs, %u partials, %u Q8 blocks, negative control changed %d\n",
                flt,partial,q8_blocks,changed);
}
