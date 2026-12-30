// Execute the extracted Qwen4 HC paths using one simulated workgroup at a time.
#include "gfx906_lanes.hpp"
#include <bit>
#include <numeric>
#include <random>

static int selected=0;
namespace nhc {
struct Args;
template<int TP> void read_kernel(const Args&,int t) {
    assert(t>0 && t<=TP && !selected);
    selected=TP;
}
}
struct alignas(16) uint4 { uint32_t x,y,z,w; };
struct alignas(16) float4 { float x,y,z,w; };
static float4 make_float4(float x,float y,float z,float w) { return {x,y,z,w}; }
static uint16_t __half_as_ushort(_Float16 x) { return std::bit_cast<uint16_t>(x); }
static _Float16 __float2half(float x) { return _Float16(x); }
static float __uint_as_float(uint32_t x) { return std::bit_cast<float>(x); }
static float __int_as_float(int x) { return std::bit_cast<float>(x); }
static int __float_as_int(float x) { return std::bit_cast<int>(x); }
#define rsqrtf(x) (1.0f/std::sqrt(x))
#define __expf(x) std::exp(x)
#define __lane_id() (threadIdx.x&63)
#define SHUFFLE(bit,x) (co_await Exchange<float>(LaneOp::Butterfly,__LINE__,(bit)==32?64:32,(x),bit))
#define __hip_atomic_store(p,n,order,scope) (*(p)=(n))
#define __hip_atomic_load(p,order,scope) (*(p))
#define __hip_atomic_fetch_add(p,n,order,scope) atomicAdd(p,n)
#define __atomic_thread_fence(order) ((void)0)
#define __builtin_amdgcn_s_sleep(t) std::abort()
static int dots, indices[2][4][32], owners[4][4][32];
static bool wrong=false;
#include "active.inc"
using namespace nhc;

constexpr int T=3;
constexpr float pad=-123456.75f;
constexpr uint32_t marker=0x5bad0bad;
struct Data {
    std::vector<uint16_t> wd,wi,wu;
    std::vector<float> r,bo,wn,inj;
    int stride;
    explicit Data(int trial):wd(D*LR),wi(D*HC),wu(D*LR),bo(N*T),wn(D),inj(HC*T),stride(D+16*(trial&1)) {
        r.resize(T*stride,pad);
        std::mt19937 gen(235+trial*1214);
        auto random = [&] { return (int(gen()%65537)-32768)*0x1p-15f; };
        for (auto* a:{&wd,&wi,&wu})
            for (auto& v:*a) v=uint16_t(std::bit_cast<uint32_t>(random()*0.03125f)>>16);
        for (auto* a:{&bo,&wn,&inj}) for (auto& v:*a) v=random();
        for (int t=0;t<T;++t) for (int i=0;i<D;++i)
            r[t*stride+i]=trial==0 && t==1 ? 0.f : random()*(t+1);
    }
};
struct Output {
    std::vector<float> r,lo,rs,inj,mixed,part;
    std::vector<uint32_t> q8;
    Output(const Data& d):r(d.r),lo(T*LR+8,pad),rs(T*HC+8,pad),inj(T*HC+8,pad),mixed(T*N+8,pad),
        part(64*80+8,pad),q8(T*(N/32)*9+8,marker){}
};
static bool equal(float x,float y) { return __float_as_int(x)==__float_as_int(y); }

template<int TP>
Output replay(const Data& d,int flags) {
    const bool apply=flags&1, inject=flags&2, quant=flags&4;
    Output o(d);
    unsigned cnt[32]{};
    cnt[18]=marker;
    Args m{o.r.data(),o.r.data(),d.bo.data(),d.inj.data(),d.wn.data(),d.wd.data(),d.wu.data(),
           inject ? d.wi.data() : nullptr,1e-6f,apply,o.lo.data(),o.rs.data(),
           inject ? o.inj.data() : nullptr,o.mixed.data(),
           quant ? reinterpret_cast<uint8_t*>(o.q8.data()) : nullptr,d.stride,o.part.data(),cnt};
    std::array<int,64> order;
    std::iota(order.begin(),order.end(),0);
    std::mt19937 schedule(17*TP+flags);
    dots=0;
    for (bool up:{false,true}) {
        std::shuffle(order.begin(),order.end(),schedule);
        for (int b:order) {
            alignas(16) float lds[10*TP*32+16+4];
            std::fill_n(lds,std::size(lds),pad);
            if (!up) {
                std::memset(indices,0,sizeof(indices));
                const int barriers=run_block(256,[&]{return down_block<TP>(m,T,b,lds);});
                assert(barriers==3 || barriers==4);
                for (auto& half:indices) for (auto& wave:half)
                    for (int i=0;i<32;++i) assert(wave[i]==(i<8*TP));
            } else {
                std::memset(owners,0,sizeof(owners));
                const int barriers=run_block(256,[&]{return up_block<TP>(m,T,b,lds);});
                assert(barriers==4);
                for (auto& wave:owners) for (int t=0;t<4;++t)
                    for (int count:wave[t]) assert(count==(t<TP));
            }
            for (int i=0;i<4;++i) assert(lds[10*TP*32+16+i]==pad);
        }
        assert(cnt[16]==(up ? 0 : 16));
    }
    assert(cnt[18]==marker && dots*8==TP*(LR*2+(inject?HC:0))*D);
    for (int i=0;i<18;++i) assert(cnt[i]==0);
    for (const auto* v:{&o.lo,&o.rs,&o.mixed,&o.inj})
        for (size_t i=0;i<v->size();++i) {
            const bool valid=i+8<v->size() && (inject || v!=&o.inj);
            assert(std::isfinite((*v)[i]) && ((*v)[i]!=pad)==valid);
        }
    for (size_t i=0;i<o.r.size();++i) {
        assert(std::isfinite(o.r[i]));
        if (!apply || int(i%d.stride)>=D) assert(equal(o.r[i],d.r[i]));
    }
    for (int b=0;b<64;++b) for (int r=0;r<80;++r)
        assert((o.part[b*80+r]!=pad)==(r<16*TP || (inject && b<16 && r>=64 && r<64+TP)));
    for (int i=0;i<8;++i) assert(o.part[64*80+i]==pad);
    for (size_t i=0;i<o.q8.size();++i) if (!quant || i+8>=o.q8.size()) assert(o.q8[i]==marker);
    // Repack each live block independently from mixed. This also catches
    // untouched words that happen to match between the two layouts.
    if (quant) for (int block=0;block<T*N/32;++block) {
        const auto* y=o.mixed.data()+32*block;
        const auto* packed=o.q8.data()+9*block;
        float mx=0;
        for (int i=0;i<32;++i) mx=std::max(mx,std::fabs(y[i]));
        float scale=mx/127.f, inv=scale ? 1.f/scale : 0.f;
        int sum=0;
        for (int i=0;i<32;++i) {
            int n=int(std::round(y[i]*inv));
            sum+=n;
            assert(uint8_t(packed[1+i/4]>>(8*(i%4)))==uint8_t(n));
        }
        assert(uint16_t(packed[0])==std::bit_cast<uint16_t>(_Float16(scale)));
        assert(packed[0]>>16==std::bit_cast<uint16_t>(_Float16(scale*sum)));
    }
    return o;
}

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
