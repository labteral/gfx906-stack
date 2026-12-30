// Compare complete XS CPU work in independent processes. All model data are synthetic.
#include <array>
#include <memory>
#include <string_view>
#ifdef NDEBUG
#error "CPU lane comparisons require assertions."
#endif
#define MAYA_REAL_IQ
#include "host254.inc"
} // namespace maya::ds4

#ifdef MAYA_EMULATE
// Only the IQ1_S path needs an adapter off x86. Use the linked Maya kernels
// for both Q8_K conversions and all IQ2_XXS work.
#define DS4_TEST_PAIR248 1
#define DS4_TEST_STAGE251 1
#include "paired.inc"
#endif

namespace maya::ds4::lane254 {
#ifdef MAYA_EMULATE
namespace gg {
using gguf::expert_type;
using gguf::iq_cpu_fmt;
using gguf::iq_cpu_quant;
using gguf::kMxCpuMaxN;
using ::gg::IqCpu;
using ::gg::Input253;
using ::gg::iq_cpu_iq1s_rows;
using ::gg::ready248;
using ::gg::shape253;
using ::gg::prepare253;
using ::gg::iq_cpu_gate_up;
void iq_cpu_down(const IqCpu& f,const uint8_t* d,const void* const* hq,int nt,
                 float* const* out,int r0,int r1,bool paired,const Input253* shared) {
    if (f.td==16) {
        assert(!shared);
        gguf::iq_cpu_down(f,d,hq,nt,out,r0,r1);
    } else {
        ::gg::iq_cpu_down(f,d,hq,nt,out,r0,r1,paired,shared);
    }
}
}
#endif
constexpr int kPicks=8;
#include "reader254.inc"
#include "weights254.inc"

void emit(const float* p,size_t bytes) {
    assert(std::fwrite(p,1,bytes,stdout)==bytes);
}

struct Coverage {
    int calls=0,slots=0,inputs=0,single=0,mixed=0,jobs=0;
    void print() const {
        std::fprintf(stderr,"lane254 calls=%d slots=%d inputs=%d single=%d mixed=%d jobs=%d\n",
                     calls,slots,inputs,single,mixed,jobs);
    }
};

void test(Reader& m,Native& data,int td,int width,int pass,Coverage& counts) {
    Layer l;
    l.lay[2]=td;
    gg::IqCpu f{};
    std::string err;
    assert(gg::iq_cpu_fmt(19,td,E0,F0,f,err) && gg::shape253(f));
    assert(f.act_bytes==20*292 && f.h_bytes==9*292);
    // Repeated visits use the same positions and scratch with different input bytes.
    for (auto& v : data.x) v=(int(data.next()>>16)-32768)/32768.f;
    if (pass==0) std::fill_n(data.x.begin(),data.stride,0.f);
    std::vector<LaneEnt> ents(data.ne);
    std::array<int,Native::ne> order{};
    int slots=0;
    bool seen[kWin]{};
    for (int j=0;j<data.ne;++j) {
        auto& e=ents[j];
        e.e=j;
        e.slot0=slots;
        e.n=width==3?1+j%3:width;
        if (e.n==1) ++counts.single;
        for (int i=0;i<e.n;++i) {
            int t=(j%3+i*5)%kWin;
            e.tok[i]=t;
            seen[t]=true;
        }
        for (int r=0;r<3;++r) e.src[r]=data.matrices[j][r].data();
        slots+=e.n;
        order[j]=data.ne-1-j;
    }
    m.down_size=td==16?66:50;
    m.g.lim=pass?0.f:1.5f;
    m.c_xh.assign((kWin+slots+1)*E0,sentinel);
    m.c_xhd.assign((slots+1)*F0,sentinel);
    m.c_yd.assign((slots+1)*E0,sentinel);
    const int prior=m.jobs;
    m.cpu_experts_iq(l,data.x.data(),ents,data.stride,pass?order.data():nullptr);
    counts.jobs+=m.jobs-prior;
    counts.slots+=slots;
    if (td==16) counts.mixed+=slots;
    ++counts.calls;
    auto untouched=[](const float* p,int n) {
        return std::all_of(p,p+n,[](float v){return v==sentinel;});
    };
    for (int t=0;t<kWin;++t) {
        const float* p=m.c_xh.data()+t*E0;
        if (seen[t]) {
            emit(p,f.act_bytes);
            ++counts.inputs;
            assert(untouched(p+f.act_bytes/4,E0-f.act_bytes/4));
        } else assert(untouched(p,E0));
    }
    for (const auto& e : ents) for (int i=0;i<e.n;++i) {
        int sl=e.slot0+i;
        const float* q=m.c_xh.data()+(kWin+sl)*E0;
        const float* h=m.c_xhd.data()+sl*F0;
        const float* y=m.c_yd.data()+sl*E0;
        assert(untouched(q+f.h_bytes/4,E0-f.h_bytes/4));
        auto valid=[](float v){return v!=sentinel && std::isfinite(v);};
        assert(std::all_of(h,h+F0,valid) && std::all_of(y,y+E0,valid));
        assert(std::any_of(y,y+E0,[](float v){return v!=0.f;})==(pass || e.tok[i]!=0));
        emit(h,F0*4);
        emit(q,f.h_bytes);
        emit(y,E0*4);
    }
    assert(untouched(m.c_xhd.data()+slots*F0,F0));
    assert(untouched(m.c_xh.data()+(kWin+slots)*E0,E0));
    assert(untouched(m.c_yd.data()+slots*E0,E0));
}

int run(std::string_view arm) {
#ifdef MAYA_EMULATE
    original::g_iq1_fma=3;
#endif
    Reader m;
    m.one_gpu_path();
    assert(!m.ln_one && !m.one_auto && m.ln_win && m.ln_land);
    m.setup();
    const bool active=m.pair248_ready.load();
    if (arm!="stock" && !active) return 77;
    assert(active==(arm!="stock") && bool(m.share253)==(arm=="share253"));
    Coverage counts;
    for (int td : {19,16}) {
        Native data(td);
        for (int workers : {1,4,15}) {
            Pool pool(workers-1);
            m.pools={&pool};
            for (int width : {1,3,8})
                for (int pass=0;pass<2;++pass) test(m,data,td,width,pass,counts);
        }
    }
    assert(std::fflush(stdout)==0);
    counts.print();
    return 0;
}
#ifdef MAYA_CALLS256
#include "maya_calls256.hpp"
#endif
} // namespace maya::ds4::lane254

int main(int argc,char** argv) {
#ifdef MAYA_CALLS256
    if (argc==8) return maya::ds4::lane254::calls256(argv);
#endif
    assert(argc==2);
    return maya::ds4::lane254::run(argv[1]);
}
