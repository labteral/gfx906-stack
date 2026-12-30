// Run the actual packing, selection, epilogue and fallback code from the overlay.
// The fixture supplies model geometry, memory availability and CPU dispatch controls.
#include <atomic>
#include <cassert>
#include <chrono>
#include <memory>
#include <thread>
#if DS4_TEST_CAP304 == 1
#include "maya_cap304.hpp"
#endif
#include "support.inc"

namespace maya::ds4::gguf {
using ::original::hsum_ggml;
using ::original::mul_exact;
}

#ifdef MAYA_EMULATE
namespace emu {
#define IQ_X86 1
#include "extra.inc"
#endif
namespace test233 {
using ::original::g_iq1_fma;
#include "decl.inc"
enum {GGML_TYPE_IQ1_S=19, GGML_TYPE_IQ1_M=29, GGML_TYPE_IQ2_XXS=16, GGML_TYPE_Q8_K=15};
struct ISA { bool avx2=true, f16c=true, w512=false; } hw;
struct Config { bool ok=false; int fma=0; } mode;
ISA isa() { return hw; }
Config fast_iq1s_cfg() { return mode; }
Config fast_iq1m_cfg() { return {}; }
bool fast_iq2xxs_use(int) { return false; }
bool can=true;
// Exercise the real HIP startup gate and own_nt() with Broadwell features.
// The CPU arithmetic self-test decision remains injectable for negative tests.
enum { GGML_TYPE_IQ3_XXS=18, GGML_TYPE_IQ3_S=21, GGML_TYPE_IQ2_S=22, GGML_TYPE_IQ4_XS=23 };
bool own(int) { return can; }
bool pdep_slow_cpu() { return false; }
bool x512_type(int) { return false; }
int x512_from(int) { return 0; }
int g_avx1_from[4]{}, g_iq2v=0, g_iq2sv=0;
bool g_iq4v_multi=false, g_iq2v_multi=false, g_iq2sv_multi=false;
#include "own.inc"
int native(const IqCpu&) { return 0; }
namespace kc {
void native_gu_rows_split(...) { std::abort(); }
void native_down_rows_split(...) { std::abort(); }
namespace iq1v {
void iq1s_gate_up(...) { std::abort(); }
void iq1m_gate_up(...) { std::abort(); }
void iq2xxs_gate_up(...) { std::abort(); }
void iq1s_down(...) { std::abort(); }
void iq1m_down(...) { std::abort(); }
void iq2xxs_down(...) { std::abort(); }
}
}
unsigned originals=0;
void own_rows(int type,const uint8_t* w,size_t rb,int n,const void* const* act,int nt,
              float* const* dst,int r0,int r1) {
    ++originals;
    if (type==GGML_TYPE_IQ1_S) {
        ::original::iq1s_rows_n(w,rb,n,act,nt,dst,r0,r1);
    } else {
        // Only check fallback selection here. IQ2_XXS arithmetic is outside the trial.
        assert(type==GGML_TYPE_IQ2_XXS);
        for (int i=0; i<nt; ++i) std::fill_n(dst[i],r1-r0,-2.75f);
    }
}
#include "cpu.inc"
int expert_type(int layout,int mat) { return mat<2 ? 19 : layout; }
} // namespace test233
#ifdef MAYA_EMULATE
} // namespace emu
namespace gg = emu::test233;
#else
namespace gg = test233;
#endif

struct Ent {
    int e=1,n=1;
    const uint8_t* src[3]{};
};
struct Layer {
    int il=0,k_exp=6,n_exp=384,lay=19;
    bool mtp=false;
    std::vector<int> ram=std::vector<int>(384,1);
};

struct Model {
    bool ln_one=false,one_auto=false;
    struct { bool gguf=false; } pk;
#define MAYA_USE_HIP 1
#include "path.inc"
#undef MAYA_USE_HIP
    bool cache123=true,store=false,copy_mode=true,ln_win=true,ln_zc=true,ln_land=true;
    std::vector<int> rank131{1},ln_dev{0};
    int NH=1;
    struct { int nl=40,dim=5120,ff=2304,n_exp=384; } g;
    std::vector<Layer> L=std::vector<Layer>(40);
    const uint8_t* src[3]{};
    static inline unsigned samples=0;
    static inline uint64_t room=16ull<<30;
    static inline unsigned exhaust_after=99;
    bool oom=false;
    Model() {
        for (int i=0; i<40; ++i) L[i].il=i;
        L[2].lay=16;
        L[3].ram[7]=-1;
    }

    static uint64_t ram_avail() { return ++samples>exhaust_after ? 0 : room; }
    const uint8_t* mx_part_ptr(const Layer& l,int e,int r,int x) const {
        assert(l.ram[e]>=0 && !x && (r<2 || l.lay==19));
        if (oom && l.il==2) throw std::bad_alloc();
        return src[r];
    }

#include "setup.inc"

#if DS4_TEST_PAIR248 == 1
    bool get(const Layer& l) const {
#include "pick.inc"
        return paired;
    }
#else
#if DS4_TEST_CAP304 == 1
    const gg::Packed233* limited(const Layer& l,const std::vector<Ent>& ents,
                                 uint64_t skip304,size_t pos,int node=0) const {
#include "pick.inc"
        return pick233(ents.at(pos),node);
    }
#endif
    const gg::Packed233* get(const Layer& l,const Ent& entry,int node=0) const {
#if DS4_TEST_CAP304 == 1
        return limited(l,{entry},0,0,node);
#else
#include "pick.inc"
        return pick233(entry,node);
#endif
    }
#endif
};

static int rejects=0;
#if DS4_TEST_PAIR248 == 1
using Pilot=bool;
static void rejected(Model& m) {
    m.setup();
    assert(!m.get(m.L[0]));
    ++rejects;
}

static void failures(Model& m) {
    for (bool* v : {&m.ln_win,&m.ln_zc,&m.ln_land,&m.copy_mode,&m.cache123,
                    &gg::hw.avx2,&gg::hw.f16c,&gg::can}) {
        *v=false; rejected(m); *v=true;
    }
    for (bool* v : {&m.store,&gg::mode.ok}) {
        *v=true; rejected(m); *v=false;
    }
    for (int* v : {&m.NH,&m.g.nl,&m.g.n_exp,&m.g.dim,&m.g.ff}) {
        ++*v; rejected(m); --*v;
    }
    m.ln_dev.push_back(1); rejected(m); m.ln_dev.pop_back();
    m.rank131.clear(); rejected(m); m.rank131.push_back(1);
    m.L.pop_back(); rejected(m); m.L.emplace_back();
    for (int mode : {0,2,4,-1}) {
        original::g_iq1_fma=mode;
        rejected(m);
    }
}
#else
using Pilot=const gg::Packed233*;
static void write_profile(const std::vector<uint8_t>& f) {
    FILE* out=std::fopen("selection","wb");
    assert(out && std::fwrite(f.data(),1,f.size(),out)==f.size());
    assert(!std::fclose(out));
}

static void rejected(Model& m) {
    m.samples=0;
    assert(!m.install233());
    assert(!m.active233.load() && !m.owner233);
    ++rejects;
}

static void failures(Model& m, const std::vector<uint8_t>& plan) {
    rejected(m);  // no file
    for (const char* other : {"XS233v1\n","XS238v1\n","XS239v1\n","XS247v1\n","XS282v1\n"}) {
        if (std::memcmp(plan.data(),other,8)==0) continue;
        auto different=plan;
        std::memcpy(different.data(),other,8);
        write_profile(different);
        rejected(m);
    }
    for (int how=0; how<6; ++how) {
        auto f=plan;
        switch (how) {
            case 0: f[0]^=1; break;
            case 1: f.push_back(1); break;
            case 2: f.pop_back(); break;
            case 3: f[8]=2; break;
            case 4: std::fill(f.begin()+8,f.end(),0); break;
            case 5: std::fill(f.begin()+8,f.end(),1); break;
        }
        write_profile(f);
        rejected(m);
    }
    write_profile(plan);
    for (bool* v : {&m.ln_win,&m.ln_zc,&m.ln_land,&m.copy_mode,&m.cache123,
                    &gg::hw.avx2,&gg::hw.f16c,&gg::can}) {
        *v=false; rejected(m); *v=true;
    }
    for (bool* v : {&m.store,&m.L[2].mtp,&gg::mode.ok}) {
        *v=true; rejected(m); *v=false;
    }
    for (int* v : {&m.NH,&m.g.nl,&m.g.n_exp,&m.g.dim,&m.g.ff,&m.L[2].il,
                   &m.L[2].k_exp,&m.L[2].n_exp,&m.L[2].lay}) {
        ++*v; rejected(m); --*v;
    }
    m.rank131.clear(); rejected(m); m.rank131.push_back(1);
    m.room=~uint64_t{0}; rejected(m);
    m.room=(8ull<<30)+5*46080*FIXTURE_BYTES-1; rejected(m);
    m.room=16ull<<30;
    for (unsigned calls : {1u,2u}) {
        m.exhaust_after=calls;
        rejected(m);
    }
    m.exhaust_after=99;
    m.oom=true;
    bool thrown=false;
    try { (void)m.install233(); } catch (const std::bad_alloc&) { thrown=true; }
    assert(thrown && !m.owner233 && !m.active233.load());
    ++rejects;
    m.oom=false;
}

#endif
int main(int argc, char** argv) {
#ifndef MAYA_EMULATE
    if (!supported()) return 77;
#endif
    Model m;
    m.one_gpu_path();
    assert(!m.ln_one && !m.one_auto && m.ln_win && m.ln_land);
    if (argc==2 && std::string_view(argv[1])=="rows-off") {
        assert(!gg::own_nt(19,1) && !gg::own_nt(19,4) && gg::own_nt(16,1));
#if DS4_TEST_PAIR248 == 1
        assert(!gg::ready248());
#else
        assert(!gg::ready233());
#endif
        return 0;
    }
    assert(gg::own_nt(19,1) && gg::own_nt(19,4) && gg::own_nt(16,1));
    std::vector<block_iq1_s> w(46080*3);
    std::vector<block_q8_K> y(40);
    fill({"xs",2,20,0,2304,0},w,y);
    for (int i=0; i<3; ++i) m.src[i]=reinterpret_cast<const uint8_t*>(w.data()+46080*i);
#if DS4_TEST_PAIR248 == 1
    original::g_iq1_fma=3;
    assert(!m.get(m.L[0]));
    if (argc==1) { rejected(m); return 0; }
    failures(m);
    const int first_mode=std::atoi(argv[1]);
    original::g_iq1_fma=first_mode;
    m.setup();
    const bool full=m.get(m.L[0]), mixed=m.get(m.L[2]);
    assert(full && mixed);
    Layer layer;
    for (int i : {-1,40}) { layer.il=i; assert(!m.get(layer)); }
    layer.il=0; layer.mtp=true;
    assert(!m.get(layer));
    Model control;
    assert(!control.get(control.L[0]));
#else
    std::vector<uint8_t> plan(8+40*384);
#if FIXTURE_TAG == 247
    static_assert(sizeof(gg::planes232::Codes)==FIXTURE_BYTES && alignof(gg::planes232::Codes)==64);
#elif FIXTURE_TAG == 282
    static_assert(sizeof(gg::planes232::Codes)==FIXTURE_BYTES && alignof(gg::planes232::Codes)==1);
#else
    static_assert(sizeof(gg::planes232::Codes)+sizeof(gg::planes232::Meta)==FIXTURE_BYTES);
#endif
#define XS_STRING(x) #x
#define XS_TAG(x) XS_STRING(x)
    std::memcpy(plan.data(),"XS" XS_TAG(FIXTURE_TAG) "v1\n",8);
    plan[8+1]=plan[8+2*384+23]=plan[8+3*384+7]=1;
    if (argc>1) {
        write_profile(plan);
        m.oom=argc==3;
        m.setup233();
        assert(!m.get(m.L[0],{}) && !m.owner233 && (m.samples>0)==m.oom);
        return 0;
    }
    failures(m,plan);
    assert(!m.get(m.L[0],{}));
    m.samples=0;
    std::atomic<bool> stop=false;
    std::thread reader([&]{
        while (!stop.load()) {
            const auto* entry=m.get(m.L[0],{});
            if (entry) assert(entry->codes.size()==3*46080 && m.get(m.L[2],Ent{23}));
            else std::this_thread::yield();
        }
    });
    m.setup233();
    stop.store(true);
    reader.join();
    const auto* full=m.get(m.L[0],{});
    const auto* mixed=m.get(m.L[2],Ent{23});
    assert(full && mixed && full->codes.size()==3*46080 && mixed->codes.size()==2*46080);
#if DS4_TEST_CAP304 == 1
    {
        maya::ds4::cap304::Controller controller;
        std::vector<Ent> jobs={{1},{2},{3},{4}};
        auto* bank=m.active233.load();
        assert(!controller.mask(0,19,1,1,jobs,bank));
        assert(controller.table.setup(40000,150));
        // Share one immutable fixture copy under four keys only for this check.
        auto testbank=*bank;
        for (int i=2;i<=4;++i) testbank[i]=testbank[1];
        const auto mask=controller.mask(0,19,1,1,jobs,&testbank);
        assert(mask==12);
        // The real bank contains only key 1. Its lookup follows the entry, even with shuffled jobs.
        for (int i : {3,0,2,1}) {
            std::swap(jobs[0],jobs[i]);
            assert(m.limited(m.L[0],jobs,mask,i)==(i<2 ? full : nullptr));
            std::swap(jobs[0],jobs[i]);
        }
        jobs[0].n=2;
        jobs[1].src[2]=m.src[2];
        assert(!controller.mask(0,19,2,1,jobs,&testbank));
        jobs={{0},{12},{23}};
        assert(controller.mask(2,16,1,2,jobs,bank)==4);
        assert(!m.limited(m.L[2],jobs,4,2) && m.limited(m.L[2],jobs,0,2)==mixed);
    }
#endif
#if FIXTURE_TAG == 247 || FIXTURE_TAG == 282
    for (auto* entry : {full,mixed}) {
#if FIXTURE_TAG == 247
        assert(reinterpret_cast<uintptr_t>(entry->codes.data())%64==0);
#endif
        // Check every record after gate/up interleaving, including the
        // embedded scales, before testing the row kernels.
        for (size_t j=0;j<entry->codes.size();++j) {
            const size_t src=j<2*46080 ? (j/20%2)*46080+j/40*20+j%20 : j;
            gg::planes232::Codes expected;
            gg::planes232::Meta temp;
            gg::planes232::encode(w[src],expected,temp);
            assert(!std::memcmp(&entry->codes[j],&expected,sizeof(expected)));
        }
    }
#else
    assert(full->meta.size()==3*46080 && mixed->meta.size()==2*46080);
#endif
    assert(!m.get(m.L[3],Ent{7}) && !m.get(m.L[0],{},1) && !m.get(m.L[0],Ent{1,2}));
    for (int e : {-1,0,2,384}) assert(!m.get(m.L[0],Ent{e}));
    for (int i=0;i<3;++i) {
        Ent ent;
        ent.src[i]=m.src[i];
        assert(!m.get(m.L[0],ent));
    }
    assert(!m.install233() && full==m.get(m.L[0],{}));
#endif
    const void* input[2]{y.data(),y.data()+20};
    unsigned bytes=0, eligible=0, fallback=0;
    auto compare = [&](bool down,Pilot p,int nt,int start,int end,
                       int variant,bool packed,float limit) {
        gg::IqCpu f{};
        f.tg=f.td=19;
        f.n_embd=5120; f.n_ff=2304; f.gu_row=1000; f.d_row=450;
        f.gu_act=f.d_act=15;
        if (variant==1) f.gu_act=f.d_act=14;
        if (variant==2) f.n_embd=4096;
        if (variant==3) f.td=16;
        const uint8_t* gate=m.src[variant==4 ? 1 : 0];
        const uint8_t* up=m.src[variant==5 ? 2 : 1];
        const uint8_t* d=m.src[variant==6 ? 1 : 2];
        constexpr int stride=5128;
        std::vector<float> a(nt*stride,1234.5f),b=a;
        for (int arm=0; arm<2; ++arm) {
            float* dst[2]{(arm ? b : a).data()+4,nullptr};
            if (nt==2) dst[1]=dst[0]+stride;
            gg::originals=0;
#ifdef MAYA_EMULATE
            emu::lanes.clear();
#endif
            if (down) {
                if (arm) gg::iq_cpu_down(f,d,input,nt,dst,start,end,p);
                else gg::iq_cpu_down(f,d,input,nt,dst,start,end);
            } else {
                if (arm) gg::iq_cpu_gate_up(f,gate,up,input,nt,dst,start,end,limit,p);
                else gg::iq_cpu_gate_up(f,gate,up,input,nt,dst,start,end,limit);
            }
            assert(gg::originals==(arm && packed ? 0u : down ? 1u : 2u));
            for (int t=0;t<nt;++t) {
                assert(dst[t][-1]==1234.5f && dst[t][end]==1234.5f);
                if (start) assert(dst[t][start-1]==1234.5f);
                for (int r=start;r<end;++r) assert(std::isfinite(dst[t][r]) && dst[t][r]!=1234.5f);
            }
        }
        assert(!std::memcmp(a.data(),b.data(),a.size()*sizeof(float)));
        (packed ? eligible : fallback)+=nt*(end-start);
        bytes+=nt*(end-start)*sizeof(float);
    };
#if DS4_TEST_PAIR248 == 1
    for (int mode : {first_mode}) {
#else
    for (int mode=0;mode<4;++mode) {
#endif
        original::g_iq1_fma=mode;
        compare(false,full,1,0,2304,0,true,0);
        compare(true,full,1,0,5120,0,true,0);
        compare(false,mixed,1,17,81,0,true,0.07f);
        compare(true,mixed,1,23,87,3,false,0);
        for (bool down : {false,true}) {
            compare(down,Pilot{},1,64,128,0,false,0);
            compare(down,full,2,64,128,0,false,0);
            compare(down,full,1,64,128,1,false,0);
            compare(down,full,1,64,128,2,false,0);
#if DS4_TEST_PAIR248 != 1
            compare(down,full,1,64,128,down ? 6 : 4,false,0);
#endif
        }
#if DS4_TEST_PAIR248 == 1
        compare(false,full,1,2303,2304,0,true,0);
        compare(true,full,1,5119,5120,0,true,0);
        for (int off : {0,2}) {
            original::g_iq1_fma=off;
            for (bool down : {false,true}) compare(down,full,1,64,128,0,false,0);
        }
#else
        compare(false,full,1,64,128,5,false,0);
#if FIXTURE_TAG != 233
        compare(false,full,1,2303,2304,0,true,0);
        compare(false,mixed,1,2219,2304,0,true,0.07f);
        // Check every gate and up before clamping or SiLU can mask a mismatch.
        // Start on an odd row in the second check and include both endpoints.
        for (int first : {0,2219}) {
            const int count=2304-first;
            std::vector<float> raw(2*count+2,1234.5f),ref(count);
            gg::rows233(*full,0,input[0],raw.data()+1,2*first,2*2304);
            assert(raw.front()==1234.5f && raw.back()==1234.5f);
            for (int matrix : {0,1}) {
                float* dst=ref.data();
                original::iq1s_rows_n(m.src[matrix],1000,5120,input,1,&dst,first,2304);
                for (int j=0;j<count;++j)
                    assert(!std::memcmp(&ref[j],&raw[1+2*j+matrix],sizeof(float)));
            }
        }
#endif
#endif
    }
#if DS4_TEST_PAIR248 == 1
    assert(rejects==22 && eligible==7490 && fallback==960);
    std::printf("%d rejected setups, %u paired outputs, %u fallback outputs, %u bytes checked\n",
#else
    std::printf("%d rejected setups, %u packed outputs, %u fallback outputs, %u bytes checked\n",
#endif
                rejects,eligible,fallback,bytes);
}
