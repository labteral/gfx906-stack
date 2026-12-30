// Test executable only. The production selector stays in this translation unit.
#include <atomic>
#include <cassert>
static int width264=4096,checks264=0;
#define iq_cpu_down stock264
#include "iq_down264.inc"
#undef iq_cpu_down

namespace maya::ds4::gguf {
static std::atomic<int> arm264{0},hits264{0},other264{0};
static bool available264=false;

#if defined(IQ_X86) && !defined(_MSC_VER)
static void read264(int arm,const uint8_t* w,size_t rb,int n,const void* const* a,
                    int nt,float* const* o,int r0,int r1) {
    if (arm==1) return kc::iq2v::rows(1,w,rb,n,a,nt,o,r0,r1);
    signs263::rows(w,static_cast<const block_q8_K*>(a[0]),o[0],r0,r1);
}
#endif

extern "C" bool setup264(int width,bool iq1) {
    // Test the XS session setting and the bare HIP default separately.
    // Only IQ2 streaming calibration can take the alternate row length.
    width264=width;
    iq_cpu_iq1s_rows(iq1);
    iq_cpu_prepare_rows(19);
    iq_cpu_prepare_rows(16);
#if defined(IQ_X86) && !defined(_MSC_VER)
    if (!isa().avx2 || !isa().f16c) return false;
    assert(tv_n()==4096 && checks264==5);
    for (int arm : {1,2}) {
        auto check=[arm](const uint8_t* w,size_t rb,int n,const void* const* a,
                         int nt,float* const* out,int r0,int r1) {
            read264(arm,w,rb,n,a,nt,out,r0,r1);
        };
        if (!iq1v_check_exact<2304>(GGML_TYPE_IQ2_XXS,check,1)) return false;
    }
    available264=true;
#endif
    return available264;
}

// The integer codes describe the first branch reached on single-position calls.
extern "C" int selected264(int type) {
#if defined(IQ_X86) && !defined(_MSC_VER)
    if (!available264) return -1;
    if (type==19) {
        if (fast_iq1s_cfg().ok) return 5+fast_iq1s_cfg().fma;
        return own_nt(type,1)?1+g_iq1_fma:0;
    }
    if (fast_iq2xxs_use(1)) return 6;
    if (!own_nt(type,1)) return 0;
    return g_iq2v ? 2+g_iq2v : g_ct16 ? 2 : 1;
#else
    return -1;
#endif
}

// Only the main thread switches arms, after the previous pool batch has joined.
extern "C" void switch264(int arm,bool dry) {
    hits264=0;
    other264=0;
    arm264.store(arm+(dry?4:0),std::memory_order_relaxed);
}
extern "C" int count264(bool other) { return (other?other264:hits264).load(); }

void iq_cpu_down(const IqCpu& f,const uint8_t* down,const void* const* hq,
                 int nt,float* const* out,int r0,int r1) {
    const int mode=arm264.load(std::memory_order_relaxed),arm=mode&3;
    const bool use=available264 && arm && nt==1 && f.tg==19 && f.td==16 && f.d_act==15 &&
                   f.n_ff==2304 && f.n_embd==5120 && f.d_row==9*66 && f.h_bytes==9*292 &&
                   r0>=0 && r0<r1 && r1<=f.n_embd;
    if (mode&4) (use?hits264:other264).fetch_add(r1-r0,std::memory_order_relaxed);
#if defined(IQ_X86) && !defined(_MSC_VER)
    if (use) {
        float* dest=out[0]+r0;
        return read264(arm,down,f.d_row,f.n_ff,hq,nt,&dest,r0,r1);
    }
#endif
    stock264(f,down,hq,nt,out,r0,r1);
}
} // namespace maya::ds4::gguf
