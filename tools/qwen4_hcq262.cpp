// Compare complete narrow HC outputs. The driver captures only synthetic data.
#include "gfx906_lanes.hpp"

#if STRATA_TEST_HCF266 == 1
// Full row and bank masks only. Read a valid source even for a
// zero-filled edge lane so every lane participates in the exchange.
static int source266(int tid, int op) {
    const int lane=tid&63, row=lane&~15, col=lane&15;
    if (op<=0xff) return (lane&~3) | ((op >> (2*(col&3)))&3);
    if (op==0x104) return col<12 ? lane+4 : -1;
    if (op==0x114) return col>=4 ? lane-4 : -1;
    assert(op==0x128);
    return row+((col+16-8)&15);
}
static int peer266(int tid, int op, int rows, int banks, bool zero, bool corrupt) {
    assert(rows==15 && banks==15 && zero);
    if (corrupt && op==0x114) op=0x104;
    return std::max(0,source266(tid,op));
}
static int value266(int tid, int op, int data, bool corrupt) {
    if (corrupt && op==0x114) op=0x104;
    return source266(tid,op)<0 ? 0 : data;
}
#define __builtin_amdgcn_mov_dpp(value,op,rows,banks,zero) \
    value266(threadIdx.x,op,(co_await Exchange<int>(LaneOp::Read,__LINE__,64,value, \
        peer266(threadIdx.x,op,rows,banks,zero,wrong))),wrong)
#endif

static int peer262(int lane, unsigned mode, bool corrupt) {
    assert(mode < 0x8000 && (mode & 1023) == 31);
    if (corrupt && mode == 0x401f) mode = 0x201f;
    return (lane & 31) ^ (mode >> 10);
}
#define __builtin_amdgcn_ds_swizzle(value,control) \
    (co_await Exchange<int>(LaneOp::Read,__LINE__,32,value,peer262(threadIdx.x,control,wrong)))
#include "qwen4_hc_replay.hpp"

template<class V> void emit(const V& v) {
    const auto n = std::fwrite(v.data(),sizeof(v[0]),v.size(),stdout);
    assert(n == v.size());
}

int main() {
#if STRATA_TEST_HCQ262 == 1
    constexpr bool compact = true;
#else
    constexpr bool compact = false;
#endif
    for (T=1; T<=4; ++T) {
        selected = 0;
        select_hc(T);
        assert(selected == (T==3 ? 4 : T));
        for (int flags=0; flags<8; ++flags) {
            Data d(flags == 4 ? 0 : flags); // Include a zero activation row when Q8 is enabled.
            auto o = selected == 4 ? replay<4,compact>(d,flags)
                   : selected == 2 ? replay<2,compact>(d,flags) : replay<1,compact>(d,flags);
            emit(o.r); emit(o.lo); emit(o.rs); emit(o.inj); emit(o.mixed); emit(o.part); emit(o.q8);
        }
    }
    assert(!incorrect_sums);
    if constexpr (compact) {
        T=4;
        wrong=true;
        replay<4,true>(Data(7),7);
        assert(incorrect_sums > 0);
        std::fprintf(stderr,"hcq262 rejected %d incorrect headers\n", incorrect_sums);
    }
#if STRATA_TEST_HCF266 == 1
    static_assert(!compact);
    T=4;
    Data data(7);
    auto ref=replay<4>(data,7);
    wrong=true;
    auto bad=replay<4>(data,7);
    int changed=0;
    for (int i=0;i<T*N;++i) changed+=!equal(ref.mixed[i],bad.mixed[i]);
    assert(changed>0);
    std::fprintf(stderr,"hcf266 rejected %d incorrect mixed values\n",changed);
#endif
    assert(!std::ferror(stdout));
}
