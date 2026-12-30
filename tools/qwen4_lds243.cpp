// Run the actual post-tile code after staging all producers and then wave 0.
// No timings. No claim about inter-wave scheduling or hardware barriers.
#include <bit>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <type_traits>

using std::size_t;
using float4 = float __attribute__((ext_vector_type(4)));
using int4 = int __attribute__((ext_vector_type(4)));
static float4 make_float4(float a, float b, float c, float d) { return {a,b,c,d}; }
static struct { int x; } threadIdx;
static int barriers;
static void __syncthreads() { ++barriers; }
struct DQ8 { static constexpr int BYTES=272, KH=0, KM=0; };
template<bool Q5> struct DKq { static constexpr int BYTES=Q5 ? 176 : 144, KH=0, KM=1; };
struct DQ6 { static constexpr int BYTES=210, KH=1, KM=0; };
struct DIq4xs { static constexpr int BYTES=136, KH=0, KM=0; };

#include "active.inc"

static int outputs, cells, guards, wrong_order;
#if defined(STRATA_TEST_WIDE252)
static constexpr int mode=STRATA_TEST_WIDE252;
#else
static constexpr int mode=STRATA_TEST_LDS243;
#endif
static constexpr float sentinel=-12345678.0f;

static float partial(int pattern, int wave, int k) {
    if (pattern==0) return float(1+4*k+wave);  // distinct across all writers
    if (pattern==1) {
        const float terms[]={0x1p28f, 1.0f, -0x1p28f, 0.5f};
        return terms[wave];
    }
    if (k%37==0) return -0.0f;
    uint32_t u=uint32_t(4*k+wave)*2654435761u;
    return std::bit_cast<float>((u&0x807fffffu)|((80+((u>>12)%91))<<23));
}

static float reference(int pattern, int k) {
    const float a=partial(pattern,0,k), b=partial(pattern,1,k);
    const float c=partial(pattern,2,k), d=partial(pattern,3,k);
    const float sum=(a+b)+(c+d);
    if (pattern==1 && sum!=((a+b)+c)+d) ++wrong_order;
    return sum;
}

static void same(float a, float b) {
    assert(std::bit_cast<uint32_t>(a)==std::bit_cast<uint32_t>(b));
}

template<int TN, class Storage>
static void verify_slots(const Storage& ls, bool moved) {
    // All producer values are unique. A collision, hole or wrong address fails
    // even if the corresponding reader makes the same mistake.
    float data[3*64*8*TN];
    static_assert(sizeof(ls)>=sizeof(data));
    std::memcpy(data,&ls,sizeof(data));
    for (int w=1; w<4; ++w)
        for (int lane=0; lane<64; ++lane)
            for (int i=0; i<8; ++i)
                for (int j=0; j<TN; ++j) {
                    const int pos=moved ? 64*i+lane : 8*(8*(lane%8)+i)+lane/8;
                    same(data[((w-1)*512+pos)*TN+j],partial(0,w,(8*lane+i)*TN+j));
                    ++cells;
                }
}

template<int TN, class D=void>
static void block(int pattern, int ncols=0, int nout=0, int c0=0) {
    constexpr bool hc=std::is_same_v<D,void>;
    constexpr int row0=64;
    constexpr int cap=128*64;
    using Storage=std::conditional_t<hc,HcLds<TN>,Lds<D,TN>>;
    alignas(16) Storage ls;
    std::memset(&ls,0xff,sizeof(ls));
    alignas(16) float y[cap];
    if constexpr (!hc) for (float& f:y) f=sentinel;
    for (int step=0; step<4; ++step) {
        const int w=(step+1)%4;
        if (!w && pattern==0) {
#if defined(STRATA_TEST_WIDE252)
            constexpr bool pair=!hc && TN==4 && (std::is_same_v<D,DQ8> || std::is_same_v<D,DKq<true>>);
            verify_slots<TN>(ls,mode==4 || (mode==2 && pair) || (mode==3 && !pair));
#else
            if constexpr (hc) verify_slots<TN>(ls,mode==1);
            else verify_slots<TN>(ls,mode==2 && (TN==2 || (!std::is_same_v<D,DQ8> && !std::is_same_v<D,DKq<true>>)));
#endif
        }
        for (int l=0; l<64; ++l) {
            const int lane=(l*17+step*11)%64;
            threadIdx.x=64*w+lane;
            float acc[8][TN];
            for (int i=0; i<8; ++i)
                for (int j=0; j<TN; ++j)
                    acc[i][j]=partial(pattern,w,(8*lane+i)*TN+j);
            barriers=0;
            if constexpr (hc) hc_quarters<TN>(ls,acc);
            else dense<D,TN>(ls,acc,y,nout,ncols,row0,c0);
            assert(barriers==2);
            if (hc && !w)
                for (int i=0; i<8; ++i)
                    for (int j=0; j<TN; ++j) {
                        same(acc[i][j],reference(pattern,(8*lane+i)*TN+j));
                        ++outputs;
                    }
        }
    }
    if constexpr (!hc) {
        for (int idx=0; idx<cap; ++idx) {
            const int r=idx%nout-row0, c=idx/nout-c0;
            if (r<0 || c<0 || c>=8*TN || c+c0>=ncols) {
                same(y[idx],sentinel);
                ++guards;
                continue;
            }
            const int lane=8*(c/TN)+r/8;
            same(y[idx],reference(pattern,(8*lane+r%8)*TN+c%TN));
            ++outputs;
        }
    }
}

template<int TN>
static void cases() {
    for (int p=0; p<3; ++p) {
        block<TN>(p);
        for (int t=TN==2 ? 9 : 17; t<=(TN==2 ? 16 : 64); ++t)
            for (int c0=0; c0<t; c0+=8*TN) {
                const int rows=64+8*(1+t%8);
                block<TN,DQ8>(p,t,rows,c0);
                block<TN,DKq<false>>(p,t,rows,c0);
                block<TN,DKq<true>>(p,t,rows,c0);
                block<TN,DQ6>(p,t,rows,c0);
                block<TN,DIq4xs>(p,t,rows,c0);
            }
    }
}

int main() {
    cases<2>();
    cases<4>();
    assert(wrong_order*3==outputs && cells>0 && guards>0);
    std::fprintf(stderr,"PASS  mode=%d, %d FP32 outputs, %d quarter cells, %d guards, %d order controls\n",
                 mode,outputs,cells,guards,wrong_order);
}
