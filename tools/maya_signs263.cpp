// Bitwise IQ2_XXS down test. Uses only synthetic blocks and the pinned ggml tables.
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#ifdef NDEBUG
#error "Run the IQ2 checks with assertions."
#endif
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

#ifdef MAYA_EMULATE
#define MAYA_SIGNS263
#include "maya_iq1_single_emu.hpp"
#define IQ_F16C
#define IQ_AVX2
namespace emu {
inline auto _mm256_slli_epi32(__m256i a,int n) {
    return make<uint32_t,32>([&](int i){return as<uint32_t>(a)[i]<<n;});
}
inline auto _mm256_srli_epi32(__m256i a,int n) {
    return make<uint32_t,32>([&](int i){return as<uint32_t>(a)[i]>>n;});
}
inline auto _mm256_slli_epi16(__m256i a,int n) {
    return make<uint16_t,32>([&](int i){return unsigned(as<uint16_t>(a)[i])<<n;});
}
inline auto _mm256_blend_epi16(__m256i a,__m256i b,int ctrl) {
    return make<uint16_t,32>([&](int i){return as<uint16_t>((ctrl>>(i%8))&1 ? b : a)[i];});
}
inline auto _mm256_xor_si256(__m256i a,__m256i b) {
    return zip<uint32_t>(a,b,[](auto x,auto y){return x^y;});
}
inline auto _mm256_set1_epi32(int n) { return make<int,32>([&](int){return n;}); }
inline auto _mm256_set1_epi64x(long long n) { return _mm256_set_epi64x(n,n,n,n); }
inline auto _mm256_setr_epi64x(long long a,long long b,long long c,long long d) {
    return _mm256_set_epi64x(d,c,b,a);
}
template<class... T> inline auto _mm_setr_epi8(T... t) { return __m128i{uint8_t(t)...}; }
// The native shuffle transports sign bits, including encodings of NaNs.
inline auto _mm256_castps_si256(__m256i a) { return a; }
inline auto _mm256_castsi256_ps(__m256i a) { return a; }
inline auto _mm256_shuffle_ps(__m256i a,__m256i b,int m) {
    return make<uint32_t,32>([&](int i){
        return as<uint32_t>(i%4<2 ? a : b)[4*(i/4) + ((m>>(2*(i%4)))&3)];
    });
}
inline auto _mm256_load_si256(const void* ptr) {
    assert(uintptr_t(ptr)%32==0);
    return load<32>(ptr);
}
inline auto _mm256_permute2x128_si256(__m256i a,__m256i b,int m) {
    assert(m==0x20 || m==0x31);
    return make<uint8_t,32>([&](int i){return (i<16?a:b)[(m&1)*16+(i&15)];});
}
inline auto tab4(const uint64_t* t,unsigned a,unsigned b,unsigned c,unsigned d) {
    return _mm256_set_epi64x(t[d],t[c],t[b],t[a]);
}
#else
#include <cpuid.h>
#include <immintrin.h>
#define IQ_F16C __attribute__((target("avx2,fma,f16c")))
#define IQ_AVX2 __attribute__((target("avx2,fma")))
#include "features.inc"
namespace native {
#include "table.inc"
#endif
#include "sum.inc"
#include "maya_signs263.hpp"
#include "fault323.inc"

IQ_F16C static void fault_positions() {
    // Exactly one active block. All 32 entries start at zero (eight 8s).
    // Entry 255 sums to 203, so the substituted byte cannot cancel.
    std::array<block_q8_K,9> y{};
    for (auto& b : y) {
        b.d=1.f;
        for (auto& x : b.qs) x=1;
    }
    auto compare = [&](int block, int chunk, int field, int sign, bool hit, bool active) {
        uint8_t w[9*66]{};
        auto* p=w+66*block;
        p[1]=active ? 0x3c : 0; // binary16 1.0 or zero
        auto* q=p+2+8*chunk;
        q[field]=hit ? 255 : 0;
        uint32_t mask=sign<0 ? 127u<<(7*field) : 0;
        std::memcpy(q+4,&mask,4);
        float clean=-1.f,bad=-1.f;
        signs263::rows(w,y.data(),&clean,0,1);
        fault323::rows(w,y.data(),&bad,0,1);
        assert(clean==(active ? 248.f + sign*(hit ? 203.f : 64.f)/8 : 0.f));
        assert(bad==(active ? 248.f + sign*8.f : 0.f));
    };
    compare(0,0,0,1,false,true);
    compare(8,7,3,1,true,false);
    for (int i=0;i<9;++i) for (int j=0;j<8;++j)
        for (int k=0;k<4;++k) for (int sign : {-1,1})
            compare(i,j,k,sign,true,true);
}

IQ_F16C static void masks() {
    // All 128 sign codes and 16 scales in every field and lane.
    for(unsigned q=0;q<2048;++q) {
        alignas(32) uint32_t words[8]{};
        alignas(32) uint8_t expected[32]{},actual[32]{};
        for(unsigned j=0;j<8;++j) {
            words[j]=((q/128+j)&15u)<<28;
            for(unsigned k=0;k<4;++k) {
                unsigned v=(q+17*j+47*k)&127;
                words[j]|=v<<(7*k);
                expected[4*j+k]=ksigns_iq2xs[v];
            }
        }
        auto got=signs263::prep(_mm256_loadu_si256((const __m256i*)words));
        _mm256_store_si256((__m256i*)actual,got);
        assert(!std::memcmp(expected,actual,32));
    }
}

using Sum=std::array<int32_t,8>;
static Sum dot(const uint8_t* src,const block_q8_K& y) {
    Sum acc{};
    for(int chunk=0;chunk<8;++chunk) {
        const uint8_t* q=src+2+8*chunk;
        uint32_t word;
        std::memcpy(&word,q+4,4);
        int c=2*int(word>>28)+1;
        for(int group=0;group<4;++group) {
            uint8_t bits=ksigns_iq2xs[(word>>(7*group))&127];
            auto grid=iq2xxs_grid[q[group]];
            for(int j=0;j<8;++j) {
                int k=group*8+j;
                int x=y.qs[chunk*32+k];
                // Match VPSIGNB including its byte wrap at -128.
                if ((bits>>j)&1) x=int8_t(-x);
                acc[k/4]+=int((grid>>(j*8))&255)*x*c;
            }
        }
    }
    return acc;
}
static float half(uint16_t h) {
    int e=(h>>10)&31;
    assert(e!=31);
    return std::ldexp(float((h&1023)+(e?1024:0)),e?e-25:-24)*(h&32768?-1.f:1.f);
}
static uint32_t state=0x9ea142b5u;
static uint32_t next() {
    state=1664525u*state+1013904223u;
    return state;
}
IQ_F16C int verify() {
    static_assert(std::endian::native==std::endian::little);
    fault_positions();
    masks();
    constexpr int n=5120,nb=9,rb=66*nb;
    int rows=0,base=0;
    for(int trial=0;trial<5;++trial) {
        int begin=trial==0 ? 0 : 17*trial;
        int end=trial==0 ? n : n-13*trial;
        int skew=trial*3;
        std::vector<uint8_t> bytes(n*rb+skew);
        auto w=bytes.data()+skew;
        std::array<block_q8_K,nb> y{};
        for(int i=0;i<nb;++i) {
            y[i].d=(trial==4 ? 0.f : std::ldexp(float(int(next()>>24)-128),-11-i));
            for(auto& x:y[i].qs)
                x=trial==1 ? -128 : trial==2 ? 127 : int8_t(next()>>24);
        }
        for(int r=begin;r<end;++r) for(int i=0;i<nb;++i) {
            auto ptr=w+rb*r+66*i;
            int id=base++%63488;
            uint16_t scale=uint16_t(id%31744+(id>=31744 ? 32768 : 0));
            std::memcpy(ptr,&scale,2);
            for(int j=2;j<66;++j) ptr[j]=uint8_t(next()>>24);
            if(trial==1 || trial==2) for(int j=9;j<66;j+=8) ptr[j]|=240;
        }
        constexpr float guard=-12345.25f;
        std::vector<float> z(n+2,guard);
#ifdef MAYA_EMULATE
        lanes.clear();
#endif
        // Both the input row offset and our caller's output offset matter.
        for(int r=begin;r<end;) {
            int stop=std::min(end,r+1+int(next()%173));
            signs263::rows(w,y.data(),z.data()+r+1,r,stop);
            r=stop;
        }
        for(int r=-1;r<=n;++r) {
            if(r<begin || r>=end) {
                assert(z[r+1]==guard);
                continue;
            }
            float sums[8]{};
            for(int i=0;i<nb;++i) {
                auto p=w+rb*r+66*i;
                Sum d=dot(p,y[i]);
#ifdef MAYA_EMULATE
                assert(d==lanes.at((r-begin)*nb+i));
#endif
                uint16_t bits;
                std::memcpy(&bits,p,2);
                for(int j=0;j<8;++j) sums[j]=std::fma(half(bits)*y[i].d,float(d[j]),sums[j]);
            }
            for(int step=4;step;step/=2)
                for(int j=0;j<step;++j) sums[j]+=sums[j+step];
            float expected=0.125f*sums[0];
            assert(std::bit_cast<uint32_t>(expected)==std::bit_cast<uint32_t>(z[r+1]));
            ++rows;
        }
#ifdef MAYA_EMULATE
        assert(lanes.size()==size_t(end-begin)*nb);
#endif
    }
    assert(rows==25300 && base==rows*nb);
    std::printf("65536 masks, %d rows, %d blocks, 63488 finite scale encodings, 310 guards\n",rows,base);
    return 0;
}
} // namespace
int main() {
#ifdef MAYA_EMULATE
    return emu::verify();
#else
    return supported() ? native::verify() : 77;
#endif
}
