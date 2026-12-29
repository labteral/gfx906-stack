// CPU emulation of both launchers and every lane's source/destination indices.
// Memory transactions become checked memcpy calls, including the scalar tail.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "strata/core/geometry.hpp"
#include "strata/kernels/elementwise.hpp"
using strata::kernels::MappedCopy;
static constexpr auto model = strata::core::kCompiledGeometry;
static_assert(model.n_embd==2048 && model.hc==4 && model.n_head==16);

#define STRATA_HIP_GFX906 1
#define STRATA_TEST_MAPPED205 1
#define __global__
using cudaStream_t = void*;
struct dim3 {
    unsigned x,y;
    dim3(unsigned a=1,unsigned b=1):x(a),y(b) {}
};
static dim3 gridDim,blockDim,blockIdx,threadIdx;
static int stream_id;
static void* const stream_ptr=&stream_id;
static constexpr int limit=8192*8+640;
alignas(64) static int32_t input[limit],output[limit];
static int32_t source[limit],ref[limit];
static unsigned char hits[limit];
static unsigned blocks,duplicates,vector_words,scalar_words,launches,individual,checks;
static bool compact;
static void access_words(const MappedCopy& c,int64_t i,int n) {
    assert(i>=0 && n*(i+1)<=c.words);
    const auto src=(uintptr_t)c.src, dst=(uintptr_t)c.dst;
    assert(src>=(uintptr_t)input && dst>=(uintptr_t)output);
    const bool vector=(src%16==0 && dst%16==0 && c.words%4==0);
    assert(n==(vector?4:1));
    const auto r=(src-(uintptr_t)input)/4+i*n,w=(dst-(uintptr_t)output)/4+i*n;
    assert(r+n<=limit && w+n<=limit);
    for (int j=0;j<n;++j) {
        assert(ref[w+j]==int(r+j));
        if (hits[w+j]++) {
            assert(!compact && hits[w+j]==2 && source[w+j]==int(r+j));
            ++duplicates;
        }
        source[w+j]=int(r+j);
    }
    std::memcpy(output+w,input+r,n*4);
    (vector?vector_words:scalar_words)+=n;
}
#include "kernels.inc"
static void check_launch(const char* label) {
    assert(std::strcmp(label,compact?"copy_mapped205":"copy_from_mapped_multi")==0);
    ++checks;
}
static void copy_from_mapped(float*,const float*,int64_t,void* stream) {
    assert(stream==stream_ptr);
    ++individual;
}
static void copy_i32_from_mapped(int32_t*,const int32_t*,int64_t,void* stream) {
    assert(stream==stream_ptr);
    ++individual;
}
static void emulate(dim3 grid,unsigned threads,int shared,void* stream,MappedCopies a,unsigned bx=0) {
    assert(stream==stream_ptr && shared==0 && threads==256 && launches++==0);
    gridDim=grid;
    blockDim=threads;
    compact=bx!=0;
    blocks=grid.x*grid.y;
    assert(!compact || grid.y==1);
    for (unsigned y=0;y<grid.y;++y) for (unsigned x=0;x<grid.x;++x) {
        blockIdx=dim3(x,y);
        for (unsigned lane=0;lane<threads;++lane) {
            threadIdx=dim3(lane);
            if (compact) copy_mapped205_kernel(a,bx);
            else copy_from_mapped_multi_kernel(a);
        }
    }
}
#include "dispatch.inc"

static void clear() {
    blocks=duplicates=vector_words=scalar_words=launches=individual=checks=0;
    compact=false;
    std::fill_n(hits,limit,0);
    std::fill_n(source,limit,-1);
    std::fill_n(output,limit,-37);
}
static MappedCopies shape(int T,int max_t_,int s,int d) {
    constexpr int base[5]={16,48,144,416,480};
    int src[5],dst[5];
    std::fill_n(ref,limit,-1);
    for (int k=0;k<5;++k) {
        src[k]=base[k]+(s==4?0:(s+k)%4);
        dst[k]=base[k]+(d==4?0:(d+k)%4);
    }
    auto expect=[&](int k,int at,int len) {
        for (int j=at;j<at+len;++j) ref[dst[k]+j]=src[k]+j;
    };
    expect(0,0,T);
    expect(1,0,8*T);
    expect(2,0,32*T);
    expect(3,0,2);
    expect(4,0,T*8192);
    expect(1,8*max_t_-4,4);
    expect(2,32*max_t_-16,16);
    auto tok_=output+dst[0],step_=output+dst[1],pos_=output+dst[2],row_=output+dst[3],Rin_=output+dst[4];
    auto m_tok_=input+src[0],m_step_=input+src[1],m_pos_=input+src[2],m_row_=input+src[3],window_R_=input+src[4];
    const int64_t HCN=model.hc*model.n_embd;
    const auto* g_=&model;
#include "round.inc"
    MappedCopies a{};
    std::copy_n(in,7,a.c);
    return a;
}
static void check_output() {
    assert(checks==1 && launches==1 && !individual);
    for (int i=0;i<limit;++i) {
        assert(source[i]==ref[i]);
        assert(output[i]==(ref[i]<0 ? -37 : input[ref[i]]));
        assert(hits[i]==(ref[i]<0?0:1) || (!compact && hits[i]==2));
    }
}
static void guards() {
    auto a=shape(3,4,0,0);
    assert(mapped205_small(a,7)==6);
    for (int n=0;n<=8;++n) if (n!=7) assert(!mapped205_small(a,n));
    for (int k=0;k<7;++k) {
        auto wrong=a;
        ++wrong.c[k].words;
        assert(!mapped205_small(wrong,7));
        wrong=a;
        wrong.c[k].src=nullptr;
        assert(!mapped205_small(wrong,7));
        wrong=a;
        wrong.c[k].dst=reinterpret_cast<unsigned char*>(wrong.c[k].dst)+1;
        assert(!mapped205_small(wrong,7));
    }
    for (int max_t:{3,4}) for (int k:{1,2,5,6}) for (int j:{0,1}) {
        auto wrong=shape(3,max_t,0,0);
        if (j) wrong.c[k].src=static_cast<const int32_t*>(wrong.c[k].src)+1;
        else wrong.c[k].dst=static_cast<int32_t*>(wrong.c[k].dst)+1;
        assert(!mapped205_small(wrong,7));
    }
    // Keep all four pointer differences mutually consistent. Only offsets
    // for the odd row 2*cap-1 at cap in [T,8] may take the compact path.
    for (int t=1;t<=8;++t) for (int words=0;words<=68;++words) {
        auto probe=shape(t,t,0,0);
        auto& c=probe.c;
        c[5].src=static_cast<const int32_t*>(c[1].src)+words;
        c[5].dst=static_cast<int32_t*>(c[1].dst)+words;
        c[6].src=static_cast<const int32_t*>(c[2].src)+4*words;
        c[6].dst=static_cast<int32_t*>(c[2].dst)+4*words;
        int expected=0;
        for (int cap=t;cap<=8;++cap) if (words==4*(2*cap-1)) expected=cap==t?4:6;
        assert(mapped205_small(probe,7)==expected);
    }
    auto wide=a;
    for (int k:{0,1,2,4}) wide.c[k].words=wide.c[k].words/3*9;
    assert(!mapped205_small(wide,7));
    a=shape(3,4,0,0);
    for (auto v:{"0","1 ","01","true",""}) {
        assert(!setenv("STRATA_GFX906_MAPPED205",v,1));
        clear();
        candidate(a.c,7,stream_ptr);
        check_output();
        assert(!compact && blocks==168);
    }
    assert(!setenv("STRATA_GFX906_MAPPED205","1",1));
    assert(!setenv("STRATA_MTP_MULTI_COPY","0",1));
    clear();
    candidate(a.c,7,stream_ptr);
    assert(!launches && individual==7 && !checks);
    assert(!unsetenv("STRATA_MTP_MULTI_COPY"));
    for (int n:{0,1,2,3,6,8}) {
        clear();
        candidate(a.c,n,stream_ptr);
        assert(!compact && launches==unsigned(n>0));
    }
}
int main() {
    for (int i=0;i<limit;++i) input[i]=int32_t(unsigned(i)*2654435761u);
    int cases=0;
    unsigned words=0,old_blocks=0,new_blocks=0,extra_words=0,vector=0,scalar=0;
    for (int cap=1;cap<=8;++cap) for (int t=1;t<=cap;++t)
        for (int skew=0;skew<=16;++skew) {
            const int s=skew/4,d=skew==16?4:skew%4;  // 16 rotations plus all buffers aligned
            auto a=shape(t,cap,s,d);
            const unsigned bx=std::min(t*8,32);
            const unsigned extra=t==cap?20:0;
            const unsigned length=unsigned(t*8233+22)-extra;
            clear();
            original(a.c,7,stream_ptr);
            check_output();
            assert(!compact && blocks==bx*7 && duplicates==extra);
            const unsigned v=vector_words,u=scalar_words;
            assert(v+u==length+extra);
            old_blocks+=blocks;
            extra_words+=duplicates;
            if (!cases) {
                clear();
                candidate(a.c,7,stream_ptr);
                check_output();
                assert(!compact && blocks==bx*7);
                assert(!setenv("STRATA_GFX906_MAPPED205","1",1));
            }
            clear();
            candidate(a.c,7,stream_ptr);
            check_output();
            assert(compact && blocks==bx+(t==cap?4:6) && duplicates==0);
            assert(vector_words+scalar_words==length && vector_words<=v && scalar_words<=u);
            words+=length;
            vector+=vector_words;
            scalar+=scalar_words;
            new_blocks+=blocks;
            ++cases;
        }
    guards();
    std::printf("%d %u %u %u %u %u %u\n",cases,words,vector,scalar,old_blocks,new_blocks,extra_words);
}
