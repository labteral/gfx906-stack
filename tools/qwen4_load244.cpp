// Check the wide kernels' global reads independently of their decode math.
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <type_traits>

using std::size_t;
struct alignas(16) int4 { int x,y,z,w; };
using half2=uint32_t;
#define __device__
#define __forceinline__ inline
#include "load.inc"

static_assert(sizeof(int4)==16 && alignof(int4)==16 && sizeof(int)==4);
static_assert(sizeof(Q81Block)==36 && alignof(Q81Block)==4 && offsetof(Q81Block,qs)==4);
static_assert(sizeof(Raw)==112 && offsetof(Raw,hdr)==96);
static_assert(std::is_trivially_copyable_v<Raw>);

template<class D> __attribute__((noinline))
void weight(const uint8_t* b,int q,Raw& raw) { D::load(b,q,raw); }

struct Count {
    int cases=0, bytes=0, vec=0, off=0, word=0, odd=0;
    void copy(void* dst,const void* src,int n) {
        bytes+=n;
        if (n==16) { ++vec; off+=uintptr_t(src)%16!=0; }
        if (n==4) { ++word; odd+=uintptr_t(src)%4!=0; }
        std::memcpy(dst,src,n);
    }
    void scale(int& dst,const uint8_t* src) {
        bytes+=2;
        dst=int(src[0])+256*int(src[1]);
    }
    void print(const char* type,int n,int offsets) const {
        std::printf("%s,%d,%d,%d,%d,%d,%d,%d,%d\n",type,n,offsets,cases,bytes,vec,off,word,odd);
    }
};

static void fill(uint8_t* data,int bytes) {
    for (int i=0; i<bytes; ++i) data[i]=uint8_t(i*193+(i>>5)*17+31);
}

template<class D>
void check_weights(const char* name,int n,int offsets) {
    Count a;
    for (int shift=0; shift<offsets; ++shift) {
        const int size=n/256*D::BYTES;
        // The last super-block abuts the allocation boundary for every shift.
        auto storage=std::make_unique<uint8_t[]>(size+shift);
        assert(uintptr_t(storage.get())%16==0);
        auto* base=storage.get()+shift;
        fill(base,size);
        for (int k=0; k<size; k+=D::BYTES) {
            for (int q=0; q<4; ++q) {
                Raw got,ref;
                std::memset(&got,0xa5,sizeof(got));
                std::memset(&ref,0xa5,sizeof(ref));
                auto* b=base+k;
                weight<D>(b,q,got);
                if constexpr (D::BYTES==136) {
                    for (int d=0; d<2; ++d) {
                        a.copy(d ? &ref.hdr.y : &ref.hdr.x,b+4*d,4);
                        a.copy(ref.a+d,b+8+16*(2*q+d),16);
                    }
                } else if constexpr (D::BYTES==210) {
                    const int half=q/2;
                    for (int j=0; j<4; ++j) a.copy(ref.a+j,b+16*(4*half+j),16);
                    for (int j=0; j<2; ++j) a.copy(ref.a+4+j,b+128+16*(2*half+j),16);
                    a.copy(&ref.hdr.x,b+192+4*q,4);
                    a.scale(ref.hdr.y,b+208);
                } else if constexpr (D::BYTES==272) {
                    for (int d=0; d<2; ++d) {
                        auto* p=b+34*(2*q+d);
                        a.scale(d ? ref.hdr.y : ref.hdr.x,p);
                        for (int j=0; j<2; ++j) a.copy(ref.a+2*d+j,p+2+16*j,16);
                    }
                } else {
                    static_assert(D::BYTES==144 || D::BYTES==176);
                    a.copy(&ref.hdr,b,16);
                    for (int j=0; j<2; ++j) {
                        a.copy(ref.a+j,b+D::BYTES-128+32*q+16*j,16);
                        if constexpr (D::BYTES==176) a.copy(ref.a+2+j,b+16*(1+j),16);
                    }
                }
                assert(std::memcmp(&got,&ref,sizeof(got))==0);
                ++a.cases;
            }
        }
    }
    a.print(name,n,offsets);
}

static void check_activations(int n,int offsets) {
    Count a;
    for (int shift=0; shift<offsets; ++shift) {
        const int blocks=n/32;
        auto storage=std::make_unique<Q81Block[]>(blocks+shift);
        assert(uintptr_t(storage.get())%16==0);
        auto* base=storage.get()+shift;
        fill(reinterpret_cast<uint8_t*>(base),blocks*sizeof(Q81Block));
        for (int i=0; i<blocks; ++i) {
            int ads;
            int4 got[2];
            activation(base+(i&1),i/2,ads,got[0],got[1]);
            auto* p=base+i;
            int scale;
            a.copy(&scale,&p->ds,4);
            assert(ads==scale);
            for (int j=0; j<2; ++j) {
                int4 ref;
                a.copy(&ref,p->qs+16*j,16);
                assert(std::memcmp(got+j,&ref,16)==0);
            }
            ++a.cases;
        }
    }
    a.print("Q8_1",n,offsets);
}

int main(int argc,char** argv) {
    if (argc==2) {
        // Deliberately fail on the original code, once per independent address class.
        switch (argv[1][0]) {
            case 'i': check_weights<DIq4xs>("IQ4_XS",2048,1); break;
            case '6': check_weights<DQ6>("Q6_K",2048,1); break;
            case '8': check_weights<DQ8>("Q8_0",2048,1); break;
            case 'a': check_activations(2048,1); break;
            case '4': check_weights<DKq<false>>("Q4_K",2048,1); break;
            case '5': check_weights<DKq<true>>("Q5_K",2048,1); break;
            default: return 2;
        }
        return 0;
    }
    std::puts("format,n_in,offsets,calls,source_bytes,vector_reads,off16,word_reads,off4");
    for (int n : {2048,8192}) {
        for (int offsets : {1,16}) {
            check_weights<DIq4xs>("IQ4_XS",n,offsets);
            check_weights<DKq<false>>("Q4_K",n,offsets);
            check_weights<DKq<true>>("Q5_K",n,offsets);
            check_weights<DQ6>("Q6_K",n,offsets);
            check_weights<DQ8>("Q8_0",n,offsets);
            check_activations(n,offsets==1 ? 1 : 4);
        }
    }
}
