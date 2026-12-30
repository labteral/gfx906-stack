// Bit-exact transfer check on synthetic records. No model or runtime access.
#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"
#define MAYA_TRIT281 1
#include "encoder.inc"
#include "maya_restore284.hpp"

namespace restore284 {
#ifdef RESTORE284_RUNNER
void device(const Tables& table,const void* original,const void* packed,unsigned count,bool timed);
static bool timed=false;
#endif
static_assert(sizeof(block_iq1_s)==50 && offsetof(block_iq1_s,d)==0 &&
              offsetof(block_iq1_s,qs)==2 && offsetof(block_iq1_s,qh)==34);
static void check(bool ok) {
    if (!ok) std::abort();
}

static Tables make_tables() {
    Tables t{};
    std::fill_n(t.grid,std::size(t.grid),uint16_t(0xffff));
    for (unsigned v=0;v<256;++v) {
        const unsigned h=v>>5, x=v&31;
        const unsigned p=x<=26 ? h+1 : 0;
        const unsigned triple=p ? x : x-4*h;
        if (triple<=26) t.split[v]=uint16_t(27*(p%3)|((triple+27*(p/3))<<8));
    }
    const auto& grid=planes232::grid282();
    auto digit=[](unsigned x) {
        const unsigned tag=(x>>5)&3;
        return (x&31)+27*(tag==3 ? 2 : tag);
    };
    for (unsigned i=0;i<grid.size();++i) {
        const unsigned key=digit(grid[i])+81*digit(grid[i]>>16);
        check(key<6561 && t.grid[key]==0xffff);
        t.grid[key]=uint16_t(i);
    }
    return t;
}

static void wave(Stripe& s,const Tables& table,unsigned fault=0) {
    const auto* src=reinterpret_cast<const Byte*>(s.src);
    auto* dst=reinterpret_cast<Byte*>(s.dst);
    Word val[64],hi[64];
    for (unsigned lane=0;lane<64;++lane) {
        val[lane]=pair(src+58*(lane/16),lane%16,table.split,table.grid);
        check(!(val[lane]&0xf800f800u));
        hi[lane]=high(val[lane],lane%16);
    }
    for (unsigned mask : {1u,2u}) {
        Word prior[64];
        std::copy_n(hi,64,prior);
        for (unsigned lane=0;lane<64;++lane)
            hi[lane]|=prior[lane^(fault==1 && mask==2 ? 4 : mask)];
    }
    for (unsigned lane=0;lane<64;++lane)
        scatter(src+58*(lane/16),dst+50*(lane/16),lane%16,val[lane],hi[lane]);
}

static void put(const block_iq1_s& x,Byte* dest) {
    planes232::Codes encoded;
    std::memset(&encoded,0xa5,sizeof(encoded));
    planes232::encode282(planes232::grid282(),x,encoded);
    std::memcpy(dest,&encoded,sizeof(encoded));
}

static void exhaustive(const Tables& table) {
    for (unsigned base=0;base<2048*2048;base+=64) {
        Stripe s{};
        block_iq1_s ref[4]{};
        for (unsigned k=0;k<4;++k) {
            auto& x=ref[k];
            const unsigned start=base+16*k;
            x.d=uint16_t(start>>4);
            for (unsigned i=0;i<8;++i)
                x.qh[i]=uint16_t((((start>>4)+i)&15)<<12);
            for (unsigned i=0;i<32;++i) {
                unsigned v=((start+(i&15))>>(i<16 ? 0 : 11))&2047;
                x.qs[i]=uint8_t(v);
                x.qh[i/4]|=uint16_t((v>>8)<<(3*(i%4)));
            }
            put(x,reinterpret_cast<Byte*>(s.src)+58*k);
        }
        wave(s,table);
        check(std::memcmp(s.dst,ref,sizeof(ref))==0);
    }
}

static void matrices(const Tables& table,unsigned count) {
    const unsigned words=blocks*50/4;
    std::vector<block_iq1_s> ref(count*blocks);
    std::vector<Word> input(count*blocks*58/4,0u);
    Word seed=284;
    auto random=[&](){seed^=seed<<13;seed^=seed>>17;seed^=seed<<5;return seed;};
    for (unsigned r=0;r<count;++r) for (unsigned i=0;i<blocks;++i) {
        auto& x=ref[blocks*r+i];
        x.d=uint16_t(random());
        for (auto& h:x.qh) h=uint16_t(random());
        for (auto& q:x.qs) q=uint8_t(random());
        // Write the same row interleave as the CPU pilot, independently
        // of the wave's stripe address calculation.
        const unsigned j=r==2 ? 2*blocks+i : (2*(i/20)+r)*20+i%20;
        put(x,reinterpret_cast<Byte*>(input.data())+j*58);
    }
    std::vector<unsigned char> seen(input.size());
    for (unsigned r=0;r<count;++r) {
        std::vector<Word> dest(words+32,0xc0ffeea5u);
        for (unsigned group=0;group<60;++group) for (unsigned w=0;w<waves;++w)
            for (unsigned n=group*waves+w;n<blocks/tile;n+=60*waves) {
                Stripe s{};
                const unsigned base=source(n,r);
                check(base+58<=input.size() && n*50+50<=words);
                for (unsigned lane=0;lane<58;++lane) {
                    check(!seen[base+lane]++);
                    s.src[lane]=input[base+lane];
                }
                std::memset(s.dst,0xa5,sizeof(s.dst));
                wave(s,table);
                std::copy_n(s.dst,50,dest.data()+16+n*50);
                if (r==0 && n==0) {
                    wave(s,table,1);
                    check(std::memcmp(s.dst,ref.data(),sizeof(s.dst))!=0);
                    std::copy_n(input.data()+source(n,1),58,s.src);
                    wave(s,table);
                    check(std::memcmp(s.dst,ref.data(),sizeof(s.dst))!=0);
                }
            }
        check(!std::memcmp(dest.data()+16,ref.data()+r*blocks,words*4));
        for (unsigned i=0;i<16;++i)
            check(dest[i]==0xc0ffeea5u && dest[words+16+i]==0xc0ffeea5u);
    }
    check(std::all_of(seen.begin(),seen.end(),[](auto n){return n==1;}));
#ifdef RESTORE284_RUNNER
    device(table,ref.data(),input.data(),count,timed);
#endif
}
} // namespace restore284

int main(int argc,char** argv) {
    using namespace restore284;
#ifdef RESTORE284_RUNNER
    if (argc!=2 || (std::strcmp(argv[1],"--verify") && std::strcmp(argv[1],"--time"))) return 2;
    timed=!std::strcmp(argv[1],"--time");
#else
    if (argc!=1 || !argv[0]) return 2;
#endif
    const auto t=make_tables();
    Tables local{};
    for (unsigned i=0;i<threads;++i) {
        local.split[i]=t.split[i];
        stage_grid(local.grid,t.grid,i);
    }
    check(!std::memcmp(&t,&local,sizeof(t)));
    exhaustive(local);
    matrices(t,3);
    matrices(t,2);
    std::fputs("PASS  restore284 4194304 index pairs, 230400 interleaved records, 11520000 bytes, 4 negative controls\n",stderr);
}
