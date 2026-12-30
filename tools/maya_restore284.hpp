// Standalone transfer experiment for the 58-byte copies. A wave reads four
// complete records once and writes four original 50-byte IQ1_S blocks.
// Never fed externally supplied encodings. The scalar driver builds both tables.
#pragma once
#include <cstdint>

#ifdef __HIPCC__
#define R284 __host__ __device__ __forceinline__
#else
#define R284 inline
#endif

namespace restore284 {
constexpr unsigned blocks=46080, tile=4, threads=256, waves=threads/64;
static_assert(blocks%(tile*waves)==0 && 20%tile==0);
using Byte=unsigned char;
using Word=uint32_t;
constexpr unsigned grid_size=85*81+85+1;
struct Tables {
    uint16_t split[256];
    // Two base-81 digits select a grid entry. Leave space for a 5-bit
    // field up to 31, even though the encoder produces at most 26.
    uint16_t grid[grid_size];
};

R284 void stage_grid(uint16_t* dst,const uint16_t* src,unsigned tid) {
#ifdef __HIP_DEVICE_COMPILE__
#pragma unroll 1
#endif
    for (unsigned i=tid;i<grid_size;i+=threads) dst[i]=src[i];
}
struct Stripe {
    Word src[58];
    Word dst[50];
};
static_assert(sizeof(Stripe)==432);

// The source is the start of a complete interleaved full or mixed copy.
// Projection 2 is legal only for full copies. No stripe crosses a 20-block row.
R284 unsigned source(unsigned stripe,unsigned projection) {
    const unsigned i=stripe*tile;
    const unsigned pos=projection==2 ? blocks*2+i : i+(i/20+projection)*20;
    return pos*58/4;
}

R284 unsigned triple(const Byte* src,unsigned bit) {
    const unsigned i=bit/8;
    return ((src[i]|(unsigned(src[i+1])<<8))>>(bit%8))&31;
}

// Lanes 0..15 handle pairs (qs[i],qs[16+i]). A split entry contains
// (left tag * 27) in the low byte and the right quartet in the high byte.
R284 Word pair(const Byte* src,unsigned i,const uint16_t* split,const uint16_t* grid) {
    const unsigned c=i/4, j=i%4, lo=8*j+c;
    const auto* strip=src+28+5*j+(j>=2 ? 4 : 0);
    const unsigned bit=5*(c^1);
    const unsigned a=split[src[lo]]+triple(strip,bit);
    const unsigned b=split[src[lo+(j==3 ? 30 : 4)]]+triple(strip,bit+20);
    const unsigned left=(a&255)+81*(b&255);
    const unsigned right=(a>>8)+81*(b>>8);
    return grid[left]|(Word(grid[right])<<16);
}

R284 Word high(Word v,unsigned i) {
    return ((v>>8)&0x00070007u)<<(3*(i%4));
}

R284 void scatter(const Byte* src,Byte* dst,unsigned i,Word v,Word hi) {
    dst[2+i]=Byte(v);
    dst[18+i]=Byte(v>>16);
    if ((i%4)==0) {
        const unsigned c=i/4;
        const unsigned m=(src[38+(c/2)]>>((c&1)*4)) |
                         (unsigned(src[40+(c/2)]>>((c&1)*4))<<16);
        // The odd-scale nibble mapping is its own inverse, including -15.
        const unsigned decoded=(m^(((m>>3)&0x00010001u)*7))&0x000f000fu;
        const Word both=hi|(decoded<<12);
        dst[34+2*c]=Byte(both);
        dst[35+2*c]=Byte(both>>8);
        dst[42+2*c]=Byte(both>>16);
        dst[43+2*c]=Byte(both>>24);
    }
    if (i==0) {
        dst[0]=src[52];
        dst[1]=src[53];
    }
}
} // namespace restore284
#undef R284
