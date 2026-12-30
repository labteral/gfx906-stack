// Optional host-only IQ1_S reader for one row of activations.
// Include after the pinned ggml tables, hsum_ggml and mul_exact in an IQ_F16C build.
#pragma once

namespace planes232 {
static_assert(QK_K==256 && sizeof(block_iq1_s)==50);
static_assert(std::endian::native==std::endian::little);

// Host fixture only. Encode from the original weights for each layout.
// The signs and the scale nibbles cannot be interchanged with the 232 format.
struct Meta { uint8_t nibbles[4]; uint16_t d; };
static_assert(sizeof(Meta)==6);

#if defined(MAYA_TRIT281)
#include "maya_trit281.hpp"
#elif defined(MAYA_LINE246)
// Four trits have 81 possible values. Fourteen runs of eight bytes cover
// them because either negative two-bit code gives the same signed product.
// The top bit in each stored byte is free for the scales.
struct alignas(64) Codes { uint8_t q[2][32]; };
static_assert(sizeof(Codes)==64 && alignof(Codes)==64);
inline constexpr uint8_t starts246[16]={0,12,20,48,60,68,80,92,100,192,204,212,224,232,0,0};
inline constexpr auto to_index=[] {
    std::array<uint8_t,256> table{};
    table.fill(255);
    int covered=0;
    for (int i=0;i<112;++i) {
        const int v=starts246[i>>3]+(i&7);
        const int canonical=v|((v>>1)&0x55);
        if (table[canonical]==255) {
            table[canonical]=uint8_t(i);
            ++covered;
        }
    }
    if (covered!=81) std::abort();
    return table;
}();

inline void put(Codes& out,int side,int j,uint8_t code) {
    out.q[side][j]=to_index[code];
}

inline void store_scales246(Codes& out,const Meta& m) {
    uint32_t bits;
    std::memcpy(&bits,m.nibbles,4);
    for (int j=0;j<32;++j) {
        out.q[0][j]|=uint8_t(((bits>>j)&1)<<7);
        out.q[1][j]|=uint8_t(((uint32_t(m.d)>>j)&1)<<7);
    }
}

IQ_F16C inline __m256i expand246(__m256i q) {
    const __m256i a=_mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(starts246)));
    const __m256i lo=_mm256_and_si256(q,_mm256_set1_epi8(7));
    const __m256i hi=_mm256_shuffle_epi8(a,_mm256_and_si256(_mm256_srli_epi16(q,3),_mm256_set1_epi8(15)));
    return _mm256_add_epi8(lo,hi);
}
#elif defined(MAYA_PACK237)
// A mod-256 sum of two small table entries represents four trits. The
// signed-byte operation treats both 10 and 11 as negative. Build the inverse
// at compile time, choosing the first occurrence of each canonical tuple.
struct Codes { uint8_t q[56]; };
static_assert(sizeof(Codes)==56);
inline constexpr uint8_t paletteA[16]={20,162,71,248,127,44,48,68,4,83,111,115,63,16,142,252};
inline constexpr uint8_t paletteB[8]={16,21,195,81,1,209,212,141};
inline constexpr auto to_index=[] {
    std::array<uint8_t,256> table{};
    table.fill(255);
    int covered=0;
    for (int i=0;i<128;++i) {
        const uint8_t sum=uint8_t(paletteA[i&15]+paletteB[i>>4]);
        const int canonical=sum|((sum>>1)&0x55);
        if (table[canonical]==255) {
            table[canonical]=uint8_t(i);
            ++covered;
        }
    }
    if (covered!=81) std::abort();
    return table;
}();

inline void put(Codes& out,int side,int j,uint8_t code) {
    // Two 4-bit indices per column. Insert 24 bytes between columns 27 and 28.
    // Each three-byte group holds four pairs of 3-bit indices, MSB first.
    const int idx=to_index[code];
    out.q[j<28 ? j : j+24]|=uint8_t((idx&15)<<(4*side));
    const int bit=6*(j^3)+3*side;
    const int shifted=(idx>>4)<<(bit%8);
    out.q[28+bit/8]|=uint8_t(shifted);
    if (bit%8>5) out.q[29+bit/8]|=uint8_t(shifted>>8);
}

IQ_F16C inline void decode(const Codes& src,__m256i& left,__m256i& right) {
    // Two overlapping loads stay within this record, even on the last row.
    const __m256i first=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src.q));
    const __m256i p=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src.q+24));
    const __m256i v=_mm256_blend_epi32(first,p,0x80);
    // Expand 12 bytes in each lane. The even fields shift right by 10 and 6.
    // The odd fields shift left by 4 and 8 into the high byte of each word.
    const __m256i w=_mm256_shuffle_epi8(p,_mm256_setr_epi8(
        5,6,4,5,8,9,7,8,11,12,10,11,14,15,13,14,1,2,0,1,4,5,3,4,7,8,6,7,10,11,9,10));
    const __m256i even=_mm256_mulhi_epu16(_mm256_and_si256(w,_mm256_set1_epi32(0x0fc0fc00)),
                                           _mm256_set1_epi32(0x04000040));
    const __m256i odd=_mm256_mullo_epi16(_mm256_and_si256(w,_mm256_set1_epi32(0x003f03f0)),
                                         _mm256_set1_epi32(0x01000010));
    const __m256i small=_mm256_or_si256(even,odd);
    const __m256i tabA=_mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(paletteA)));
    const __m256i tabB=_mm256_broadcastq_epi64(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(paletteB)));
    const __m256i ia=_mm256_shuffle_epi8(tabA,_mm256_and_si256(v,_mm256_set1_epi8(15)));
    const __m256i ib=_mm256_shuffle_epi8(tabA,_mm256_and_si256(_mm256_srli_epi16(v,4),_mm256_set1_epi8(15)));
    // small < 64 and tabB repeats after eight entries, so bit 3 has no effect.
    const __m256i ja=_mm256_shuffle_epi8(tabB,small);
    const __m256i jb=_mm256_shuffle_epi8(tabB,_mm256_and_si256(_mm256_srli_epi16(small,3),_mm256_set1_epi8(7)));
    left=_mm256_add_epi8(ia,ja);
    right=_mm256_add_epi8(ib,jb);
}
#else
struct alignas(64) Codes { uint8_t q[2][32]; };
static_assert(sizeof(Codes)==64);
inline void put(Codes& out,int side,int j,uint8_t code) {
    out.q[side][j]=code;
}
IQ_F16C inline void decode(const Codes& src,__m256i& left,__m256i& right) {
    left=_mm256_load_si256(reinterpret_cast<const __m256i*>(src.q[0]));
    right=_mm256_load_si256(reinterpret_cast<const __m256i*>(src.q[1]));
}
#endif

inline void encode(const block_iq1_s& x, Codes& out, Meta& m) {
    constexpr uint64_t low = 0x0303030303030303ULL;
    out={};
    m.d=x.d;
    // Signed odd scale s = 2 * signed_nibble + 1 in [-15,15].
    auto nibble=[](int n){ return n>=8 ? 23-n : n; };
    for (int c=0; c<4; ++c)
        m.nibbles[c]=uint8_t(nibble(x.qh[2*c]>>12) | (nibble(x.qh[2*c+1]>>12)<<4));
    for (int side=0;side<2;++side) {
        for (int c=0;c<4;++c) {
            for (int j=0;j<4;++j) {
                const int k=side*4+c;
                const int idx=x.qs[k*4+j] | (((x.qh[k]>>(3*j))&7)<<8);
                const uint64_t code=iq1s_grid[idx]&low;
                uint8_t u=0,v=0;
                for (int t=0;t<4;++t) {
                    u|=uint8_t(code>>(8*t))<<(2*t);
                    v|=uint8_t(code>>(32+8*t))<<(2*t);
                }
                put(out,side,8*j+c,u);
                put(out,side,8*j+c+4,v);
            }
        }
    }
#ifdef MAYA_LINE246
    store_scales246(out,m);
#elif defined(MAYA_TRIT281)
    std::memcpy(out.q+38,m.nibbles,4);
    std::memcpy(out.q+52,&m.d,2);
#endif
}

#if (defined(DS4_TEST_BUILD242) && DS4_TEST_BUILD242 == 1) || defined(MAYA_LINE246)
// Startup only. Keep the table local to the selected layout and share it
// between experts. No entry is read during generation.
using Grid242 = std::array<uint64_t,2048>;
static_assert(sizeof(Grid242)==16384 && NGRID_IQ1S==2048);
inline const Grid242& grid242() {
    static const Grid242 table=[] {
        Grid242 values{};
        for (size_t i=0;i<values.size();++i) {
            uint64_t a=0,b=0;
            for (int j=0;j<4;++j) {
                a |= ((iq1s_grid[i]>>(8*j))&3)<<(2*j);
                b |= ((iq1s_grid[i]>>(32+8*j))&3)<<(2*j);
            }
#if defined(MAYA_PACK237) || defined(MAYA_LINE246)
            a=to_index[a];
            b=to_index[b];
            if (a>=128 || b>=128) std::abort();
#endif
#ifdef MAYA_PACK237
            // Low nibbles share a byte. Leave 24 bits for each set of
            // four six-bit columns from the two halves of the block.
            values[i]=(a&15)|((b&15)<<4)|((a>>4)<<8)|((b>>4)<<32);
#else
            values[i]=a|(b<<32);
#endif
        }
        return values;
    }();
    return table;
}

inline void encode242(const Grid242& table,const block_iq1_s& x,Codes& out,Meta& m) {
    m.d=x.d;
    auto nibble=[](int n){return n>=8 ? 23-n : n;};
    for (int c=0;c<4;++c)
        m.nibbles[c]=uint8_t(nibble(x.qh[2*c]>>12)|(nibble(x.qh[2*c+1]>>12)<<4));
    for (int j=0;j<4;++j) {
        auto entry=[&](int k) {
            return table[x.qs[k*4+j] | (((x.qh[k]>>(3*j))&7)<<8)];
        };
#ifdef MAYA_PACK237
        uint64_t fields=0;
        for (int c=0;c<4;++c) {
            const uint64_t a=entry(c), b=entry(c+4);
            out.q[8*j+c]=uint8_t((a&15)|(b<<4));
            out.q[(j==3 ? 52 : 8*j+4)+c]=uint8_t(((a>>4)&15)|(b&240));
            fields=(fields<<6)|(a>>8)|((b>>8)<<3);
        }
        // Exactly two three-byte groups. The final store ends before byte 52.
        std::memcpy(out.q+28+6*j,&fields,6);
#else
        for (int side=0;side<2;++side) {
            const int k=4*side;
            uint64_t bytes=entry(k)|(entry(k+1)<<8)|(entry(k+2)<<16)|(entry(k+3)<<24);
#ifdef MAYA_LINE246
            // Spread bits 0..6 to byte sign bits. Deposit bit 7 separately
            // so that overlapping terms of the multiply cannot carry.
            const uint64_t tag=side==0 ? m.nibbles[j] : (uint32_t(m.d)>>(8*j))&255u;
            bytes|=(((tag&127)*0x0002040810204080ULL)&0x0080808080808080ULL)|((tag&128)<<56);
#endif
            std::memcpy(out.q[side]+8*j,&bytes,8);
        }
#endif
    }
}
#endif

// out[32*t+4*g+c] = src[32*c+4*g+t]. Keep the four bytes of
// each original integer dot lane in that lane, exchanging t and c.
IQ_F16C inline void transpose(const int8_t* src,int8_t* out) {
    const __m256i mask=_mm256_setr_epi32(0x0c080400,0x0d090501,0x0e0a0602,0x0f0b0703,
                                          0x0c080400,0x0d090501,0x0e0a0602,0x0f0b0703);
    const __m256i a=_mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src)),mask);
    const __m256i b=_mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src+32)),mask);
    const __m256i c=_mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src+64)),mask);
    const __m256i d=_mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src+96)),mask);
    const __m256i ac=_mm256_unpacklo_epi8(a,c), bd=_mm256_unpacklo_epi8(b,d);
    const __m256i ac2=_mm256_unpackhi_epi8(a,c), bd2=_mm256_unpackhi_epi8(b,d);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out),_mm256_unpacklo_epi8(ac,bd));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out+32),_mm256_unpackhi_epi8(ac,bd));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out+64),_mm256_unpacklo_epi8(ac2,bd2));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out+96),_mm256_unpackhi_epi8(ac2,bd2));
}

template<int K>
IQ_F16C inline __m256i pairs(__m256i q, __m256i scales, const int8_t* y) {
    // Shift the selected pair of bits to the top of each byte. Any bits crossing
    // a byte boundary stay below bit 6 and disappear in the mask.
    const __m256i direction=_mm256_and_si256(_mm256_slli_epi16(q,6-2*K),_mm256_set1_epi8(-64));
    const __m256i act=_mm256_load_si256(reinterpret_cast<const __m256i*>(y+32*K));
    return _mm256_maddubs_epi16(scales,_mm256_sign_epi8(act,direction));
}

IQ_F16C inline __m256i half_dot(__m256i q, __m256i last, __m256i scales, const int8_t* y) {
    const __m256i a=_mm256_add_epi16(pairs<0>(q,scales,y),pairs<1>(q,scales,y));
    const __m256i b=_mm256_add_epi16(pairs<2>(q,scales,y),pairs<3>(last,scales,y));
    return _mm256_add_epi16(a,b);
}

template<bool Fa>
IQ_F16C void rows(const Codes* data, const Meta* meta, size_t stride, int nb,
                  const block_q8_K* y, float* out, int r0, int r1, bool ff) {
    const __m128i k1=_mm_set1_epi16(1);
    const __m256i lo=_mm256_setr_epi32(0x06040200,0x06040200,0x06040200,0x06040200,
                                        0x06040200,0x06040200,0x06040200,0x06040200);
    const __m256i hi=_mm256_add_epi8(lo,_mm256_set1_epi8(8));
    struct alignas(32) Input { int8_t qs[256]; int16_t sums[8]; float d; };
    static_assert(sizeof(Input)==288);
    thread_local std::vector<Input> buf;
    buf.resize(size_t(nb));
    Input* in=buf.data();
    for (int i=0;i<nb;++i) {
        transpose(y[i].qs,in[i].qs);
        transpose(y[i].qs+128,in[i].qs+128);
        in[i].d=y[i].d;
        _mm_storeu_si128(reinterpret_cast<__m128i*>(in[i].sums),_mm_hadd_epi16(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(y[i].bsums)),
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(y[i].bsums+8))));
    }
    for (int r=r0; r<r1; ++r) {
        const Codes* q=data+size_t(r)*stride;
#if !defined(MAYA_LINE246) && !defined(MAYA_TRIT281)
        const Meta* m=meta+size_t(r)*stride;
#else
        (void)meta;
#endif
        __m256 acc=_mm256_setzero_ps();
        float delta=0;
        for (int i=0; i<nb; ++i) {
#ifdef MAYA_LINE246
            const __m256i first=_mm256_load_si256(reinterpret_cast<const __m256i*>(q[i].q[0]));
            const __m256i second=_mm256_load_si256(reinterpret_cast<const __m256i*>(q[i].q[1]));
            const int bits=_mm256_movemask_epi8(first);
            const int factor=_mm256_movemask_epi8(second);
#elif defined(MAYA_TRIT281)
            int bits;
            uint16_t factor;
            std::memcpy(&bits,q[i].q+38,4);
            std::memcpy(&factor,q[i].q+52,2);
#else
            int bits;
            std::memcpy(&bits,m[i].nibbles,sizeof(bits));
#endif
            const __m128i h=_mm_cvtsi32_si128(bits);
            // Sign-extend the high four bits. The forced low one erases the
            // only bit from the neighboring nibble that can survive the shift.
            const __m128i z=_mm_cvtepi8_epi16(_mm_unpacklo_epi8(_mm_slli_epi16(h,4),h));
            const __m128i signed_scale=_mm_or_si128(_mm_srai_epi16(z,3),k1);
            const __m128i positive=_mm_abs_epi16(signed_scale);
            const __m256i ls=_mm256_broadcastsi128_si256(positive);
#ifdef MAYA_LINE246
            const __m256i left=expand246(first),right=expand246(second);
#elif defined(MAYA_TRIT281)
            __m256i left,right,last;
            decode(q[i],left,right,last);
#else
            __m256i left,right;
            decode(q[i],left,right);
#endif
#ifdef MAYA_TRIT281
            const __m256i a=half_dot(left,last,_mm256_shuffle_epi8(ls,lo),in[i].qs);
            const __m256i b=half_dot(right,_mm256_slli_epi16(last,2),_mm256_shuffle_epi8(ls,hi),in[i].qs+128);
#else
            const __m256i a=half_dot(left,left,_mm256_shuffle_epi8(ls,lo),in[i].qs);
            const __m256i b=half_dot(right,right,_mm256_shuffle_epi8(ls,hi),in[i].qs+128);
#endif
            // 8 pairs times 2 signed bytes times 15 stays in [-30720,30480].
            const __m256i dot=_mm256_madd_epi16(_mm256_add_epi16(a,b),_mm256_set1_epi16(1));
            __m128i ps=_mm_madd_epi16(signed_scale,_mm_loadu_si128(reinterpret_cast<const __m128i*>(in[i].sums)));
            ps=_mm_add_epi32(ps,_mm_shuffle_epi32(ps,0x4e));
            ps=_mm_add_epi32(ps,_mm_shuffle_epi32(ps,0xb1));
            const float correction=_mm_cvtss_f32(_mm_cvtepi32_ps(ps));
#if defined(MAYA_LINE246) || defined(MAYA_TRIT281)
            const float d=in[i].d*_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(factor)));
#else
            const float d=in[i].d*_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(int(m[i].d))));
#endif
            acc=_mm256_fmadd_ps(_mm256_set1_ps(d),_mm256_cvtepi32_ps(dot),acc);
            delta=Fa ? std::fma(d,correction,delta) : delta+original::mul_exact(d,correction);
        }
        const float total=original::hsum_ggml(acc);
        out[r-r0]=ff ? std::fma(IQ1S_DELTA,delta,total) : total+original::mul_exact(IQ1S_DELTA,delta);
    }
}
} // namespace planes232
