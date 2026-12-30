// Adapter used only by the two offline fixtures. The model's weight ABI is unchanged.
#pragma once
#ifdef MAYA_EMULATE
inline auto _mm256_slli_epi16(__m256i a, int n) {
    return make<uint16_t,32>([&](int i){return as<uint16_t>(a)[i]<<n;});
}
inline auto _mm_unpacklo_epi8(__m128i a, __m128i b) {
    return make<uint8_t,16>([&](int i){return (i&1 ? b : a)[i/2];});
}
inline auto _mm_cvtepu8_epi16(__m128i a) {
    return make<uint16_t,16>([&](int i){return a[i];});
}
inline auto _mm_slli_epi16(__m128i a,int n) {
    return make<uint16_t,16>([&](int i){return as<uint16_t>(a)[i]<<n;});
}
inline __m128 _mm_cvtepi32_ps(__m128i a) {
    const auto v=as<int32_t>(a);
    return {float(v[0]),float(v[1]),float(v[2]),float(v[3])};
}
#endif
// Select the reader after the shared emulation helpers.
#if defined(MAYA_TILE236)
#ifdef MAYA_EMULATE
inline auto _mm256_unpacklo_epi8(__m256i a,__m256i b) {
    return make<uint8_t,32>([&](int i){return (i&1?b:a)[(i&16)+(i%16)/2];});
}
inline auto _mm256_unpackhi_epi8(__m256i a,__m256i b) {
    return make<uint8_t,32>([&](int i){return (i&1?b:a)[8+(i&16)+(i%16)/2];});
}
inline void _mm256_storeu_si256(void* p,__m256i a) { std::memcpy(p,a.data(),32); }
inline auto _mm256_load_si256(const void* p) {
    if (uintptr_t(p)%32) std::abort();
    return load<32>(p);
}
inline auto _mm_cvtepi8_epi16(__m128i a) {return make<int16_t,16>([&](int i){return int8_t(a[i]);});}
inline auto _mm_srai_epi16(__m128i a,int n) {return make<int16_t,16>([&](int i){return as<int16_t>(a)[i]>>n;});}
inline auto _mm_abs_epi16(__m128i a) {return make<int16_t,16>([&](int i){return std::abs(int(as<int16_t>(a)[i]));});}
#if DS4_TEST_DUO290 == 1
#if DS4_TEST_SCALES303
inline auto _mm256_cvtepi8_epi16(__m128i x) {
    return make<int16_t,32>([&](int i){return int8_t(x[i]);});
}
inline auto _mm_unpacklo_epi64(__m128i a,__m128i b) {
    std::copy(b.begin(),b.begin()+8,a.begin()+8);
    return a;
}
inline __m128 _mm_setr_ps(float a,float b,float c,float d) { return {a,b,c,d}; }
#endif
// Test-only helpers for the paired 70-byte IQ1_S loop.
inline __m128 _mm_setzero_ps() { return {}; }
inline __m128 _mm_set1_ps(float v) { return {v,v,v,v}; }
inline __m128 _mm_mul_ps(__m128 a,__m128 b) {
    for (int i=0;i<4;++i) a[i]*=b[i];
    return a;
}
inline __m128 _mm_fmadd_ps(__m128 a,__m128 b,__m128 c) {
    for (int i=0;i<4;++i) c[i]=std::fma(a[i],b[i],c[i]);
    return c;
}
inline __m128 _mm_shuffle_ps(__m128 a,__m128 b,int m) {
    return {a[m&3],a[(m>>2)&3],b[(m>>4)&3],b[(m>>6)&3]};
}
inline auto _mm256_broadcastss_ps(__m128 a) { return _mm256_set1_ps(a[0]); }
inline auto _mm256_srai_epi16(__m256i a,int n) {
    return make<int16_t,32>([&](int i){return as<int16_t>(a)[i]>>n;});
}
inline auto _mm256_abs_epi16(__m256i a) {
    return make<int16_t,32>([&](int i){return std::abs(int(as<int16_t>(a)[i]));});
}
inline auto _mm_unpacklo_epi32(__m128i a,__m128i b) {
    return make<uint32_t,16>([&](int i){return as<uint32_t>(i&1?b:a)[i/2];});
}
inline auto _mm_insert_epi16(__m128i a,int value,int lane) {
    auto x=as<uint16_t>(a);
    x.at(lane)=uint16_t(value);
    return std::bit_cast<__m128i>(x);
}
inline auto _mm256_inserti128_si256(__m256i a,__m128i b,int lane) {
    if (lane<0 || lane>1) std::abort();
    std::copy(b.begin(),b.end(),a.begin()+16*lane);
    return a;
}
inline auto _mm256_castsi128_si256(__m128i a) {
    return _mm256_inserti128_si256({},a,0);
}
inline auto _mm256_extracti128_si256(__m256i a,int lane) {
    if (lane<0 || lane>1) std::abort();
    return load<16>(a.data()+16*lane);
}
inline auto _mm256_castsi256_si128(__m256i a) {
    return _mm256_extracti128_si256(a,0);
}
inline auto _mm256_permute2x128_si256(__m256i a,__m256i b,int m) {
    if (m!=0 && m!=0x11) std::abort();
    return make<uint8_t,32>([&](int i){
        const int sel=(m>>(4*(i/16)))&3;
        return (sel&2?b:a)[16*(sel&1)+(i&15)];
    });
}
#endif
#ifdef MAYA_LINE246
inline int _mm256_movemask_epi8(__m256i a) {
    uint32_t v=0;
    for (int i=0;i<32;++i) v|=uint32_t(a[i]>>7)<<i;
    return int(v);
}
#endif
#ifdef MAYA_TRIT281
inline auto _mm256_sub_epi8(__m256i a,__m256i b) {
    return zip<uint8_t>(a,b,[](int x,int y){return x-y;});
}
inline auto _mm256_cmpgt_epi8(__m256i a,__m256i b) {
    return zip<int8_t>(a,b,[](int x,int y){return x>y ? -1 : 0;});
}
#endif
#if defined(MAYA_PACK237) || defined(MAYA_TRIT281)
inline auto _mm256_mulhi_epu16(__m256i a,__m256i b) {
    return zip<uint16_t>(a,b,[](unsigned x,unsigned y){return (x*y)>>16;});
}
inline auto _mm256_set1_epi32(int x) {return make<int32_t,32>([&](int){return x;});}
inline auto _mm256_blend_epi32(__m256i a,__m256i b,int x) {
    return make<uint8_t,32>([&](int i){return (x&(1<<(i/4))?b:a)[i];});
}
inline auto _mm256_broadcastq_epi64(__m128i a) {return make<uint8_t,32>([&](int i){return a[i%8];});}
#endif
#if defined(MAYA_PACK237) || defined(MAYA_TRIT281) || DS4_TEST_SCALES303
inline auto _mm_loadl_epi64(const void* p) {
    __m128i v{};
    std::memcpy(v.data(),p,8);
    return v;
}
#endif
#endif
#include "maya_tile236.hpp"
#else
#include "maya_planes232.hpp"
#endif

namespace planes232 {
using original::g_iq1_fma;
struct View {
    const block_iq1_s* base;
    const Codes* codes;
    const Meta* meta;
};

inline void validate(const block_iq1_s& x, const Codes& a, const Meta& m) {
#if DS4_TEST_SCALES303 == 76
    // Checked independently against all finite factors in the fixture.
    if (!std::isfinite(m.d)) std::abort();
#else
    if (m.d!=x.d) std::abort();
#endif
#ifdef MAYA_TRIT281
    if (std::memcmp(m.nibbles,a.q+38,4) || std::memcmp(&x.d,a.q+52,2)) std::abort();
#endif
#ifdef MAYA_LINE246
    for (int j=0;j<32;++j) {
        if ((a.q[0][j]>>7)!=((m.nibbles[j/8]>>(j%8))&1) ||
            (a.q[1][j]>>7)!=((uint32_t(x.d)>>j)&1)) std::abort();
    }
#endif
    for (int c=0; c<8; ++c) {
#if !DS4_TEST_SCALES303
        const unsigned nibble=(m.nibbles[c/2]>>((c&1)*4))&15;
#endif
#ifdef MAYA_TILE236
#if DS4_TEST_SCALES303
        const int signed_scale=m.scales[c];
#else
        const int signed_scale=2*(nibble<8 ? int(nibble) : int(nibble)-16)+1;
#endif
        const int original_scale=1+2*((x.qh[c]>>12)&7);
        if (signed_scale!=((x.qh[c]&0x8000) ? -original_scale : original_scale)) std::abort();
#else
        if (nibble!=(x.qh[c]>>12)) std::abort();
#endif
        for (int j=0; j<32; ++j) {
            const unsigned pos=c*4+j/8;
            const unsigned idx=x.qs[pos]+256*((x.qh[c]>>(3*(j/8)))&7);
            const int expected=int8_t(iq1s_grid[idx]>>(8*(j%8)));
#ifdef MAYA_TILE236
            const int column=4*(j/4)+(c%4);
#if defined(MAYA_LINE246)
            const int index=a.q[c/4][column]&127;
            if (index>=112) std::abort();
            const int code=starts246[index>>3]+(index&7);
#elif defined(MAYA_TRIT281)
            const int packed=a.q[column<28 ? column : column+26];
            const int strip=column<16 ? 28 : 42;
            const int bit=10*((column%16)/2)+5*(1-column%2);
            int triple=0;
            for (int k=0;k<5;++k) triple|=((a.q[strip+(bit+k)/8]>>((bit+k)%8))&1)<<k;
            const int tag=packed>>5;
            const bool zero=(packed&31)>26;
            if (c>=4) triple=(packed&31)-(zero ? 4*tag : 0);
            if (triple<0 || triple>=27) std::abort();
            const int extra=zero ? 0 : extras281[tag];
            const int code=(starts281[triple%16]+triple/16)|((extra<<(2*(c/4)))&192);
#elif defined(MAYA_PACK237)
            // Independent, bit-at-a-time read across the byte boundaries.
            const int bit=6*(4*(column/4)+3-column%4)+3*(c/4);
            int b=0;
            for (int k=0;k<3;++k) b|=((a.q[28+(bit+k)/8]>>((bit+k)%8))&1)<<k;
            const int u=(a.q[column<28?column:column+24]>>(4*(c/4)))&15;
            const int code=uint8_t(paletteA[u]+paletteB[b]);
#else
            const int code=a.q[c/4][column];
#endif
            const int v=(code>>(2*(j%4)))&3;
#else
            const int v=(a.q[c/4][j]>>(2*(c%4)))&3;
#endif
#if !defined(MAYA_PACK237) && !defined(MAYA_LINE246) && !defined(MAYA_TRIT281)
            if (v==2) std::abort();
#endif
            if ((v>=2 ? -1 : v)!=expected) std::abort();
        }
    }
}

#if defined(MAYA_TRIT281) && defined(MAYA_PLANES_CHECK)
// Every tuple in every SIMD column, including pairs of quartets from
// unrelated original grid entries. Rotate the other columns on each pass.
IQ_F16C inline void check281() {
    for (int i=0;i<6561;++i) {
        Codes x{};
        for (int j=0;j<32;++j) {
            int n=(i+97*j)%6561;
            for (int side=0;side<2;++side) {
                uint8_t q=0;
                for (int k=0;k<4;++k,n/=3) q|=uint8_t((n%3==2 ? 3 : n%3)<<(2*k));
                put(x,side,j,q);
            }
        }
        // Fill all metadata gaps with changing bytes. Neither read may
        // use those bits when recovering a direction.
        for (int b : {38,39,40,41,52,53}) {
            if (x.q[b]!=0) std::abort();
            x.q[b]=uint8_t(i*17+b);
        }
        __m256i a,b,last;
        decode(x,a,b,last);
        alignas(32) uint8_t data[3][32];
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(data[0]),a);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(data[1]),b);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(data[2]),last);
        for (int j=0;j<32;++j) {
            int n=(i+97*j)%6561;
            for (int k=0;k<8;++k,n/=3) {
                const int v=k%4==3 ? data[2][j]>>(6-2*(k/4)) : data[k/4][j]>>(2*(k%4));
                if (std::min(v&3,2)!=n%3) std::abort();
            }
        }
    }
}
#endif

struct Bank {
    const block_iq1_s* base;
    std::vector<Codes> codes;
#if defined(MAYA_LINE246) || defined(MAYA_TRIT281)
    explicit Bank(const std::vector<block_iq1_s>& raw) : base(raw.data()), codes(raw.size()) {
#ifdef MAYA_LINE246
        if (uintptr_t(codes.data())%64) std::abort();
#endif
        for (size_t i=0;i<raw.size();++i) {
            Meta m;
            encode(base[i],codes[i],m);
            validate(base[i],codes[i],m);
#ifdef MAYA_LINE246
            Codes fast;
            encode242(grid242(),base[i],fast,m);
            if (std::memcmp(&codes[i],&fast,sizeof(fast))) std::abort();
#endif
        }
    }
    View at(size_t offset) const { return {base+offset,codes.data()+offset,nullptr}; }
#else
    std::vector<Meta> meta;
    explicit Bank(const std::vector<block_iq1_s>& raw)
        : base(raw.data()), codes(raw.size()), meta(raw.size()) {
        for (size_t i=0; i<raw.size(); ++i) {
            encode(base[i],codes[i],meta[i]);
            validate(base[i],codes[i],meta[i]);
        }
    }
    View at(size_t offset) const {
        return {base+offset,codes.data()+offset,meta.data()+offset};
    }
#endif
};

#if defined(MAYA_UNTIMED) || defined(MAYA_PLANES_CHECK)
inline thread_local size_t blocks_read;
#endif

inline void iq1s_rows_n(const uint8_t* bank, size_t rb, int n, const void* const* act, int nt,
                        float* const* out, int r0, int r1) {
    const auto& v=*reinterpret_cast<const View*>(bank);
#if defined(MAYA_LINE246) || defined(MAYA_TRIT281)
    if (nt!=1 || !v.codes) {
#else
    if (nt!=1 || !v.codes || !v.meta) {
#endif
        original::iq1s_rows_n(reinterpret_cast<const uint8_t*>(v.base),rb,n,act,nt,out,r0,r1);
        return;
    }
    if (rb%sizeof(block_iq1_s) || n%256 || n<=0 || r0<0 || r1<r0) std::abort();
    const auto fn=(g_iq1_fma&1) ? rows<true> : rows<false>;
    fn(v.codes,v.meta,rb/sizeof(block_iq1_s),n/256,static_cast<const block_q8_K*>(act[0]),
       out[0],r0,r1,(g_iq1_fma&2)!=0);
#if defined(MAYA_UNTIMED) || defined(MAYA_PLANES_CHECK)
    blocks_read+=size_t(r1-r0)*(n/256);
#endif
}
} // namespace planes232
