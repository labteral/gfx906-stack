// Optional host-only IQ1_S reader for one row of activations.
// Include after the pinned ggml tables, hsum_ggml and mul_exact in an IQ_F16C build.
#pragma once

namespace planes232 {
static_assert(QK_K==256 && sizeof(block_iq1_s)==50);
static_assert(std::endian::native==std::endian::little);

// Keep the 64-byte data stream independent from the six bytes of side information.
// A byte holds the same column from four successive chunks of 32 values.
struct alignas(64) Codes { uint8_t q[2][32]; };
struct Meta { uint8_t nibbles[4]; uint16_t d; };
static_assert(sizeof(Codes)==64 && sizeof(Meta)==6);

inline void encode(const block_iq1_s& x, Codes& out, Meta& m) {
    constexpr uint64_t low = 0x0303030303030303ULL;
    m.d=x.d;
    for (int c=0; c<4; ++c)
        m.nibbles[c]=uint8_t((x.qh[2*c]>>12) | ((x.qh[2*c+1]>>12)<<4));
    for (int side=0; side<2; ++side) {
        for (int j=0; j<4; ++j) {
            uint64_t v=0;
            for (int k=0; k<4; ++k) {
                const int c=side*4+k;
                const int idx=x.qs[c*4+j] | (((x.qh[c]>>(3*j))&7)<<8);
                // Preserve the low two bits of each signed trit. Each lane is 00, 01 or 11.
                const uint64_t code=iq1s_grid[idx]&low;
                v |= code<<(2*k);
            }
            std::memcpy(out.q[side]+j*8,&v,sizeof(v));
        }
    }
}

template<int K>
IQ_F16C inline __m256i pairs(__m256i q, __m256i scales, const int8_t* y) {
    // Shift the selected pair of bits to the top of each byte. Any bits crossing
    // a byte boundary stay below bit 6 and disappear in the mask.
    const __m256i direction=_mm256_and_si256(_mm256_slli_epi16(q,6-2*K),_mm256_set1_epi8(-64));
    const __m256i act=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(y+32*K));
    const __m256i scale=_mm256_shuffle_epi32(scales,0x55*K);
    return _mm256_maddubs_epi16(scale,_mm256_sign_epi8(act,direction));
}

IQ_F16C inline __m256i half_dot(const uint8_t* bytes, __m256i scales, const int8_t* y) {
    const __m256i q=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bytes));
    const __m256i a=_mm256_add_epi16(pairs<0>(q,scales,y),pairs<1>(q,scales,y));
    const __m256i b=_mm256_add_epi16(pairs<2>(q,scales,y),pairs<3>(q,scales,y));
    return _mm256_add_epi16(a,b);
}

template<bool Fa>
IQ_F16C void rows(const Codes* data, const Meta* meta, size_t stride, int nb,
                  const block_q8_K* y, float* out, int r0, int r1, bool ff) {
    const __m128i k1=_mm_set1_epi16(1), k14=_mm_set1_epi16(14);
    const __m256i lo=_mm256_setr_epi32(0,0x02020202,0x04040404,0x06060606,
                                        0,0x02020202,0x04040404,0x06060606);
    const __m256i hi=_mm256_add_epi8(lo,_mm256_set1_epi8(8));
    thread_local std::vector<int16_t> buf;
    buf.resize(size_t(nb)*8);
    int16_t* p=buf.data();
    for (int i=0; i<nb; ++i)
        _mm_storeu_si128(reinterpret_cast<__m128i*>(p+8*i),_mm_hadd_epi16(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(y[i].bsums)),
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(y[i].bsums+8))));
    for (int r=r0; r<r1; ++r) {
        const Codes* q=data+size_t(r)*stride;
        const Meta* m=meta+size_t(r)*stride;
        __m256 acc=_mm256_setzero_ps();
        float delta=0;
        for (int i=0; i<nb; ++i) {
            int bits;
            std::memcpy(&bits,m[i].nibbles,sizeof(bits));
            const __m128i h=_mm_cvtsi32_si128(bits);
            const __m128i z=_mm_cvtepu8_epi16(_mm_unpacklo_epi8(h,_mm_srli_epi16(h,4)));
            const __m128i positive=_mm_or_si128(_mm_and_si128(_mm_slli_epi16(z,1),k14),k1);
            const __m128i signed_scale=_mm_sign_epi16(positive,_mm_or_si128(_mm_slli_epi16(z,12),k1));
            const __m256i ls=_mm256_broadcastsi128_si256(positive);
            const __m256i a=half_dot(q[i].q[0],_mm256_shuffle_epi8(ls,lo),y[i].qs);
            const __m256i b=half_dot(q[i].q[1],_mm256_shuffle_epi8(ls,hi),y[i].qs+128);
            // 8 pairs times 2 signed bytes times 15 stays in [-30720,30480].
            const __m256i dot=_mm256_madd_epi16(_mm256_add_epi16(a,b),_mm256_set1_epi16(1));
            __m128i ps=_mm_madd_epi16(signed_scale,_mm_loadu_si128(reinterpret_cast<const __m128i*>(p+8*i)));
            ps=_mm_add_epi32(ps,_mm_shuffle_epi32(ps,0x4e));
            ps=_mm_add_epi32(ps,_mm_shuffle_epi32(ps,0xb1));
            const float correction=_mm_cvtss_f32(_mm_cvtepi32_ps(ps));
            const float d=y[i].d*_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(int(m[i].d))));
            acc=_mm256_fmadd_ps(_mm256_set1_ps(d),_mm256_cvtepi32_ps(dot),acc);
            delta=Fa ? std::fma(d,correction,delta) : delta+original::mul_exact(d,correction);
        }
        const float total=original::hsum_ggml(acc);
        out[r-r0]=ff ? std::fma(IQ1S_DELTA,delta,total) : total+original::mul_exact(IQ1S_DELTA,delta);
    }
}
} // namespace planes232
