#pragma once
// Included after the Maya IQ1_S definitions and the original arithmetic helpers.
namespace pair248 {
// Keep the original IQ1_S blocks. Pair neighboring chunks in the Q8
// activation so their first and second halves can share a scale vector.
struct alignas(32) Input { int8_t qs[256]; int16_t sums[8]; float d; };
static_assert(sizeof(Input)==288);

IQ_F16C inline void setup(const block_q8_K& y, Input& z) {
    // A01 B01 A23 B23, where each digit represents eight bytes.
    for(int ib=0;ib<8;ib+=2) for(int j=0;j<2;++j)
        for (int u=0;u<2;++u) std::memcpy(&z.qs[32*ib+32*u+16*j],&y.qs[32*ib+32*j+16*u],16);
    z.d=y.d;
    _mm_storeu_si128(reinterpret_cast<__m128i*>(z.sums),_mm_hadd_epi16(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(y.bsums)),
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(y.bsums+8))));
}

inline constexpr int max_blocks=20;
template<bool Fa>
IQ_F16C void rows(const block_iq1_s* data,size_t stride,int nb,const block_q8_K* y,float* out,int r0,int r1,bool ff) {
    thread_local std::vector<Input> buf;
    buf.resize(size_t(nb));
    Input* in=buf.data();
    for (int i=0;i<nb;++i) setup(y[i],in[i]);
    const __m256i ca = _mm256_setr_epi8(0, 1, 0, 1, 0, 1, 0, 1, 2, 3, 2, 3, 2, 3, 2, 3, 4, 5, 4, 5, 4, 5, 4, 5, 6, 7, 6, 7, 6, 7, 6, 7);
    const __m256i cb = _mm256_add_epi8(ca, _mm256_set1_epi8(8));
    const __m256i mul = _mm256_setr_epi16(512, 64, 8, 1, 512, 64, 8, 1, 512, 64, 8, 1, 512, 64, 8, 1);
    const __m256i m0e = _mm256_set1_epi16(0x0E00);
    const __m128i k14 = _mm_set1_epi16(14), k1 = _mm_set1_epi16(1);
    for (int r=r0; r<r1; ++r) {
        const block_iq1_s* x=data+size_t(r)*stride;
        __m256 acc=_mm256_setzero_ps();
        float delta=0;
        // Maya's original 11-bit grid index construction, one segment.
        alignas(32) uint16_t ix[32*max_blocks];
        for (int i=0; i<nb; ++i) {
            const __m128i qh=_mm_loadu_si128(reinterpret_cast<const __m128i*>(x[i].qh));
            const __m256i h = _mm256_broadcastsi128_si256(qh);
            const __m256i ja = _mm256_or_si256(_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*) x[i].qs)),
                             _mm256_srli_epi16(_mm256_and_si256(_mm256_mullo_epi16(_mm256_shuffle_epi8(h, ca), mul), m0e), 1));
            const __m256i jb = _mm256_or_si256(_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*) (x[i].qs + 16))),
                             _mm256_srli_epi16(_mm256_and_si256(_mm256_mullo_epi16(_mm256_shuffle_epi8(h, cb), mul), m0e), 1));
            _mm256_store_si256((__m256i*)(ix+32*i),ja);
            _mm256_store_si256((__m256i*)(ix+32*i+16),jb);
        }
        for (int i=0; i<nb; ++i) {
            const __m128i qh=_mm_loadu_si128(reinterpret_cast<const __m128i*>(x[i].qh));
            const __m128i ls16 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(qh, 11), k14), k1);
            const __m128i signed_scale = _mm_sign_epi16(ls16, _mm_or_si128(qh, k1));
            const __m256i pos=_mm256_broadcastsi128_si256(ls16);
            // Even chunk scales in the low lane, odd scales in the high lane.
            const __m256i scales0=_mm256_shuffle_epi8(pos,_mm256_setr_epi32(
                0,0x04040404,0x08080808,0x0c0c0c0c,0x02020202,0x06060606,0x0a0a0a0a,0x0e0e0e0e));
            __m256i first=_mm256_setzero_si256(),last=_mm256_setzero_si256();
#pragma GCC unroll 4
            for (int ib=0; ib<8; ib+=2) {
                const uint16_t* p=ix+32*i+ib*4;
                const __m256i lo=_mm256_set_epi64x(iq1s_grid[p[5]],iq1s_grid[p[4]],iq1s_grid[p[1]],iq1s_grid[p[0]]);
                const __m256i hi=_mm256_set_epi64x(iq1s_grid[p[7]],iq1s_grid[p[6]],iq1s_grid[p[3]],iq1s_grid[p[2]]);
                const __m256i scales=ib==0 ? _mm256_shuffle_epi32(scales0,0x00) :
                                     ib==2 ? _mm256_shuffle_epi32(scales0,0x55) :
                                     ib==4 ? _mm256_shuffle_epi32(scales0,0xaa) :
                                             _mm256_shuffle_epi32(scales0,0xff);
                const int8_t* src=in[i].qs+32*ib;
                const __m256i a=_mm256_maddubs_epi16(scales,_mm256_sign_epi8(_mm256_load_si256((const __m256i*)src),lo));
                const __m256i b=_mm256_maddubs_epi16(scales,_mm256_sign_epi8(_mm256_load_si256((const __m256i*)(src+32)),hi));
                first=_mm256_add_epi16(first,a);
                last=_mm256_add_epi16(last,b);
            }
            // Merge even and odd chunks, restoring the original eight dot
            // lanes before conversion. 8 pairs * 2 bytes * 15 * 128 < 32768.
            const __m256i a=_mm256_permute2x128_si256(first,last,0x20),b=_mm256_permute2x128_si256(first,last,0x31);
            const __m256i dot=_mm256_madd_epi16(_mm256_add_epi16(a,b),_mm256_set1_epi16(1));
            __m128i ps=_mm_madd_epi16(signed_scale,_mm_loadu_si128(reinterpret_cast<const __m128i*>(in[i].sums)));
            ps=_mm_add_epi32(ps,_mm_shuffle_epi32(ps,0x4e));
            ps=_mm_add_epi32(ps,_mm_shuffle_epi32(ps,0xb1));
            const float correction=_mm_cvtss_f32(_mm_cvtepi32_ps(ps));
            const float d=in[i].d*_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(int(x[i].d))));
            acc=_mm256_fmadd_ps(_mm256_set1_ps(d),_mm256_cvtepi32_ps(dot),acc);
            delta=Fa ? std::fma(d,correction,delta) : delta+original::mul_exact(d,correction);
        }
        const float total=original::hsum_ggml(acc);
        out[r-r0]=ff ? std::fma(IQ1S_DELTA,delta,total) : total+original::mul_exact(IQ1S_DELTA,delta);
    }
}

inline bool enabled(const char* flag) {
    return flag && flag[0]=='1' && flag[1]=='\0';
}

// Keep the 2,048-element calibration call and the model's chosen FMA mode.
// Only the two unpadded XS projection lengths are eligible in a live process.
inline bool dispatch(bool on,int mode,const uint8_t* w,size_t rb,int n,const void* const* act,
                     int nt,float* const* out,int r0,int r1) {
    if (!on || nt!=1 || (mode!=1 && mode!=3) || (n!=2304 && n!=5120) || r0<0 || r0>=r1 ||
        rb!=size_t(n/QK_K)*sizeof(block_iq1_s) || uintptr_t(w)%alignof(block_iq1_s) ||
        uintptr_t(act[0])%alignof(block_q8_K)) return false;
    rows<true>(reinterpret_cast<const block_iq1_s*>(w),n/QK_K,n/QK_K,
               static_cast<const block_q8_K*>(act[0]),out[0],r0,r1,mode==3);
    return true;
}
} // namespace pair248
