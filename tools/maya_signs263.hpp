#pragma once
// Include in maya::ds4::gguf after the original AVX2 helpers.
namespace signs263 {
static_assert(sizeof(block_iq2_xxs)==66 && sizeof(block_q8_K)==292 && QK_K==256);
IQ_F16C inline __m256i prep(__m256i w) {
    // Each dword holds four 7-bit indices. Put two in each 16-bit word,
    // then one per byte. Parity supplies bit seven of each sign mask.
    auto part=_mm256_blend_epi16(w,_mm256_slli_epi32(w,2),0xaa);
    auto idx=_mm256_or_si256(_mm256_and_si256(part,_mm256_set1_epi32(0x007f007f)),
        _mm256_slli_epi32(_mm256_and_si256(part,_mm256_set1_epi32(0x3f803f80)),1));
    const auto pt=_mm256_broadcastsi128_si256(_mm_setr_epi8(
        0,-128,-128,0,-128,0,0,-128,-128,0,0,-128,0,-128,-128,0));
    auto fold=_mm256_and_si256(_mm256_xor_si256(idx,_mm256_srli_epi16(idx,4)),_mm256_set1_epi8(15));
    return _mm256_or_si256(idx,_mm256_shuffle_epi8(pt,fold));
}
IQ_F16C inline __m256i spread(__m256i signs,__m256i ctrl) {
    const auto mask=_mm256_set1_epi64x((long long)0x8040201008040201ull);
    return _mm256_add_epi8(_mm256_and_si256(_mm256_shuffle_epi8(signs,ctrl),mask),_mm256_set1_epi8(127));
}

IQ_F16C __attribute__((noinline)) static void rows(const uint8_t* w, const block_q8_K* y, float* out, int r0,int r1) {
    constexpr int n=9;
    // Match the lane order of shuffle_ps(0xdd). Each half sees chunks
    // 0,1,4,5 or 2,3,6,7. Prepare the input once for this range of rows.
    alignas(32) int8_t act[n][256];
#pragma GCC unroll 1
    for(int i=0;i<n;++i) {
#pragma GCC unroll 4
        for(int j=0;j<4;++j) {
            const int8_t* src=y[i].qs+(4*(j>>1)+(j&1))*32;
            auto a=_mm256_loadu_si256((const __m256i*)src);
            auto b=_mm256_loadu_si256((const __m256i*)(src+64));
            _mm256_store_si256((__m256i*)&act[i][64*j],_mm256_permute2x128_si256(a,b,0x20));
            _mm256_store_si256((__m256i*)&act[i][64*j+32],_mm256_permute2x128_si256(a,b,0x31));
        }
    }
    for(int r=r0; r<r1; ++r) {
        const uint8_t* row=w+size_t(r)*n*66;
        __m256 acc=_mm256_setzero_ps();
#pragma GCC unroll 1
        for(int i=0;i<n;++i) {
            const uint8_t* p=row+i*66+2;
            auto a=_mm256_loadu_si256((const __m256i*)p);
            auto b=_mm256_loadu_si256((const __m256i*)(p+32));
            auto words=_mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(a),_mm256_castsi256_ps(b),0xdd));
            auto signs=prep(words);
#if !defined(MAYA_EMULATE)
            // Keep the 32 byte indices as scalar loads. Extracting them
            // from the two sign vectors costs extra shuffles on Broadwell.
            std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
            auto sc=_mm256_or_si256(_mm256_srli_epi32(words,27),_mm256_set1_epi32(1));
            sc=_mm256_or_si256(sc,_mm256_slli_epi32(sc,16));
            auto first=_mm256_setzero_si256(), last=_mm256_setzero_si256();
#pragma GCC unroll 4
            for(int j=0;j<4;++j) {
                const uint8_t* q=p+8*(4*(j>>1)+(j&1));
                auto lo=tab4(iq2xxs_grid,q[0],q[1],q[16],q[17]);
                auto hi=tab4(iq2xxs_grid,q[2],q[3],q[18],q[19]);
                constexpr long long unit=0x0101010101010101LL;
                auto sl=spread(signs,_mm256_setr_epi64x(unit*(4*j),unit*(4*j+1),unit*(4*j),unit*(4*j+1)));
                auto sh=spread(signs,_mm256_setr_epi64x(unit*(4*j+2),unit*(4*j+3),unit*(4*j+2),unit*(4*j+3)));
                auto c=j==0 ? _mm256_shuffle_epi32(sc,0) : j==1 ? _mm256_shuffle_epi32(sc,0x55) :
                       j==2 ? _mm256_shuffle_epi32(sc,0xaa) : _mm256_shuffle_epi32(sc,0xff);
                const int8_t* z=act[i]+64*j;
                auto dl=_mm256_maddubs_epi16(lo,_mm256_sign_epi8(_mm256_load_si256((const __m256i*)z),sl));
                auto dh=_mm256_maddubs_epi16(hi,_mm256_sign_epi8(_mm256_load_si256((const __m256i*)(z+32)),sh));
                first=_mm256_add_epi32(first,_mm256_madd_epi16(dl,c));
                last=_mm256_add_epi32(last,_mm256_madd_epi16(dh,c));
            }
            // Restore the original eight integer lanes before the FMA.
            auto dot=_mm256_add_epi32(_mm256_permute2x128_si256(first,last,0x20),_mm256_permute2x128_si256(first,last,0x31));
            uint16_t bits;
            std::memcpy(&bits,p-2,2);
            const float d=_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(bits)))*y[i].d;
            acc=_mm256_fmadd_ps(_mm256_set1_ps(d),_mm256_cvtepi32_ps(dot),acc);
        }
        out[r-r0]=0.125f*hsum_ggml(acc);
    }
}
}
