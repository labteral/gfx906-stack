// Optional 58-byte host copy. Included inside planes232 in maya_tile236.hpp.
// Bytes 0..27 and 54..57 carry the five-trit codes. Bits within each
// ten-byte strip at 28..37 and 42..51 hold the other three trits per column.
// The four scale bytes are at 38..41 and the original FP16 factor at 52..53.
#pragma once
struct Codes { uint8_t q[58]; };
static_assert(sizeof(Codes)==58);

// A three-trit code x in 0..26 selects starts[x%16] + floor(x/16).
// Two-bit fields 10 and 11 both select a negative activation via vpsignb.
inline constexpr uint8_t starts281[16]={0,3,5,12,15,17,20,28,48,51,53,22,30,62,60,61};
inline constexpr uint8_t extras281[16]={0x40,0xc0,0x10,0x50,0xd0,0x30,0x70,0xf0,0,0,0,0,0,0,0,0};
inline constexpr auto inv281=[] {
    std::array<uint8_t,64> tab{};
    tab.fill(255);
    for (int i=0;i<27;++i) {
        const int v=starts281[i&15]+(i>>4);
        const int canonical=v|((v>>1)&0x15);
        if (tab[canonical]!=255) std::abort();
        tab[canonical]=uint8_t(i);
    }
    return tab;
}();

inline void put(Codes& out,int side,int j,uint8_t code) {
    const int pos=j<28 ? j : j+26;
    const int x=inv281[code&63];
    if (x==255) std::abort();
    if (side==0) {
        // Put the even column above its odd neighbor within each ten-bit pair.
        const int bit=10*((j%16)/2)+((j&1) ? 0 : 5);
        const int at=(j<16 ? 28 : 42)+bit/8;
        const int small=x<<(bit%8);
        out.q[at]|=uint8_t(small);
        if (bit%8>3) out.q[at+1]|=uint8_t(small>>8);
        out.q[pos]=code&0xc0;
        return;
    }
    // Combine the fourth trit of each half. Eight nonzero pairs use
    // high bits directly. For the zero pair choose h so 27 <= x+4h <= 30.
    const int v=out.q[pos]|((code>>2)&0x30);
    if (!v) {
        const int h=(30-x)/4;
        out.q[pos]=uint8_t(x+4*h+32*h);
    } else {
        int k=0;
        while (k<8 && v!=extras281[k]) ++k;
        if (k>=8) std::abort();
        out.q[pos]=uint8_t(x+32*k);
    }
}

IQ_F16C inline __m256i unpack281(__m256i v) {
    const auto t=_mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(starts281)));
    return _mm256_sub_epi8(_mm256_shuffle_epi8(t,v),_mm256_cmpgt_epi8(v,_mm256_set1_epi8(15)));
}

IQ_F16C inline void decode(const Codes& src,__m256i& left,__m256i& right,__m256i& last) {
    // The overlapping unaligned reads end at bytes 31 and 57. Use just the
    // last dword of the second read to complete the 32 five-trit bytes.
    const auto first=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src.q));
    const auto p=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src.q+26));
    const auto v=_mm256_blend_epi32(first,p,0x80);
    // Each low field starts at offset 0, 2, 4 or 6 within the extracted
    // word. Move it into the upper byte while aligning the high field below.
    const auto w=_mm256_shuffle_epi8(p,_mm256_setr_epi8(
        2,3,3,4,4,5,5,6,7,8,8,9,9,10,10,11, 0,1,1,2,2,3,3,4,5,6,6,7,7,8,8,9));
    const auto hi=_mm256_mulhi_epu16(w,_mm256_setr_epi16(
        2048,512,128,32,2048,512,128,32,2048,512,128,32,2048,512,128,32));
    const auto lo=_mm256_mullo_epi16(w,_mm256_setr_epi16(
        256,64,16,4,256,64,16,4,256,64,16,4,256,64,16,4));
    const auto a=_mm256_or_si256(_mm256_and_si256(hi,_mm256_set1_epi16(31)),
                                  _mm256_and_si256(lo,_mm256_set1_epi16(31*256)));
    const auto lower=_mm256_and_si256(v,_mm256_set1_epi8(31));
    const auto upper=_mm256_and_si256(_mm256_srli_epi16(v,5),_mm256_set1_epi8(7));
    const auto exc=_mm256_cmpgt_epi8(lower,_mm256_set1_epi8(26));
    // For the ninth pair subtract 4h and set the shuffle's high bit to
    // select zero. The upper fields are at most 7, so no byte can overflow.
    const auto b=_mm256_sub_epi8(lower,_mm256_slli_epi16(_mm256_and_si256(upper,exc),2));
    const auto tags=_mm256_or_si256(upper,exc);
    const auto tab=_mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(extras281)));
    left=unpack281(a);
    right=unpack281(b);
    last=_mm256_shuffle_epi8(tab,tags);
}
