// Included inside Maya's IQ implementation, after Raw1 and iq1_load.
// For a byte a + 16*b with trits in 0..2, the low nibble below is a + 3*b.
// No byte carries. Selector 8 reads the clear sign of byte 1, giving zero.
__device__ __forceinline__ uint32_t selector294(uint32_t g) {
    const uint32_t x = (g + ((g * 3u) >> 4)) & 0x0f0f0f0fu;
    return __builtin_amdgcn_perm(0x060504ffu, 0x03020107u, x);
}

__device__ __forceinline__ void decode294(const uint8_t* __restrict__ row, int kb, const uint32_t* tab, Sub& s) {
    Raw1 r;
    iq1_load<kIQ1_S>(row, kb, r);
    // Codes 7,1,2,3,ff,4,5,6,0 encode the nine pairs in order.
    // XOR 7 maps both trits to 2-t. Both ff and f8 produce the byte -1.
    const bool neg = r.h & 0x8000u;
    const uint32_t mask = neg ? 0u : 0x07070707u;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint32_t j = __builtin_amdgcn_perm(r.h >> (3 * l), r.q4, 0x0c0c0400u + l) & 2047u;
        const uint32_t u = tab[j] ^ mask;
        s.q[2 * l] = (int) __builtin_amdgcn_perm(0xf7fff707u, 0xf707ff07u, u);
        s.q[2 * l + 1] = (int) __builtin_amdgcn_perm(0xf70707ffu, 0xfff7f707u, u);
    }
    // Reverse the other sign in the integer product, before the FP32 conversion.
    const int scale = 2 * (int) ((r.h >> 12) & 7u) + 1;
    s.s0 = s.s1 = neg ? scale : -scale;
    s.d = __half2float(__ushort_as_half((unsigned short) r.s01)) * 0.125f;
}
