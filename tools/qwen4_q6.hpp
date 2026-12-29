// Standalone Q6_K experiment for the 2048-input 0012 kernel. Little endian.
#pragma once

// Substitute declarations for the two native records in the patch.
struct Q6KBlock {
    unsigned char ql[128], qh[64];
    signed char scales[16];
    _Float16 d;
};
struct Q81Block { unsigned ds; signed char qs[32]; };
static_assert(sizeof(Q6KBlock) == 210 && sizeof(Q81Block) == 36);
static_assert(__builtin_offsetof(Q6KBlock, d) == 208 && __builtin_offsetof(Q81Block, qs) == 4);
constexpr int Q8K = 32;

// One slot per 32 weights consumed together by a lane. The original d is
// still shared by the eight slots of a block. No extra bytes per row.
struct alignas(16) Q6Row {
    int4 low[64];
    uint2 high[64];
    unsigned short scales[64];
    _Float16 d[8];
};
static_assert(sizeof(int4) == 16 && sizeof(uint2) == 8);
static_assert(sizeof(Q6Row) == 8 * sizeof(Q6KBlock));

#ifndef __HIP_DEVICE_COMPILE__
inline void pack_q6(const Q6KBlock* src, Q6Row& dst) {
    for (int b = 0; b < 8; ++b) {
        const auto& w = src[b];
        __builtin_memcpy(dst.low + 8*b, w.ql, sizeof w.ql);
        __builtin_memcpy(dst.d + b, &w.d, sizeof w.d);
        for (int u = 0; u < 8; ++u) {
            const int slot = 8*b + u, so = 8*(u/4) + u%4;
            dst.scales[slot] = (w.scales[so] & 255) | ((w.scales[so+4] & 255) << 8);
            // Slots u and u^2 share 16 source bytes. Each needs two bits
            // per nibble. Combine the two eight-byte halves into one read.
            const auto* h = w.qh + 32*(u/4) + 16*(u%2);
            auto* p = reinterpret_cast<unsigned char*>(&dst.high[slot]);
            for (int j = 0; j < 8; ++j)
                p[j] = ((h[j] >> (u & 2)) & 0x33) | (((h[j+8] >> (u & 2)) & 0x33) << 2);
        }
    }
}
#endif

// Keep the control and Q8_1 payload reads valid at unaligned addresses.
__device__ __forceinline__ int4 load4(const void* p) {
    int4 a;
    __builtin_memcpy(&a, p, sizeof a);
    return a;
}

// The original decoder masks bits 0..1 and 4..5 of each byte of vh.
// Bits 2..3 and 6..7 now supply the last two words of the same lane.
__device__ __forceinline__ void load_q6(const Q6Row& row, int slot, int (&vl)[4],
                                        unsigned (&vh)[4], int& sc0, int& sc1, float& d) {
    const int4 l = row.low[slot];
    const uint2 h = row.high[slot];
    const unsigned pair = row.scales[slot];
    sc0 = static_cast<signed char>(pair);
    sc1 = static_cast<signed char>(pair >> 8);
    d = row.d[slot / 8];
    vl[0] = l.x; vl[1] = l.y; vl[2] = l.z; vl[3] = l.w;
    vh[0] = h.x; vh[1] = h.y; vh[2] = h.x >> 2; vh[3] = h.y >> 2;
}
