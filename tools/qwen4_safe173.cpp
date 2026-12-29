// Compile as ordinary host C++ with ROCm's official vector type. No HIP runtime.
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <hip/hip_vector_types.h>
#include "qwen4_q6.hpp"

static_assert(std::is_same_v<int4, HIP_vector_type<int, 4>>);
static_assert(sizeof(int4) == 16 && alignof(int4) == 16 && std::is_trivially_copyable_v<int4>);
static_assert(sizeof(Q6KBlock) == 210 && alignof(Q6KBlock) == 2);
static_assert(sizeof(Q81Block) == 36 && alignof(Q81Block) == 4);
static_assert(offsetof(Q6KBlock, ql) == 0 && offsetof(Q6KBlock, qh) == 128 && offsetof(Q81Block, qs) == 4);
static void check(bool valid) {
    if (!valid) { std::fputs("incorrect load, address or coverage\n", stderr); std::exit(2); }
}
static unsigned residue(const void* ptr) { return unsigned(reinterpret_cast<std::uintptr_t>(ptr) % 16); }
static const char* const names[] = {"ql", "qh", "u1", "u0"};

static unsigned hist[4][16][16];
static void record(int id, unsigned base, const void* address, const void* actual, const void* expected) {
    check(address == expected && std::memcmp(actual, expected, 16) == 0);
    ++hist[id][base][residue(address)];
}
static void exercise(int t, const Q6KBlock* w, const Q81Block* x) {
    for (int g = 0; g < 16; ++g) {
#include "lane-offsets.inc"
        for (int kbx = g / 8; kbx < 8; kbx += 2) {
            for (int r = 0; r < 2; ++r) {
                const Q6KBlock* b = w + 8*r + kbx;
                int4 ql, qh;
#include "safe-q6.inc"
                record(0, residue(w), b->ql + 4*iqs0, &ql, b->ql + 16*(g & 7));
                record(1, residue(w), b->qh + 4*qh_int, &qh, b->qh + 32*((g >> 2) & 1) + 16*(g & 1));
            }
            for (int j = 0; j < t; ++j) {
                const Q81Block* xj = x + j*64 + kbx*8;
                int4 u0, u1;
#include "safe-q8.inc"
                const int slot = (g & 4) + ((g >> 1) & 1);
                record(2, residue(x), xj[bq8 + 2].qs + 4*(iqs0 % 8), &u1, xj[slot+2].qs + 16*(g & 1));
                record(3, residue(x), xj[bq8].qs + 4*(iqs0 % 8), &u0, xj[slot].qs + 16*(g & 1));
            }
        }
    }
}
int main() {
    alignas(16) Q6KBlock w[16 + 7]{};
    alignas(16) Q81Block x[6 * 64 + 3]{};
    check(!residue(w) && !residue(x));
    unsigned seed = 173;
    auto byte = [&] { seed = seed * 1664525u + 1013904223u; return seed >> 24; };
    for (auto& b : w) {
        for (auto& v : b.ql) v = static_cast<unsigned char>(byte());
        for (auto& v : b.qh) v = static_cast<unsigned char>(byte());
    }
    for (auto& b : x) for (auto& v : b.qs) v = static_cast<signed char>(byte());
    // Shifting whole records covers every legal base residue without fabricating pointers.
    std::puts("columns,field,base0_reads,base0_unaligned,all_reads,all_unaligned");
    for (int t = 1; t <= 6; ++t) {
        std::memset(hist, 0, sizeof hist);
        for (int i = 0; i < 8; ++i)
            for (int j = 0; j < 4; ++j) exercise(t, w+i, x+j);
        for (int id = 0; id < 4; ++id) {
            unsigned first = 0, unaligned0 = 0, total = 0, unaligned = 0;
            for (unsigned base = 0; base < 16; ++base) {
                for (unsigned at = 0; at < 16; ++at) {
                    const unsigned offset = (at + 16 - base) % 16;
                    const bool weight = id < 2;
                    const bool live = weight ? base % 2 == 0 && offset % 2 == 0 :
                        base % 4 == 0 && (id == 2 ? offset == 12 || offset == 0 : offset == 4 || offset == 8);
                    const unsigned count = hist[id][base][at];
                    check(count == (live ? (weight ? 64u : 256u * t) : 0u));
                    total += count;
                    if (at) unaligned += count;
                    if (base == 0) {
                        first += count;
                        if (at) unaligned0 += count;
                    }
                }
            }
            std::printf("%d,%s,%u,%u,%u,%u\n", t, names[id], first, unaligned0, total, unaligned);
        }
    }
}
