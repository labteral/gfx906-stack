// Host-only DPP simulator. The four controls below each preserve a 16-lane row.
#pragma once
#include "gfx906_lanes.hpp"
#include <bit>

constexpr int dpp195_source(int lane, int op) {
    if (op == 0x140) return (lane & ~15) + 15 - (lane & 15);
    if (op == 0x141) return (lane & ~7) + 7 - (lane & 7);
    return (lane & ~3) | ((op >> ((lane & 3)*2)) & 3);
}
template <int Op, int Row, int Bank, bool Bound>
consteval int dpp195_delta() {
    static_assert(Row == 15 && Bank == 15 && !Bound);
    static_assert(Op == 0x140 || Op == 0x141 || Op == 0x4e || Op == 0xb1);
    const int mask = dpp195_source(0, Op);
    for (int i = 0; i < 64; ++i)
        if ((i ^ mask) != dpp195_source(i, Op)) throw "not an XOR permutation";
    return mask;
}

// At every exchange each lane joins two disjoint sets of candidates.
consteval bool dpp195_cover(int width) {
    uint64_t seen[64]{}, next[64]{};
    for (int i = 0; i < width; ++i) seen[i] = uint64_t(1) << i;
    for (int op : {-32,-16,0x140,0x141,0x4e,0xb1}) {
        if (-op >= width) continue;
        for (int i = 0; i < width; ++i) {
            const int j = op < 0 ? (i ^ -op) : dpp195_source(i,op);
            if (j < 0 || j >= width || (seen[i] & seen[j])) return false;
            next[i] = seen[i] | seen[j];
        }
        for (int i = 0; i < width; ++i) seen[i] = next[i];
    }
    for (int i = 0; i < width; ++i)
        if (seen[i] != (UINT64_MAX >> (64-width))) return false;
    return true;
}
static_assert(dpp195_cover(32) && dpp195_cover(64));

// Both supported shapes contain complete 32-lane groups. No DPP touches the other half.
#define __float_as_int(x) std::bit_cast<int>(x)
#define __int_as_float(x) std::bit_cast<float>(x)
#define __builtin_amdgcn_mov_dpp(v, op, row, bank, bound) \
    (co_await Exchange(LaneOp::Butterfly, __LINE__, 32, v, dpp195_delta<op,row,bank,bound>()))
