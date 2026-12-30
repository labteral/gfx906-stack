// Host-only wave64 partner selection for the two Qwen4 reduction tests.
#pragma once
#include <algorithm>
#include <cassert>

static int source266(int tid, int op, bool corrupt) {
    const int lane=tid&63, row=lane&~15, col=lane&15;
    if (corrupt && op==0x114) op=0x104;
    if (op<=0xff) return (lane&~3) | ((op >> (2*(col&3)))&3);
    if (op==0x104) return col<12 ? lane+4 : -1;
    if (op==0x114) return col>=4 ? lane-4 : -1;
    assert(op==0x128);
    return row+((col+16-8)&15);
}
// Read a valid source even for a zero-filled edge lane. The lane needs
// to take part in the exchange so its neighbors can read its value.
static int peer266(int tid, int op, int rows, int banks, bool zero, bool corrupt) {
    assert(rows==15 && banks==15 && zero);
    return std::max(0,source266(tid,op,corrupt));
}
static int value266(int tid, int op, int data, bool corrupt) {
    return source266(tid,op,corrupt)<0 ? 0 : data;
}
