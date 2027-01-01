// Host replay only. The caller substitutes entry zero for entry 255 in
// a private copy of the candidate table. Never change the reference.
#pragma once
#include <cstdint>
#include <initializer_list>

template<class Decode>
static bool check_iq2_fault323(Decode decode) {
    // All seven sign bits set also sets the parity sign. Check both signs
    // in all four fields, plus a row that never reads the damaged entry.
    unsigned changes = 0;
    for (int field = -1; field < 4; ++field) for (int sign : {1, -1}) {
        uint32_t ids = 0x02fe0100u;
        if (field >= 0) ids |= 255u << (8 * field);
        const uint32_t aux = sign < 0 ? 0x0fffffffu : 0;
        uint32_t clean[8], fault[8];
        decode(ids, aux, false, clean);
        decode(ids, aux, true, fault);
        for (int i = 0; i < 32; ++i) {
            const unsigned id = (ids >> (8 * (i / 8))) & 255;
            const int shift = 8 * (i % 8);
            const int want = sign * int((iq2xxs_grid[id] >> shift) & 255);
            const int got = int8_t(clean[i / 4] >> (8 * (i % 4)));
            const int bad = int8_t(fault[i / 4] >> (8 * (i % 4)));
            if (got != want || bad != (id == 255 ? sign * 8 : want)) return false;
            changes += got != bad;
        }
    }
    // Five of the eight magnitudes differ between these two pinned entries.
    return changes == 4 * 2 * 5;
}
