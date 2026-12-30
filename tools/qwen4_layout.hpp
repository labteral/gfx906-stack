// Kernel argument passed by value. Compare all fields to the pinned Strata header.
#pragma once
#include <cstddef>
#include <cstdint>
#include <type_traits>

struct QwenLayout {
    int gu_type, d_type;
    int64_t n_embd, n_ff;
    size_t gu_row, d_row, up_off, down_off, bytes, tail_off;
    int had_block;
    bool gu_nib;
    const float* d_signs;
};

struct QwenBlock {
    uint16_t scale, sum;
    int8_t q[32];
};

static_assert(sizeof(QwenLayout) == 88 && sizeof(void*) == 8 && sizeof(float) == 4);
static_assert(std::is_standard_layout_v<QwenLayout> && std::is_trivially_copyable_v<QwenLayout>);
static_assert(sizeof(QwenBlock) == 36 && offsetof(QwenBlock, q) == 4);
