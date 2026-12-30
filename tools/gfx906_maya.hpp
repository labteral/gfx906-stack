// Host layout for the pinned Maya IQ1_S module arguments. Checked against ds4_iq.cuh.
#pragma once
#include <cstddef>
#include <cstdint>
#include <type_traits>

struct MayaArgs {
    const unsigned long long *plan_ptr, *grp_ptr;
    const int *grp_start, *grp_ent, *n_groups;
    size_t tr[3];
    int n_embd, n_ff;
    float limit;
    int pexp;
    const int8_t* xq;
    const float* xd;
    const int8_t* hq;
    const float* hd;
    float *h, *part;
    int tg, td, act, tu;
};
static_assert(sizeof(MayaArgs) == 144 && alignof(MayaArgs) == 8);
static_assert(offsetof(MayaArgs, tr) == 40 && offsetof(MayaArgs, xq) == 80 && offsetof(MayaArgs, h) == 112);
