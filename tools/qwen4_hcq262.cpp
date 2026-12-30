// Compare complete narrow HC outputs. The driver captures only synthetic data.
#include "gfx906_lanes.hpp"

static int peer262(int lane, unsigned mode, bool corrupt) {
    assert(mode < 0x8000 && (mode & 1023) == 31);
    if (corrupt && mode == 0x401f) mode = 0x201f;
    return (lane & 31) ^ (mode >> 10);
}
#define __builtin_amdgcn_ds_swizzle(value,control) \
    (co_await Exchange<int>(LaneOp::Read,__LINE__,32,value,peer262(threadIdx.x,control,wrong)))
#include "qwen4_hc_replay.hpp"

template<class V> void emit(const V& v) {
    const auto n = std::fwrite(v.data(),sizeof(v[0]),v.size(),stdout);
    assert(n == v.size());
}

int main() {
    constexpr bool compact = STRATA_TEST_HCQ262 == 1;
    for (T=1; T<=4; ++T) {
        selected = 0;
        select_hc(T);
        assert(selected == (T==3 ? 4 : T));
        for (int flags=0; flags<8; ++flags) {
            Data d(flags == 4 ? 0 : flags); // Include a zero activation row when Q8 is enabled.
            auto o = selected == 4 ? replay<4,compact>(d,flags)
                   : selected == 2 ? replay<2,compact>(d,flags) : replay<1,compact>(d,flags);
            emit(o.r); emit(o.lo); emit(o.rs); emit(o.inj); emit(o.mixed); emit(o.part); emit(o.q8);
        }
    }
    assert(!incorrect_sums);
    if constexpr (compact) {
        T=4;
        wrong=true;
        replay<4,true>(Data(7),7);
        assert(incorrect_sums > 0);
        std::fprintf(stderr,"hcq262 rejected %d incorrect headers\n", incorrect_sums);
    }
    assert(!std::ferror(stdout));
}
