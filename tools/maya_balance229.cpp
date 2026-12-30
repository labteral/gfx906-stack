// Compare the Python model with the pinned C++ split loops at each pair of rates.
#include "ds4_pcie.hpp"
#include <cassert>
namespace pcie = maya::ds4::pcie;

int main() {
    int blob, cpu, link, n_u, expected, time_units;
    unsigned windows = 0, tokens = 0;
    while (std::scanf("%d %d %d %d %d %d", &blob,&cpu,&link,&n_u,&expected,&time_units) == 6) {
        const bool iq2 = blob == 7649280;
        assert((iq2 || blob == 6912000) && cpu > 0 && link >= 0);
        struct { pcie::Costs cost; } C;
#include "fixed.inc"
        C.cost.c *= 100.0/cpu;
        if (link) C.cost.p *= 100.0/link;
        else C.cost.p = (8.0*blob/16) * (130.0/128) / 8e6; // ms, one direction
        const auto& k = C.cost;
        constexpr int n_cold = 0, ln_win_max = 16;
        struct { int slots; } D{16};
        std::vector<int> ex(n_u);
        int ns = 0;
#include "window.inc"
        assert(ns == expected && std::llround(bt*60000) == time_units);
        ++windows;
        if (n_u <= 6) {
            double ms = -1;
            auto mask = pcie::split(k,n_u,0,n_u,&ms);
            assert(__builtin_popcount(mask) == ns && std::llround(ms*60000) == time_units);
            ++tokens;
        }
    }
    assert(std::feof(stdin) && windows && tokens*97 == windows*7);
    std::fprintf(stderr,"PASS  %u window splits and %u token masks with pinned Maya costs\n",windows,tokens);
}
