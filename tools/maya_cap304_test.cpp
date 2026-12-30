// Independent exhaustive minimum over all affordable group counts.
#include "maya_cap304.hpp"
#include <bit>
#include <cstdio>
#include <cstdlib>

using namespace maya::ds4::cap304;
static void check(bool ok) { if (!ok) std::abort(); }

int main() {
    check(number(nullptr)==0 && number("")==0 && number("01")==0 && number("1x")==0);
    check(number("1000000")==1000000 && number("1000001")==0 && number("40000")==40000);
    check(number("999999999999999999")==0);
    Controller cfg;
    cfg.start();
    if (cfg.table.active) {
        std::puts("active");
        return 0;
    }
    Table table;
    auto never=[](int) -> bool { std::abort(); };
    check(!table.skip(19,1,1,0,never));
    unsigned limits=0,masks=0;
    for (int bandwidth : {1,32000,36000,40000,48000,56000,76800,1000000}) {
        for (int rate : {100,125,150,200}) {
            check(table.setup(bandwidth,rate));
            for (int down : {19,16}) for (int p=0;p<=16;++p) for (int c=0;c+p<=36;++c) {
                const bool mixed=down==16;
                const int cap=table.count[mixed][c][p];
                check(cap>=0 && cap<=c);
                // Reprice every possible number of actual hits, even for splits the planner never picks.
                const U base=U(c+p)*46080*(100+(mixed ? 66 : 50));
                const U host=c ? U(c)*(mixed ? 305 : 265)+(mixed ? 132 : 133) : 0;
                const U transfer=p ? U(p)*(mixed ? 652 : 606)+(mixed ? 27 : 28) : 0;
                U best_price=~U{0};
                int best_hits=0;
                for (int h=0;h<=c;++h) {
                    const U projected=U(h)*(mixed ? 2 : 3);
                    const U bytes=base+projected*46080*20;
                    const U scaled=host*3*rate-265*projected*(rate-100);
                    const U value=std::max({scaled*bandwidth,transfer*3*rate*bandwidth,bytes*3*rate});
                    if (value<best_price) { best_price=value; best_hits=h; }
                    check(std::min(h,cap)==best_hits);
                    ++limits;
                    // Scatter the eligible entries across both ends, including high bits above 31.
                    const U set=((U{1}<<(h/2))-1) | (((U{1}<<(h-h/2))-1)<<(c-(h-h/2)));
                    const U skip=table.skip(down,6,c,p,[&](int i){ return (set>>i)&1; });
                    check(!(skip&~set) && std::popcount(set&~skip)==best_hits);
                    U wanted=set;
                    for (int j=0;j<best_hits;++j) wanted&=wanted-1;
                    check(wanted==skip);
                    ++masks;
                }
            }
        }
    }
    for (int width=1;width<=6;++width) check(!table.skip(19,width,6*width,1,never));
    for (int d : {-1,0,1,17,20}) check(!table.skip(d,1,2,1,never));
    for (int w : {-1,0,7,16}) check(!table.skip(19,w,2,1,never));
    for (int c : {-1,0,37}) check(!table.skip(16,6,c,0,never));
    for (int p : {-1,17}) check(!table.skip(16,6,2,p,never));
    for (int r : {0,99,124,151,201}) check(!table.setup(40000,r));
    for (int b : {-1,0,1000001}) check(!table.setup(b,150));
    check(!table.skip(16,1,1,0,never));
    std::printf("PASS  %u exact copy limits, %u sparse masks and inactive paths\n",limits,masks);
}
