// Optional host policy for 70-byte IQ1_S copies. It never changes who computes an expert.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace maya::ds4::cap304 {
using U = std::uint64_t;

inline constexpr int max_groups=36, max_pulls=16;

// Model only the overlap of CPU work, GPU transfers and their shared memory reads.
// The GPU tail is the same at every k. Each tick is 1/180 us, and 1 MB/s is 1 byte/us.
inline unsigned best(bool mixed, int cpu, int pulls, int mbps, int rate) {
    const U host=cpu ? 180ull*(mixed ? 132+305*cpu : 133+265*cpu) : 0;
    const U link=pulls ? 180ull*(mixed ? 27+652*pulls : 28+606*pulls) : 0;
    const U payload=U(cpu+pulls)*(mixed ? 7649280 : 6912000);
    const U matrices=mixed ? 2 : 3;
    const U extra=matrices*46080*20;
    const U saving=265*60*matrices*(rate-100)/rate;
    U lowest=~U{0};
    unsigned use=0;
    for (int k=0;k<=cpu;++k) {
        const U span=std::max(std::max(host-k*saving,link)*mbps,180*(payload+k*extra));
        if (span>=lowest) break;  // Convex. A tie favors fewer bytes.
        lowest=span;
        use=unsigned(k);
    }
    return use;
}

struct Table {
    unsigned char count[2][max_groups+1][max_pulls+1]{};
    bool active=false;

    // Initialize once on the lane service thread, before taking requests.
    bool setup(int mbps,int rate) {
        active=false;
        if (mbps<1 || mbps>1000000 || (rate!=100 && rate!=125 && rate!=150 && rate!=200)) return false;
        for (int m=0;m<2;++m)
            for (int p=0;p<=max_pulls;++p)
                for (int c=0;c+p<=max_groups;++c)
                    count[m][c][p]=static_cast<unsigned char>(best(m!=0,c,p,mbps,rate));
        active=true;
        return true;
    }

    // The mask indexes the original immutable entry vector, independent of job order.
    // A bit set to one means read the original weights for this eligible group.
    template<typename Eligible>
    U skip(int down,int width,int cpu,int pulls,Eligible eligible) const {
        if (!active || (down!=19 && down!=16) || width<1 || width>6 ||
            cpu<1 || cpu>max_groups || pulls<0 || pulls>max_pulls || cpu+pulls>6*width) return 0;
        unsigned left=count[down==16][cpu][pulls];
        if (left>=unsigned(cpu)) return 0;
        U mask=0;
        for (int i=0;i<cpu;++i) {
            if (!eligible(i)) continue;
            if (left) --left;
            else mask|=U{1}<<i;
        }
        return mask;
    }
};

inline int number(const char* v) {
    if (!v || *v<'1' || *v>'9') return 0;
    int n=0;
    for (;*v;++v) {
        if (*v<'0' || *v>'9' || n>100000) return 0;
        n=n*10+(*v-'0');
    }
    return n<=1000000 ? n : 0;
}

// Only the service thread updates this state. Workers receive an immutable bit mask.
struct Controller {
    Table table;
    bool reported=false;

    void start() {
        const char* on=std::getenv("DS4_TEST_CAP304");
        if (!on || on[0]!='1' || on[1]) return;
        const int mbps=number(std::getenv("DS4_TEST_CAP304_MBPS"));
        const int rate=number(std::getenv("DS4_TEST_CAP304_RATE"));
        if (!table.setup(mbps,rate)) {
            std::fprintf(stderr,"ds4: cap304 invalid parameters\n");
            return;
        }
        std::fprintf(stderr,"ds4: cap304 mbps=%d rate=%d\n",mbps,rate);
    }

    template<class Entries,class Bank>
    U mask(int layer,int down,int width,int pulls,const Entries& entries,const Bank* bank) {
        if (!bank || layer<0 || layer>=40 || entries.size()>max_groups || bank->size()!=40*384) return 0;
        const U disabled=table.skip(down,width,int(entries.size()),pulls,[&](int i) {
            const auto& en=entries[i];
            return en.n==1 && en.e>=0 && en.e<384 && !en.src[0] && !en.src[1] && !en.src[2] &&
                   (*bank)[384*layer+en.e].get()!=nullptr;
        });
        if (disabled && !reported) {
            std::fprintf(stderr,"ds4: cap304 selected original rows\n");
            reported=true;
        }
        return disabled;
    }
};
}  // namespace maya::ds4::cap304
