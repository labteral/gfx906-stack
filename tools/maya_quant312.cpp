// Compare complete Maya CPU calls with the original and SIMD quantizers.
#include <array>
#include <memory>
#include <string_view>
#include <atomic>
#ifdef MAYA_AUDIT312
static std::atomic<long long> blocks312{0};
#include "audit312.inc"
#else
#include "ds4_iq_cpu.cpp"
#endif
#ifdef NDEBUG
#error "quant312 requires assertions"
#endif
#define MAYA_REAL_IQ
#include "host312.inc"
#include "weights312.inc"
#include "maya_banks.hpp"

static void emit(const void* ptr, size_t length) {
    assert(std::fwrite(ptr,1,length,stdout)==length);
}

int measure312(int argc, char** argv) {
#if defined(IQ_X86) || (defined(__aarch64__) && defined(__ARM_NEON))
    if (argc!=8) return 2;
    const std::string_view arm=argv[1],layout=argv[2];
    const int workers=std::atoi(argv[3]),banks=std::atoi(argv[4]),td=std::atoi(argv[5]);
    const int passes=std::atoi(argv[6]),zone=std::atoi(argv[7]);
    assert((arm=="stock" || arm=="quant311") && groups256(layout)>0);
    assert(workers>=1 && workers<=64 && (banks==1 || banks==4) && (td==19 || td==16));
    assert((!passes || passes==64 || passes==256) && zone>=-1 && zone<256 && (passes || zone==-1));
    const bool active = gg::quant311::mode()!=gg::quant311::Mode::off;
    if (active != (arm=="quant311")) return 77;
    gg::iq_cpu_iq1s_rows(true);
    const int own=gg::iq_cpu_own_rows(19);
#ifdef IQ_X86
    const int fma=gg::g_iq1_fma;
#endif
    Original m;
#include "loop312.inc"
    assert(m.pools.size()==1 && m.pools.front()==&pool && pool.size()==workers);
    assert(std::fflush(stdout)==0 && own==gg::iq_cpu_own_rows(19));
#ifdef IQ_X86
    assert(fma==gg::g_iq1_fma);
    std::fprintf(stderr,"reader312 fma=%d\n",fma);
#endif
#ifdef MAYA_AUDIT312
    const long long blocks=blocks312.load();
    assert(!passes && blocks==(arm=="stock" ? 0 : (inputs*20+slots*9)*3*banks));
    std::fprintf(stderr,"audit312 blocks=%lld\n",blocks);
#endif
    std::fprintf(stderr,"calls312 layout=%s workers=%d banks=%d td=%d calls=%d slots=%d inputs=%d "
                        "jobs=%d own=%d active=%d ns=%lld uj=%lld\n",argv[2],workers,banks,td,passes?passes:banks,
                 slots,inputs,m.jobs-jobs,own,int(active),ns,uj);
    return 0;
#else
    return 77;
#endif
}
} // namespace maya::ds4

int main(int argc, char** argv) { return maya::ds4::measure312(argc,argv); }
