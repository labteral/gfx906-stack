// Shared by the original-weight and resident-copy CPU fixtures. All weights are synthetic.
#ifdef MAYA_EMULATE
static int calls256_mode() { return original::g_iq1_fma; }
#else
extern "C" int calls256_mode();
#endif

#include "maya_banks.hpp"

static int calls256(char** argv) {
    std::string_view arm=argv[1],layout=argv[2];
    const int workers=std::atoi(argv[3]),banks=std::atoi(argv[4]),td=std::atoi(argv[5]);
    const int passes=std::atoi(argv[6]),zone=std::atoi(argv[7]);
#ifdef MAYA_CALLS287
    assert(arm=="stock" || arm=="first" || arm=="all" || arm=="store");
#else
    assert(arm=="stock" || arm=="stage251" || arm=="share253");
#endif
    assert(groups256(layout)>0);
    assert(workers>=1 && workers<=64 && (banks==1 || banks==4) && (td==19 || td==16));
    assert((!passes || passes==64 || passes==256) && zone>=-1 && zone<256 && (passes || zone==-1));
#if defined(MAYA_EMULATE) || !defined(__linux__) || !defined(__x86_64__)
    assert(!passes && zone==-1);
#endif
#ifdef MAYA_EMULATE
    original::g_iq1_fma=3;
#endif
    Reader m;
    m.one_gpu_path();
    assert(!m.ln_one && !m.one_auto && m.ln_win && m.ln_land);
#ifdef MAYA_CALLS287
    const int fma=calls256_mode();
    if ((fma!=1 && fma!=3) || !gg::ready233()) return 77;
#else
    m.setup();
    const int fma=calls256_mode();
    if ((fma!=1 && fma!=3) || (arm!="stock" && !m.pair248_ready.load())) return 77;
    assert(m.pair248_ready.load()==(arm!="stock") && bool(m.share253)==(arm=="share253"));
#endif
    m.down_size=td==16?66:50;
    m.g.lim=1.5f;
    std::vector<std::unique_ptr<Bank256>> bank;
    for (int i=0;i<banks;++i) bank.push_back(std::make_unique<Bank256>(td,i,layout));
#ifdef MAYA_CALLS287
    m.bind(bank,td,arm);
#else
    Layer layer;
    layer.lay[2]=td;
#endif
    const int slots=bank[0]->slots,inputs=bank[0]->inputs;
    m.c_xh.resize((kWin+slots+1)*E0);
    m.c_xhd.resize((slots+1)*F0);
    m.c_yd.resize((slots+1)*E0);
    Pool pool(workers-1);
    m.pools={&pool};
    auto invoke=[&](int i) {
        const auto& b=*bank[i];
#ifdef MAYA_CALLS287
        const auto& layer=m.L[i];
#endif
        m.cpu_experts_iq(layer,b.data.x.data(),b.ents,b.data.stride,nullptr);
    };
    auto reset=[&]() {
        for (auto* a : {&m.c_xh,&m.c_xhd,&m.c_yd}) std::fill(a->begin(),a->end(),sentinel);
    };
    auto output=[&]() { snapshot256(m,inputs,slots,emit); };

    for (int i=0;i<banks;++i) {
        reset();
        invoke(i);
        output();
    }
    assert(std::fflush(stdout)==0);
    // Warm up after I/O. Only complete calls and selection of the next
    // resident bank are inside the measured interval.
    for (int i=0;i<banks;++i) invoke(i);
    const int jobs=m.jobs;
    long long ns=0,uj=0;
    if (passes) {
        using Clock=std::chrono::steady_clock;
        const auto initial=energy256(zone);
        const auto start=Clock::now();
        for (int i=0;i<passes;++i) invoke(i & (banks-1));
        const auto end=Clock::now();
        uj=energy256(zone)-initial;
        ns=std::chrono::duration_cast<std::chrono::nanoseconds>(end-start).count();
        assert(ns>0 && (zone<0 || uj>0));
    } else {
        for (int i=0;i<banks;++i) invoke(i);
    }
    output();
    assert(std::fflush(stdout)==0 && fma==calls256_mode());
    std::fprintf(stderr,"calls256 layout=%s workers=%d banks=%d td=%d calls=%d slots=%d inputs=%d "
                        "jobs=%d fma=%d ns=%lld uj=%lld\n",argv[2],workers,banks,td,passes?passes:banks,
                 slots,inputs,m.jobs-jobs,fma,ns,uj);
    return 0;
}
