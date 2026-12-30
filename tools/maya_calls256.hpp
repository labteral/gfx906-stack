// Included from maya_lane254.cpp inside its namespace. All weights are synthetic.
#ifdef MAYA_EMULATE
static int calls256_mode() { return original::g_iq1_fma; }
#else
extern "C" int calls256_mode();
#endif

struct Bank256 {
    Native data;
    std::vector<LaneEnt> ents;
    int inputs=0, slots=0;

    Bank256(int td,int index,std::string_view layout) :
        data(td,0x128191u + 7919u*index), ents(Native::ne) {
        for (auto& v : data.x) v=(int(data.next()>>16)-32768)/32768.f;
        for (int j=0;j<Native::ne;++j) {
            auto& e=ents[j];
            e.e=j;
            e.slot0=slots;
            e.n=1+(layout=="mixed" && j>=2);
            for (int i=0;i<e.n;++i) {
                int t=layout=="distinct"?j:(layout=="mixed" && j>=2?j-2+i:0);
                e.tok[i]=t;
                inputs=std::max(inputs,t+1);
            }
            slots+=e.n;
            for (int r=0;r<3;++r) e.src[r]=data.matrices[j][r].data();
        }
    }
};

// Read one explicitly requested RAPL zone. A missing counter or a rollover
// invalidates the run. The controller checks the package and CPU set first.
static long long energy256(int zone) {
    if (zone<0) return 0;
    const auto path="/sys/class/powercap/intel-rapl:"+std::to_string(zone)+"/energy_uj";
    auto* f=std::fopen(path.c_str(),"r");
    long long value=-1;
    assert(f && std::fscanf(f,"%lld",&value)==1 && value>=0);
    assert(std::fclose(f)==0);
    return value;
}

static int calls256(char** argv) {
    std::string_view arm=argv[1],layout=argv[2];
    const int workers=std::atoi(argv[3]),banks=std::atoi(argv[4]),td=std::atoi(argv[5]);
    const int passes=std::atoi(argv[6]),zone=std::atoi(argv[7]);
    assert(arm=="stock" || arm=="stage251" || arm=="share253");
    assert(layout=="shared" || layout=="distinct" || layout=="mixed");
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
    m.setup();
    const int fma=calls256_mode();
    if ((fma!=1 && fma!=3) || (arm!="stock" && !m.pair248_ready.load())) return 77;
    assert(m.pair248_ready.load()==(arm!="stock") && bool(m.share253)==(arm=="share253"));
    m.down_size=td==16?66:50;
    m.g.lim=1.5f;
    Layer layer;
    layer.lay[2]=td;
    std::vector<std::unique_ptr<Bank256>> bank;
    for (int i=0;i<banks;++i) bank.push_back(std::make_unique<Bank256>(td,i,layout));
    const int slots=bank[0]->slots,inputs=bank[0]->inputs;
    m.c_xh.resize((kWin+slots+1)*E0);
    m.c_xhd.resize((slots+1)*F0);
    m.c_yd.resize((slots+1)*E0);
    Pool pool(workers-1);
    m.pools={&pool};
    auto invoke=[&](int i) {
        const auto& b=*bank[i];
        m.cpu_experts_iq(layer,b.data.x.data(),b.ents,b.data.stride,nullptr);
    };
    auto reset=[&]() {
        for (auto* a : {&m.c_xh,&m.c_xhd,&m.c_yd}) std::fill(a->begin(),a->end(),sentinel);
    };
    auto output=[&]() {
        auto check=[](const float* p,int n) {
            assert(std::all_of(p,p+n,[](float x){ return x!=sentinel && std::isfinite(x); }));
            assert(std::any_of(p,p+n,[](float x){ return x!=0.f; }));
        };
        auto unused=[](const float* p,int n) {
            assert(std::all_of(p,p+n,[](float x){return x==sentinel;}));
        };
        for (int i=0;i<kWin+slots+1;++i) {
            const int used=i<inputs?20*292:i>=kWin && i<kWin+slots?9*292:0;
            unused(m.c_xh.data()+i*E0+used/4,E0-used/4);
        }
        for (int i=0;i<slots;++i) {
            check(m.c_xhd.data()+i*F0,F0);
            check(m.c_yd.data()+i*E0,E0);
        }
        unused(m.c_xhd.data()+slots*F0,F0);
        unused(m.c_yd.data()+slots*E0,E0);
        for (auto* a : {&m.c_xh,&m.c_xhd,&m.c_yd}) emit(a->data(),a->size()*sizeof(float));
    };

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
