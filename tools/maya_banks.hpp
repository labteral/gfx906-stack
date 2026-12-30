// Shared synthetic weights and guarded CPU scratch snapshots. Include inside the fixture namespace.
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

template<class Engine, class Sink>
static void snapshot256(Engine& m,int inputs,int slots,Sink emit) {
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
}
