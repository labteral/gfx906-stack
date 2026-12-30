// Compare automatic, v1 and paired IQ2_XXS within one CPU process.
#include <memory>
#include <string_view>
#define MAYA_REAL_IQ
#include "maya_cpu_offline.cpp"
#ifdef NDEBUG
#error "CPU lane comparisons require assertions."
#endif

extern "C" bool setup264(int,bool);
extern "C" int selected264(int);
extern "C" void switch264(int,bool);
extern "C" int count264(bool);

namespace maya::ds4 {
#include "weights264.inc"
#include "maya_banks.hpp"

static int run264(char** argv) {
    const std::string_view layout=argv[1];
    const int workers=std::atoi(argv[2]),banks=std::atoi(argv[3]),width=std::atoi(argv[4]);
    const int control=std::atoi(argv[5]),trial=std::atoi(argv[6]);
    const int passes=std::atoi(argv[7]),zone=std::atoi(argv[8]);
    assert(layout=="shared" || layout=="distinct" || layout=="mixed");
    assert(workers>=1 && workers<=64 && (banks==1 || banks==4) && (width==4096 || width==2304));
    assert(0<=control && control<trial && trial<=2);
    assert((!passes || passes==64 || passes==256) && zone>=-1 && zone<256 && (passes || zone==-1));
#if !defined(__linux__) || !defined(__x86_64__)
    assert(!passes);
#endif
    const int iq1=std::atoi(argv[9]);
    assert(iq1==0 || iq1==1);
    const bool native=setup264(width,iq1);
    if (!native && passes) return 77;
    Original m;
    m.down_size=66;
    m.g.lim=1.5f;
    Layer layer;
    layer.lay[2]=16;
    std::vector<std::unique_ptr<Bank256>> bank;
    for (int i=0;i<banks;++i) bank.push_back(std::make_unique<Bank256>(16,i,layout));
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
    auto snapshot=[&]() {
        std::vector<uint8_t> data;
        snapshot256(m,inputs,slots,[&](const float* p,size_t bytes) {
            const auto* start=reinterpret_cast<const uint8_t*>(p);
            data.insert(data.end(),start,start+bytes);
        });
        return data;
    };
    std::vector<std::vector<uint8_t>> ref;
    const int gate=selected264(19),down=selected264(16);
    auto unchanged=[&] { assert(selected264(19)==gate && selected264(16)==down); };
    std::fprintf(stderr,"auto264 layout=%s workers=%d banks=%d width=%d iq1rows=%d gate=%d down=%d\n",
                 argv[1],workers,banks,width,iq1,gate,down);
    for (int arm : {0,1,2}) {
        switch264(arm,true);
        const int jobs=m.jobs;
        for (int i=0;i<banks;++i) {
            for (auto* a : {&m.c_xh,&m.c_xhd,&m.c_yd}) std::fill(a->begin(),a->end(),sentinel);
            invoke(i);
            auto data=snapshot();
            if (arm==0) ref.push_back(std::move(data));
            else assert(data==ref[i]);
        }
        unchanged();
        std::fprintf(stderr,"auto264 dry=%d jobs=%d chosen=%d original=%d\n",
                     arm,m.jobs-jobs,count264(false),count264(true));
    }
    for (auto& data : ref) assert(std::fwrite(data.data(),1,data.size(),stdout)==data.size());
    assert(std::fflush(stdout)==0);

    // Rewarm after each check. No validation, I/O or package reads inside the clock.
    const int calls=passes?passes:banks;
    for (int i=0;i<(passes?9:1);++i) {
        for (int arm : {control,trial,control}) {
            switch264(arm,false);
            for (int j=0;j<banks;++j) invoke(j);
            const int jobs=m.jobs;
            long long ns=0,uj=0;
            if (passes) {
                using Clock=std::chrono::steady_clock;
                const auto initial=energy256(zone);
                const auto start=Clock::now();
                for (int j=0;j<calls;++j) invoke(j & (banks-1));
                const auto end=Clock::now();
                uj=energy256(zone)-initial;
                ns=std::chrono::duration_cast<std::chrono::nanoseconds>(end-start).count();
                assert(ns>0 && (zone<0 || uj>0));
            } else {
                for (int j=0;j<banks;++j) invoke(j);
            }
            assert(count264(false)==0 && count264(true)==0 && snapshot()==ref.back());
            unchanged();
            std::fprintf(stderr,"auto264 bracket=%d arm=%d calls=%d jobs=%d ns=%lld uj=%lld\n",
                         i,arm,calls,m.jobs-jobs,ns,uj);
        }
    }
    return 0;
}
} // namespace maya::ds4
int main(int argc,char** argv) {
    assert(argc==10);
    return maya::ds4::run264(argv);
}
