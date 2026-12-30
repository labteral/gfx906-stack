// Untimed CPU check. The Python harness compares every byte across fresh processes.
#include "paired.inc"
#include "host.inc"  // opens maya::ds4

constexpr int kPicks=8;
struct Reader : Host {
    bool ln_one=false,one_auto=false;
    struct { bool gguf=false; } pk;
#define MAYA_USE_HIP 1
#include "path.inc"
#undef MAYA_USE_HIP
    bool cache123=true,store=false,copy_mode=true,ln_win=true,ln_zc=true,ln_land=true;
    std::vector<int> rank131{1},ln_dev{0};
    std::vector<Layer> L=std::vector<Layer>(40);
#include "setup.inc"
#include "call.inc"
};
static_assert(sizeof(Reader::Shared253)==423936);

void guards() {
    gg::IqCpu f{};
    std::string err;
    assert(gg::iq_cpu_fmt(19,19,E0,F0,f,err) && gg::shape253(f));
    auto bad=f; --bad.gu_row; assert(!gg::shape253(bad));
    bad=f; --bad.d_row; assert(!gg::shape253(bad));
    bad=f; --bad.d_act; assert(!gg::shape253(bad));
    bad=f; --bad.gu_blk_bytes; assert(!gg::shape253(bad));
    bad=f; --bad.d_blk; assert(!gg::shape253(bad));
    bad=f; --bad.n_embd; assert(!gg::shape253(bad));
    bad=f; --bad.n_ff; assert(!gg::shape253(bad));
    assert(gg::iq_cpu_fmt(19,16,E0,F0,f,err) && gg::shape253(f));
    bad=f; bad.td=22; assert(!gg::shape253(bad));
    bad=f; bad.tg=16; assert(!gg::shape253(bad));
}

int check(int mode,bool share) {
    guards();
    Reader m;
    original::g_iq1_fma=mode;
    m.one_gpu_path();
    assert(!m.ln_one && !m.one_auto && gg::ready248());
    m.setup();
    assert(m.pair248_ready.load() && bool(m.share253)==share);
    std::vector<block_iq1_s> w(46080*3+80);
    std::vector<block_q8_K> y(40);
    fill({"xs",2,20,0,2304,0},w,y);
    constexpr int stride=E0+17;
    std::vector<float> x((kWin+1)*stride);
    std::mt19937 rng(253);
    int cases=0,total=0;
    for (int workers : {1,15}) {
        Pool primary(workers-1);
        m.pools={&primary};
        auto test=[&](std::initializer_list<std::initializer_list<int>> groups,
                      int td=19,bool mtp=false,bool last=false) {
            Layer layer;
            layer.mtp=mtp;
            layer.lay[2]=td;
            std::vector<LaneEnt> ents(groups.size());
            std::vector<int> order;
            int slots=0,singles=0,j=0;
            bool need[kWin]{},live[kWin]{};
            for (auto ts : groups) {
                auto& en=ents[j];
                en.e=j;
                en.slot0=last?kSlots-1:slots;
                en.n=int(ts.size());
                for (int r=0;r<3;++r)
                    en.src[r]=reinterpret_cast<const uint8_t*>(w.data()+46080*r+17*j);
                int i=0;
                for (int t : ts) {
                    en.tok[i++]=t;
                    live[t]=true;
                    if (en.n==1 && !mtp) { ++singles; need[t]=true; }
                }
                slots=en.slot0+en.n;
                order.push_back(int(groups.size())-1-j);
                ++j;
            }
            assert(slots<=kSlots);
            for (float& v : x) v=(int(rng()>>16)-32768)/8192.f;
            m.down_size=td==16?66:50;
            m.g.lim=cases%2?1.5f:0.f;
            m.c_xh.assign((kWin+slots+1)*E0,sentinel);
            m.c_xhd.assign((slots+1)*F0,sentinel);
            m.c_yd.assign((slots+1)*E0,sentinel);
            const int prior=gg::pair248::reordered.load();
            const int blocks=quant_blocks.load();
            const int jobs=m.jobs;
            m.cpu_experts_iq(layer,x.data(),ents,stride,cases%2?order.data():nullptr);
            int down=td==19?9:0;
            int expected=share?20*std::count(need,need+kWin,true)+down*singles:
                               (36*40+80*down)*singles;
            assert(gg::pair248::reordered.load()-prior==expected);
            total+=expected;
            const int active=last?1:slots;
            int quantized=quant_blocks.load()-blocks;
            assert(quantized==std::count(live,live+kWin,true)*20+active*9);
            const int counts[]={m.jobs-jobs,quantized};
            assert(std::fwrite(counts,sizeof(counts),1,stdout)==1);
            for (const auto* v : {&m.c_xh,&m.c_xhd,&m.c_yd})
                assert(std::fwrite(v->data(),sizeof(float),v->size(),stdout)==v->size());
            for (int i=0;i<=(int)slots;++i) {
                bool written=i<slots && (!last || i==kSlots-1);
                for (int r=0;r<E0;++r) {
                    float val=m.c_yd[i*E0+r];
                    assert(std::isfinite(val) && (val!=sentinel)==written);
                }
            }
            ++cases;
        };
        test({{15}});
        test({{15},{15}});
        test({{3},{15}});
        test({{3},{15,3},{15}});
        test({{15},{15}},16);
        test({{3,15}});
        test({{3}},19,true);
        test({{15}},19,false,true);
    }
    assert(std::fflush(stdout)==0 && gg::originals>0);
    std::fprintf(stderr,"%d cases, %d permutations\n",cases,total);
    return 0;
}
} // namespace maya::ds4

int main(int argc,char** argv) {
#ifndef MAYA_EMULATE
    if (!supported()) return 77;
#endif
    assert(argc==3);
    return maya::ds4::check(std::atoi(argv[1]),std::string_view(argv[2])=="trial");
}
