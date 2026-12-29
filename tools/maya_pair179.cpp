// Compare the two real CPU schedulers on generated, resident expert weights.
// The native build links Maya IQ and GGML. Only the synthetic build traces jobs.
#include <array>
#include "host.inc"
#ifdef NDEBUG
#error "Assertions required"
#endif

struct Checked : Host {
    int entries = 0, held = -1;
    bool paired = false, observe = false;
#ifndef MAYA_REAL_IQ
    static inline thread_local int start, calls, expected;
    std::array<std::atomic<int>,kSlots*80> bands{};
    void check_band(int j) {
        if (!observe) return;
        assert(j == start + calls && ++calls <= expected);
        assert(j >= 0 && j < entries*80 && bands[j].fetch_add(1,std::memory_order_relaxed) == 0);
    }
    void run_nodes(int n, const std::function<void(int)>* f) {
        if (!observe) return Host::run_nodes(n,f);
        const int half = paired ? 40*(entries-1) : 0;
        const int down = n-80*entries+half;
        const int input = down-37*entries;
        assert(NH == 1 && input >= 0 && input <= kWin);
        std::atomic<int> producers{0};
        std::function<void(int)> wrapper = [&](int j) {
            const int z = j-down;
            expected = z < 0 ? 0 : z < half ? 2 : 1;
            start = z < half ? 2*z : z+half;
            calls = 0;
            if (held >= 0 && j == input + 36*held) {
                // Three other gate bands must complete before this one starts.
                const int target = 36*held + 3;
                while (producers.load() < target) std::this_thread::yield();
            }
            f[0](j);
            if (j >= input && j < input+36*entries) ++producers;
            assert(calls == expected);
        };
        Host::run_nodes(n,&wrapper);
        for (int i = 0; i < entries*80; ++i) assert(bands[i].load() == 1);
    }
#endif
};
struct Left : Checked {
#include "original.inc"
};
struct Right : Checked {
#include "variant.inc"
};

struct Sample {
    static constexpr int stride = E0+16;
    std::vector<uint8_t> matrices[8][3];
    std::vector<float> x = std::vector<float>(kWin*stride);
    unsigned seed = 11371439;
    unsigned next() { return seed = seed * 1664525u + 1013904223u; }
    int td, cases=0, used=0, values=0, removed=0;
    explicit Sample(int down) : td(down) {
        for (auto& f : x) f = (int(next()>>16)-32768) / 32768.f;
        for (auto& matrix : matrices)
            for (int r = 0; r < 3; ++r) {
                auto& w = matrix[r];
                size_t block = r == 2 && td == 16 ? 66 : 50;
                w.resize(size_t(E0)*F0/256*block);
                for (auto& v : w) v = next() >> 24;
                for (size_t j=0; j<w.size(); j+=block) {
                    const uint16_t scale = 0x1400u + (next()>>21);
                    std::memcpy(&w[j],&scale,2);
                }
            }
    }

    void test(Pool& pool,int ne,bool enabled,const std::string& guard="",int hold=-1) {
        Layer l;
        l.ram.assign(384,-1);
        l.lay[2] = td;
        if (guard == "mtp") l.il = 40;
        std::vector<LaneEnt> ents(ne);
        int order[kSlots]{}, slots = 0;
        for (int j = 0; j < ne; ++j) {
            auto& e = ents[j];
            e.e = 2*j+1;
            if (guard == "repeat" && j == 4) e.e = ents[3].e;
            if (guard == "reverse") e.e = 383-j;
            e.slot0 = slots;
            e.n = 1 + int(guard == "mixed" && j == 1);
            for (int i = 0; i < e.n; ++i) e.tok[i] = (j/6+2*i)%kWin;
            l.ram[e.e] = j;
            order[j] = ne-1-j;
            if (j == 0 && (guard == "external" || guard == "missing")) {
                if (guard == "missing") l.ram[e.e] = -1;
                for (int r=0; r<3; ++r) e.src[r] = matrices[0][r].data();
            }
            slots += e.n;
        }
        Left a;
        Right b;
        const bool active = enabled && guard.empty() && ne >= 7 && pool.size() == 15;
        auto execute = [&](auto& m, bool paired) {
            m.entries = ne;
            m.paired = paired;
            m.held = hold;
            m.observe = enabled && guard.empty() && !std::getenv("DS4_CPU_FLOW_CHECK");
            m.pools = {&pool};
            m.g.lim = 1.5f;
            m.down_size = td == 16 ? 66 : 50;
            m.copy_mode = guard != "uncopied";
            m.store = guard == "store";
            if (guard == "concurrent") m.o.seqs = 2;
            if (guard == "second_card") m.devs.push_back(1);
            if (guard == "geometry") ++m.g.nl;
            for (int j=0; j<ne; ++j)
                for (int r=0; r<3; ++r) m.resident[ents[j].e][r] = matrices[j%8][r].data();
            m.c_xh.assign((kWin+slots+1)*E0,sentinel);
            m.c_xhd.assign((slots+1)*F0,sentinel);
            m.c_yd.assign((slots+1)*E0,sentinel);
            m.cpu_experts_iq(l,x.data(),ents,stride,guard=="ahead"?order:nullptr);
        };
        execute(a,false);
        execute(b,active);
        assert(same(a.c_xh,b.c_xh) && same(a.c_xhd,b.c_xhd) && same(a.c_yd,b.c_yd));
        assert(a.jobs-b.jobs == (active ? 40*(ne-1) : 0));
        auto end = b.c_yd.begin()+slots*E0;
        assert(std::all_of(b.c_yd.begin(),end,[](float v){return std::isfinite(v) && v != sentinel;}));
        assert(std::all_of(end,b.c_yd.end(),[](float v){return v == sentinel;}));
        ++cases;
        used += active;
        values += slots*E0;
        removed += a.jobs-b.jobs;
    }
};
} // namespace maya::ds4

int main(int argc, char** argv) {
    using namespace maya::ds4;
    assert(argc==2);
    const std::string mode(argv[1]);
    for (int td : {19,16}) {
        Sample sample(td);
        Pool team(14);
        if (mode == "active") {
            for (int n : {6,7,8,15,16}) sample.test(team,n,true);
#ifndef MAYA_REAL_IQ
            for (int n : {31,96,128}) sample.test(team,n,true);
            for (int held : {0,3,6}) sample.test(team,7,true,"",held);
#endif
        } else if (mode == "guards") {
            for (auto reason : {"mtp","repeat","reverse","mixed","external","missing","uncopied","store",
                                "concurrent","second_card","geometry","ahead"})
                sample.test(team,7,true,reason);
            Pool smaller(3);
            sample.test(smaller,7,true);
        } else {
            assert(mode == "control");
            sample.test(team,7,false);
        }
        std::printf("%d,%d,%d,%d,%d\n",td,sample.cases,sample.used,sample.values,sample.removed);
    }
}
