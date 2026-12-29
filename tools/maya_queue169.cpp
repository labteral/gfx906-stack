// CPU only. The runner supplies the unmodified public pool and both IQ methods.
#include <array>
#include "host.inc"
#ifdef NDEBUG
#error Assertions required
#endif
constexpr auto relaxed = std::memory_order_relaxed;
constexpr int G = F0 / 64, D = E0 / 64;
struct Audit {
    const float *buf, *hd, *out;
    int slots, first[kSlots]{}, width[kSlots]{};
    // Relaxed counters are observations, never a substitute for the engine's publication.
    std::atomic<int> gu[kSlots * G]{}, h[kSlots]{}, dy[kSlots * D]{}, qnext[kSlots]{};
    Audit(const Host& m, const std::vector<LaneEnt>& ents, int n) :
        buf(m.c_xh.data()), hd(m.c_xhd.data()), out(m.c_yd.data()), slots(n) {
        for (const auto& e : ents) {
            width[e.slot0] = e.n;
            for (int i = 0; i < e.n; ++i) first[e.slot0+i] = e.slot0;
        }
    }
    void check() const {
        for (int i = 0; i < slots; ++i) {
            assert(h[i].load(relaxed) == 1);
            for (int j = 0; j < G; ++j) assert(gu[i*G+j].load(relaxed) == 1);
            for (int j = 0; j < D; ++j) assert(dy[i*D+j].load(relaxed) == 1);
        }
    }
};
static Audit* audit;
namespace gguf {
void iq_cpu_gate_up(const IqCpu& f, const uint8_t* g, const uint8_t* u, const void* const* a,
                    int nt, float* const* h, int r0, int r1, float limit) {
    synthetic_gate_up(f,g,u,a,nt,h,r0,r1,limit);
    if (!audit) return;
    assert(r0 >= 0 && r0 % 64 == 0 && r1 == r0+64 && r1 <= F0);
    for (int t = 0; t < nt; ++t) {
        int s = int((h[t]-audit->hd)/F0);
        assert(s >= 0 && s < audit->slots && h[t] == audit->hd + s*F0);
        assert(audit->first[s] == s-t && audit->width[s-t] == nt);
        assert(audit->gu[s*G+r0/64].fetch_add(1,relaxed) == 0);
    }
}
void iq_cpu_quant(int act, const float* x, int n, void* dst) {
    int s = -1;
    if (audit) {
        auto off = static_cast<uint8_t*>(dst) - reinterpret_cast<const uint8_t*>(audit->buf);
        assert(off >= 0);
        if (off >= kWin*E0*4) {
            s = int(off/(E0*4)) - kWin;
            assert(s >= 0 && s < audit->slots && off % (E0*4) == 0);
            assert(n == F0 && x == audit->hd + s*F0);
            int base = audit->first[s];
            assert(audit->qnext[base].fetch_add(1,relaxed) == s-base);
            for (int j = 0; j < G; ++j) assert(audit->gu[s*G+j].load(relaxed) == 1);
        }
    }
    synthetic_quant(act,x,n,dst);
    if (s >= 0) assert(audit->h[s].fetch_add(1,relaxed) == 0);
}
void iq_cpu_down(const IqCpu& f, const uint8_t* d, const void* const* a, int nt, float* const* y, int r0, int r1) {
    if (audit) {
        assert(r0 >= 0 && r0 % 64 == 0 && r1 == r0+64 && r1 <= E0);
        for (int t = 0; t < nt; ++t) {
            int s = int((y[t]-audit->out)/E0);
            assert(s >= 0 && s < audit->slots && y[t] == audit->out + s*E0);
            assert(audit->first[s] == s-t && audit->width[s-t] == nt);
            assert(a[t] == audit->buf + (kWin+s)*E0 && audit->h[s].load(relaxed) == 1);
            assert(audit->dy[s*D+r0/64].fetch_add(1,relaxed) == 0);
        }
    }
    synthetic_down(f,d,a,nt,y,r0,r1);
}
} // namespace gguf

static thread_local const std::function<void()>* wait_observer;
static thread_local bool seen_all_producers;
struct Observed : Host {
    int ne = 0, held = -1, before_release = -1, xq = 0;
    bool collide = false, using_queue = false;
    void run_nodes(int n, const std::function<void(int)>* f) {
        if (held < 0 && !collide) return Host::run_nodes(n,f);
        assert(NH == 1 && pools[0]->size() == 15);
        const int down = xq + ne*G + (using_queue ? 0 : ne);
        assert(n == down + ne*D);
        std::atomic<int> producers{0}, finished{0}, blocked{0};
        std::mutex mu;
        std::condition_variable cv;
        bool open = false;
        int arrived = 0;
        // The same release rule applies to both schedules. Hold one GU callback until
        // all 14 peers actually wait on dependencies. A separate hidden-quant ticket
        // for the held entry, if present, must also be blocked.
        const int possible = down - 1 - int(down > xq + ne*G);
        std::function<void()> observe = [&] {
            if (producers.load() != possible) return;
            // A wait sampled just before the last publication might be stale. After
            // acquiring the producer completions, insist on another failed load.
            if (!seen_all_producers) { seen_all_producers = true; return; }
            wait_observer = nullptr;
            std::unique_lock<std::mutex> lk(mu);
            if (++blocked == pools[0]->size()-1) {
                before_release = finished.load();
                open = true;
                cv.notify_all();
            } else cv.wait(lk,[&]{return open;});
        };
        std::function<void(int)> wrapper = [&](int j) {
            if (collide && j >= xq && j < xq + ne*G) {
                // Hold each last band until all other bands have returned. Several entries
                // can publish together. This does not rely on the relative speed of threads.
                const bool last = (j-xq)%G == G-1;
                if (!last) f[0](j);
                std::unique_lock<std::mutex> lk(mu);
                if (++arrived == ne*G) cv.notify_all();
                if (last) {
                    cv.wait(lk,[&]{return arrived == ne*G;});
                    lk.unlock();
                    f[0](j);
                }
                return;
            }
            if (held >= 0 && j == xq + (held+1)*G - 1) {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk,[&]{return open;});
            }
            if (held >= 0) {
                seen_all_producers = false;
                wait_observer = &observe;
            }
            f[0](j);
            wait_observer = nullptr;
            if (j >= down) ++finished;
            else ++producers;
        };
        Host::run_nodes(n,&wrapper);
        assert(finished == ne*D);
        if (held >= 0) {
            assert(blocked == 14);
            assert(before_release == (using_queue ? ne-1 : held)*D);
        }
    }
};
struct Original : Observed {
#include "original.inc"
};
struct Variant : Observed {
#include "variant.inc"
};
#undef cpu_relax
void observing_relax() {
    if (wait_observer) (*wait_observer)();
    cpu_relax();
}
struct Trials {
    static constexpr int stride = E0 + 29;
    std::vector<uint8_t> weights = std::vector<uint8_t>(4*1024*1024);
    std::vector<float> x = std::vector<float>(kWin*stride);
    int cases = 0, entries = 0, slots_tested = 0, saved = 0;
    Trials() {
        uint32_t v = 169;
        auto next = [&](){ return v = v*1664525u+1013904223u; };
        for (auto& w : weights) w = next() >> 24;
        for (auto& t : x) t = (int(next()>>16) - 32768)/4096.f;
    }
    void test(Pool& pool, int ne, int seed, bool eligible, int hold = -1,
              bool collide = false, const std::string& guard = "") {
        Original a;
        Variant b;
        Layer l;
        const bool flowcheck = std::getenv("DS4_CPU_FLOW_CHECK");
        const bool observe = (eligible && !flowcheck);
        l.lay[2] = seed%2 ? 19 : 16;
        if (guard == "type") l.lay[2] = 22;
        std::vector<LaneEnt> ents(ne);
        std::vector<int> order(ne);
        bool seen[kWin]{};
        int slots = 0, nq = 0;
        for (int j = 0; j < ne; ++j) {
            auto& e = ents[j];
            e.e = (13*j + seed)%384;
            e.slot0 = slots;
            // Width-one singleton groups, skewed groups, and the full 128-slot bound.
            e.n = (seed%4 == 0 || ne>16) ? 1 : (1 + (seed+j*5)%8);
            for (int t = 0; t < e.n; ++t) {
                int row = seed%4 == 0 && ne<=6 ? 0 : (seed + j*7 + t)%kWin;
                e.tok[t] = row;
                if (!seen[row]) ++nq;
                seen[row] = true;
            }
            for (int r = 0; r < 3; ++r) e.src[r] = weights.data()+1+e.e*53+8293*r;
            slots += e.n;
            order[j] = (ne-j-1+seed)%ne;
        }
        assert(slots <= kSlots);
        struct Counts { int gu, q, blocks, down; };
        auto run = [&](auto& m, bool trial) {
            m.pools = {&pool};
            if (guard == "multiple") m.o.seqs = 2;
            if (guard == "devices") m.devs.push_back(1);
            if (guard == "trunk") --m.g.nl;
            if (guard == "mtp") ++m.g.n_mtp;
            m.ne = ne;
            m.using_queue = eligible && trial;
            m.held = hold;
            m.collide = collide && trial;
            m.xq = std::getenv("DS4_LANE_XQ") ? nq : 0;
            m.down_size = l.lay[2] == 16 ? 66 : 50;
            m.g.lim = seed%3 ? 1.75f : 0.f;
            m.c_xh.assign((kWin+slots+1)*E0,sentinel);
            m.c_xhd.assign((slots+1)*F0,sentinel);
            m.c_yd.assign((slots+1)*E0,sentinel);
            Audit record(m,ents,slots);
            audit = observe ? &record : nullptr;
            gate_calls = quant_calls = quant_blocks = down_calls = 0;
            m.cpu_experts_iq(l,x.data(),ents,stride,(seed%3 == 1) ? order.data() : nullptr);
            audit = nullptr;
            if (observe) {
                record.check();
                assert(gate_calls == ne*G && down_calls == ne*D);
                assert(quant_blocks == nq*(E0/256) + slots*(F0/256));
                assert(m.jobs == m.xq + ne*(G+D+!m.using_queue));
            }
            assert(std::find(m.c_yd.begin(),m.c_yd.end(),sentinel) == m.c_yd.begin()+slots*E0);
            assert(std::all_of(m.c_yd.end()-E0,m.c_yd.end(),[](float v){return v==sentinel;}));
            return Counts{gate_calls.load(),quant_calls.load(),quant_blocks.load(),down_calls.load()};
        };
        auto left = run(a,false);
        auto right = run(b,true);
        auto same = [](const auto& p, const auto& q) {
            return p.size()==q.size() && std::memcmp(p.data(),q.data(),p.size()*sizeof(float)) == 0;
        };
        assert(same(a.c_xh,b.c_xh) && same(a.c_xhd,b.c_xhd) && same(a.c_yd,b.c_yd));
        assert(left.gu==right.gu && left.q==right.q && left.blocks==right.blocks && left.down==right.down);
        assert(a.jobs-b.jobs == (eligible ? ne : 0));
        if (hold >= 0)
            std::printf("entries=%d held_index=%d completed_down_before_release=%d/%d\n",
                        ne,hold,a.before_release,b.before_release);
        ++cases;
        entries += ne;
        slots_tested += slots;
        saved += a.jobs-b.jobs;
    }
};
} // namespace maya::ds4

int main(int argc, char** argv) {
    using namespace maya::ds4;
    assert(argc == 2);
    Trials fixture;
    Pool team(14);
    const std::string mode(argv[1]);
    if (mode == "held") {
        fixture.test(team,2,4,true,0);
        fixture.test(team,3,7,true,0);
        fixture.test(team,6,8,true,0);
        fixture.test(team,6,11,true,2);
        fixture.test(team,6,12,true,5);
    } else if (mode == "stress") {
        for (int i = 1; i <= 16; ++i) {
            fixture.test(team,2 + i%5,i,true,-1,true);
            fixture.test(team,2 + (3*i)%11,i+1,true);
        }
        fixture.test(team,14,23,true,-1,true);
        fixture.test(team,36,32,true);
        fixture.test(team,128,29,true);
    } else if (mode == "flow_check") {
        fixture.test(team,3,13,true);
        fixture.test(team,6,14,true);
    } else if (mode == "fallback") {
        fixture.test(team,5,8,false);
    } else if (mode == "guards") {
        fixture.test(team,1,1,false);
        for (auto guard : {"type", "multiple", "devices", "trunk", "mtp"})
            fixture.test(team,4,1,false,-1,false,guard);
        Pool smaller(13);
        fixture.test(smaller,4,7,false);
    } else std::abort();
    std::printf("cases=%d entries=%d slots=%d tickets_removed=%d\n",
                fixture.cases,fixture.entries,fixture.slots_tested,fixture.saved);
}
