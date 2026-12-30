// Run real fetch bodies in a serialized scheduler. The atomic shims model
// publication order only. Hardware ordering and liveness require a GPU test.
#if DS4_TEST_NAP227 == 1
#include <array>
static std::array<unsigned,4> pauses{};
static unsigned delay = 1, wide = 0;
// Called only at an actual sleep site. Delay the polling lane by scheduler
// steps, with no assumed relationship to shader clocks.
#define PEER_PAUSE(channel, pending) do { \
    assert(blockIdx.x && !threadIdx.x && (pending)); \
    ++pauses[channel]; \
    wide += gridDim.x == 60; \
    for (unsigned idle = 0; idle < delay; ++idle) co_yield -1; \
} while (0)
#endif
#define __HIP_MEMORY_SCOPE_AGENT 4
[[maybe_unused]] static unsigned long long probes = 0;
#define __hip_atomic_store(ptr,value,order,scope) do { \
    static_assert(order == __ATOMIC_RELEASE && scope == 4); *(ptr) = (value); \
} while(0)
#define __hip_atomic_load(ptr,order,scope) ([](unsigned* p){ \
    static_assert(order == __ATOMIC_ACQUIRE && scope == 4); ++probes; return *p; \
}(ptr))
#include "maya_fetch_sim.hpp"
#include <limits>

static_assert(std::numeric_limits<unsigned>::digits == 32);
static_assert(kPullCnt == 49 && kPullFlags == (DS4_TEST_BANK228 ? 196 : DS4_TEST_FLAGS178 ? 98 : 50));

enum Result { correct, skipped, premature };
using Flags = std::array<unsigned,kPullFlags>;

template<bool Trial>
static Result transfer(Flags& flags, unsigned seq, int slot, bool failed, bool leader_first,
                       bool immediate = false) {
#if DS4_TEST_BANK228 == 1
    auto expected = flags;
    expected[0] = seq;
#endif
    constexpr size_t length = 512, stride = length*3;
    constexpr Mats mats{{0,length*16,length*32},{length*16,length*16,length*16}};
    const int k = slot < 6 ? 6 : kSlots;
    std::array<Addr,kSlots> plan{}, plan2{};
    std::array<Addr,kPullEnt> window{};
    std::vector<uint4> src(stride,blank), dst(kSlots*stride,blank);
    auto* out = dst.data()+slot*stride;
    for (auto& v : src) v.v[0] = 77; // An old staging buffer until each host read finishes.
    Pull p{};
    p.src[slot] = (Addr)src.data();
    std::fill_n(p.ent, kPullEnt, -1);
    p.ent[kPullEnt-1] = (signed char)slot;
    std::array<Block,2> blocks;
    for (unsigned x = 0; x < 2; ++x) {
        auto& b = blocks[x];
        b.blockIdx = {x};
        b.gridDim = {2};
        for (unsigned tid = 0; tid < b.blockDim.x; ++tid)
            b.tasks.push_back(b.launch<Trial>({tid},&p,seq,flags.data(),(uint8_t*)dst.data(),
                   stride*16,mats,1,k==6?plan.data():nullptr,k==6?plan2.data():nullptr,k,
                   k==6?nullptr:window.data(),k==6?0:kPullEnt));
    }
    bool early = false;
    for (int tick = 0; tick <= 48; ++tick) {
        if (tick == (immediate ? 0 : 1)) p.seq = seq;
        for (int r = 0; r < 3; ++r) if (tick == (immediate ? 0 : 10 + 7*r)) {
            if (failed) p.bad[slot] = 1;
            else for (unsigned j = 0; j < length; ++j)
                src[r*length+j] = {{100+j,seq,42,(unsigned)r}};
            p.ready[slot][r] = seq;
        }
        bool done = true;
        for (unsigned j = 0; j < 2; ++j) {
            done &= blocks[leader_first ? j : 1-j].advance();
            if (p.ready[slot][2] != seq) assert(p.done != seq);
        }
        for (int r = 0; r < 3; ++r) if (p.ready[slot][r] != seq) {
            const auto* region = out+r*length;
            assert(region[0].v[0] == blank.v[0]);
            early |= region[256].v[0] != blank.v[0];
        }
        if (done) break;
    }
    assert(seq && p.done == seq && flags[kPullCnt] == 0 && flags[0] == seq);
    const Addr target = failed ? 0 : (Addr)out;
    if (k == 6) assert(plan[slot] == target && plan2[slot] == target);
    else assert(window.back() == target);
    unsigned missing = 0, stale = 0;
    for (int r = 0; r < 3; ++r) {
        for (size_t j = 0; j < length; ++j) {
            const auto& got = out[r*length+j];
            const auto& want = failed ? blank : src[r*length+j];
            if (!std::memcmp(&got,&want,16)) continue;
            // Only the peer half can be lost. Block zero always waits for the host.
            assert(j >= 256);
            if (got.v[0] == 77) ++stale;
            else { assert(!failed && !std::memcmp(&got,&blank,16)); ++missing; }
        }
        int f = 1+3*slot+r;
        if constexpr (Trial && DS4_TEST_FLAGS178) {
#if DS4_TEST_BANK228 == 1
            // Reconstruct the full generation from the cell number and its value.
            constexpr unsigned span = 1u << 30;
            const auto idx = f + kPullCnt * (seq / span);
            expected[idx] = (failed ? 3u : 1u)*span + seq%span;
#else
            assert(flags[f+(failed ? kPullCnt : 0)] == seq);
            assert(flags[f+(failed ? 0 : kPullCnt)] != seq);
#endif
        } else {
            assert(flags[f] == (failed ? ~seq : seq));
        }
    }
#if DS4_TEST_BANK228 == 1
    if constexpr (Trial) assert(flags == expected);
#endif
    assert((stale != 0) == early && !(stale && missing));
    assert(!stale || stale == 768);
    assert(!missing || missing == 768);
    return early ? premature : missing ? skipped : correct;
}

template<bool Trial>
static auto boundary() {
    std::array<unsigned,3> counts{};
    for (unsigned next : {1u,2u,0x7fffffffu,0x80000000u,0x80000001u,0x8000003fu,0xfffffffeu,0xffffffffu})
        for (bool collide : {false,true})
            for (int slot : {0,5,6,15})
                for (bool leader_first : {false,true})
                    for (bool was_bad : {false,true})
                        for (bool fail : {false,true}) {
                            unsigned old = collide ? ~next : next-1;
                            if (old >= next || (!old && was_bad) || (!collide && old == ~next)) continue;
                            Flags flags{};
                            if (old) assert(transfer<Trial>(flags,old,slot,was_bad,!leader_first) == correct);
                            Result result = transfer<Trial>(flags,next,slot,fail,leader_first);
                            const bool alias = collide && !(Trial && DS4_TEST_FLAGS178);
                            assert(result == (!alias ? correct : was_bad ? premature : fail ? correct : skipped));
                            ++counts[result];
                        }
    return counts;
}

#if MAYA_CHECK_BANKS == 1
// Reuse every slot through all four banks, including equal low bits, the first
// generation in a bank and the last usable nonzero mailbox sequence.
static void check_banks() {
    for (bool failed : {false,true}) {
        probes = 0;
        Flags flags{};
        for (int i = 0; i < kSlots; ++i)
            assert(transfer<true>(flags,i+1,i,failed,true,true) == correct);
        assert(probes == 48u*(1u+(failed && !DS4_TEST_BANK228)));
        std::printf("%s,%u,%llu\n",failed ? "failed" : "ready",unsigned(kSlots),probes);
    }
    unsigned cases = 0;
    probes = 0;
    constexpr unsigned span = 1u << 30;
    for (int i = 0; i < kSlots; ++i) for (bool leader_first : {true,false})
        for (unsigned pattern = 0; pattern < 4; ++pattern) {
            Flags flags{};
            unsigned step = 0;
            for (unsigned bank = 0; bank < 4; ++bank)
                for (unsigned low : {0u,1u,span-2,span-1}) {
                    unsigned seq = bank*span+low;
                    if (!seq) continue;
                    const bool failed = (pattern >> (step++ % 2)) & 1;
                    assert(transfer<true>(flags,seq,i,failed,leader_first) == correct);
                    ++cases;
                }
        }
    assert(cases == 1920 && probes == (DS4_TEST_BANK228 ? 42240u : 81600u));
    std::printf("delayed,%u,%llu\n",cases,probes);
    auto counts = boundary<true>();
    assert(counts[correct] == 352 && !counts[skipped] && !counts[premature]);
    probes = 0;
    auto normal = exercise<true>(1);
    assert(probes == (DS4_TEST_BANK228 ? 5200u : 8612u));
    assert(normal.cases == 129 && !normal.early && normal.barriers == 4176 &&
           normal.bytes == 127426560 && normal.failed == 29);
    std::printf("mixed,%u,%llu\n",normal.cases,probes);
}
#endif

int main() {
#if MAYA_CHECK_BANKS == 1
    check_banks();
#elif DS4_TEST_NAP227 == 1
    for (unsigned steps : {1u,3u,7u}) {
        delay = steps;
        pauses.fill(0);
        wide = 0;
        Flags flags{};
        for (int slot : {0,5,6,15}) for (bool failed : {false,true})
            assert(transfer<true>(flags,1+2*slot+failed,slot,failed,true,true) == correct);
        for (auto count : pauses) assert(!count);
        auto counts = boundary<true>();
        assert(counts[correct] && !counts[skipped] && !counts[premature]);
        auto normal = exercise<true>(1);
        assert(normal.cases == 129 && !normal.early && normal.barriers == 4176 &&
               normal.bytes == 127426560 && normal.failed == 29);
        for (auto count : pauses) assert(count);
        assert(wide >= 59);
        std::printf("PASS  delay %u, 8 immediate, %u boundary, %u ordinary, peer pauses %u/%u/%u/%u\n",
                    steps,counts[correct],normal.cases,pauses[0],pauses[1],pauses[2],pauses[3]);
    }
#else
    auto base = boundary<false>(), trial = boundary<true>();
    assert(base[skipped] && base[premature]);
    if (DS4_TEST_FLAGS178)
        assert(trial[correct] == base[correct]+base[skipped]+base[premature] &&
               !trial[skipped] && !trial[premature]);
    else assert(trial == base);
    auto normal = exercise<true>(1);
    assert(normal.cases == 129 && !normal.early && normal.barriers == 4176);
    std::printf("PASS  flags178=%d  correct/skipped/early  %u/%u/%u -> %u/%u/%u, plus %u ordinary schedules\n",
                DS4_TEST_FLAGS178,base[0],base[1],base[2],trial[0],trial[1],trial[2],normal.cases);
#endif
}
