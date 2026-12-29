// Run the actual HIP fetch body with polled flags, ordered queues and synthetic weights.
#define DS4_TEST_SPLIT193 1
#include "maya_fetch_sim.hpp"
using cudaStream_t = int*;
static int main_stream, side_stream, drains, device_drains;
static bool fail_stream;
constexpr int cudaSuccess = 0;
static int cudaStreamSynchronize(int* s) {
    assert(s == (drains%2 ? &main_stream : &side_stream));
    ++drains;
    return fail_stream ? 1 : 0;
}
static int cudaDeviceSynchronize() { ++device_drains; return cudaSuccess; }

struct Host {
    struct Layer { int k_exp = 6, n_exp = 384, nm = 1; bool mtp = false, helper_tab = false; };
    struct LaneDev {
        bool direct = false, integrated = false;
        int blocks = 60, slots = 16;
        cudaStream_t cs = &side_stream;
        bool vram = true, dflag = true;
    };
    struct Class { bool fixed193 = false; };
    std::array<Class,1> ln_cls{};
    struct { int seqs = 1; } o;
    struct { int nl = 40, n_mtp = 3; } g;
    struct { int n = 0; unsigned seq = 1; } ln_job;
    bool cache123 = true, store = false, graphs_on = false, ln_zc = true, ln_zc_all_live = false;
    bool ln_zc_nowait = false, ln_pool = true;
    std::vector<int> rank131{1};
    std::atomic<bool> ln_no_done{false};
    int ln_readers = 1, drained = 0, ln_win_max = 16;
    void lane_wait() { ++drained; ln_job.n = 0; }
#include "launch.inc"
};

static void guards(bool on) {
    Host h;
    h.start();
    Host::Layer l;
    Host::LaneDev d;
    auto mode = [&](int lc = 0, bool ordinary = true, int width = 4, unsigned seq = 1, int stream = 1) {
        return h.use193(l,d,lc,width,seq,stream == 1 ? &main_stream : stream == 2 ? d.cs : nullptr,ordinary);
    };
    assert(h.armed193 == on && h.audit193);
    for (int i = 0; i < 16; ++i)
        for (int w = 1; w <= 16; ++w)
            assert(mode(0, true, w) == (on && w >= 4 && w <= 6));
    Pull p{};
    p.pad[0] = 4;
    p.pad[1] = 2;
    h.receipt(&p);
    assert(!h.copied193 && !h.matrices193);
    p.pad[1] = 1;
    h.receipt(&p);
    assert(h.copied193 == unsigned(on) && h.matrices193 == 4u*on);
    h.ln_job.n = 1;
    h.drain();
    assert(h.drained == 1);
    h.audit193 = false;
    assert(!mode(-1) && !mode(1) && !mode(0,false));
    assert(!mode(0,true,4,0) && !mode(0,true,6,0x7fffffffu));
    assert(!mode(0,true,4,3,2) && !mode(0,true,5,21,0));
    for (auto *v : {&h.store,&h.graphs_on,&h.ln_zc,&h.ln_zc_all_live,&l.mtp,&l.helper_tab,
                    &d.direct,&d.integrated,&d.vram,&d.dflag,&h.ln_cls[0].fixed193,&h.ln_zc_nowait}) {
        *v = !*v;
        assert(!mode());
        *v = !*v;
    }
    d.cs = nullptr;
    assert(!mode());
    d.cs = &side_stream;
    for (int* v : {&l.nm,&l.k_exp,&l.n_exp,&d.slots,&d.blocks,&h.ln_win_max}) {
        int n = *v;
        *v = 0;
        assert(!mode());
        *v = n;
    }
    h.ln_no_done = true;
    assert(!mode());
    for (int* v : {&h.ln_readers,&h.o.seqs,&h.g.nl,&h.g.n_mtp}) {
        ++*v; h.start();
        assert(!h.ln_cls[0].fixed193);
        --*v;
    }
    h.cache123 = false; h.start();
    assert(!h.ln_cls[0].fixed193);
    h.cache123 = true;
    h.rank131.clear(); h.start();
    assert(!h.ln_cls[0].fixed193);
    for (const char* bad : {"", "01", "1 ", "2", "-1"}) {
        assert(setenv("DS4_TEST_SPLIT193",bad,1) == 0);
        h.start();
        assert(!h.armed193);
    }
}

struct Summary {
    unsigned cases = 0, missing = 0, deferred = 0;
    size_t bytes = 0;
};

static void window(Summary& z, int width, unsigned grid, unsigned live, unsigned pinned,
                   unsigned fail, bool reverse, bool late) {
    const unsigned seq = stamp + z.cases;
    const size_t units = grid * 256 + 11, stride = units*3;
    const Mats mats{{0,units*16,units*32},{(units-1)*16-3,(units-5)*16,(units-2)*16-15}};
    const size_t count = kSlots*stride;
    std::vector<uint4> blob(count), mapped(count), staging(count,blank), landing(count,blank);
    for (unsigned j = 0; j < count; ++j) {
        blob[j] = {{j,j^0x1234u,j+1,j+2}};
        mapped[j] = {{~j,j^0x5678u,j+3,j+4}};
    }
    Pull p{};
    p.seq = p.done = seq-1;
    std::array<unsigned,kPullFlags> flags;
    flags.fill(seq-1);
    flags[kPullCnt] = 0;
    std::array<Addr,kPullEnt> plan;
    plan.fill(sentinel);
    for (int i = 0; i < kSlots; ++i) {
        if (!(live & (1u<<i))) continue;
        p.src[i] = (Addr)(blob.data()+i*stride);
        if (i%2) p.dst[i] = (Addr)(landing.data()+i*stride);
        for (int r = 0; r < 3; ++r) {
            if (pinned & (1u<<i)) p.mat[i][r] = (Addr)(mapped.data()+i*stride+r*units);
            p.ready[i][r] = seq-1;
        }
    }
    for (int e = 0; e < kPullEnt; ++e) p.ent[e] = (signed char)(e%(kSlots+2)-1);
    auto phase = [&](int copy) {
        std::vector<Block> blocks(grid);
        for (unsigned j = 0; j < grid; ++j) {
            auto& b = blocks[j];
            b.blockIdx = {j};
            b.gridDim = {grid};
            for (unsigned tid = 0; tid < b.blockDim.x; ++tid)
                b.tasks.push_back(b.launch<true>({tid},&p,seq,flags.data(),(uint8_t*)staging.data(),
                    stride*16,mats,copy,nullptr,nullptr,kSlots,plan.data(),width*8));
        }
        for (int tick = 0; tick < 160; ++tick) {
            if (copy == 2) {
                if (tick == 2) p.seq = seq;
                for (int i = 0; i < kSlots; ++i) {
                    if (!(live & (1u<<i))) continue;
                    if (tick == (late ? 23 : 5)) p.bad[i] = (fail>>i)&1;
                    if (tick == 6) p.ready[i][0] = seq;
                    if (tick == 13) p.ready[i][1] = seq;
                    if (tick == 25+(i*13)%17) p.ready[i][2] = seq;
                }
            }
            unsigned complete = 0;
            for (unsigned j = 0; j < grid; ++j) {
                auto& b = blocks[(reverse ^ (copy >= 3)) ? grid-1-j : j];
                complete += b.advance();
                if (copy == 2 || complete < grid) assert(p.done == seq-1);
            }
            if (complete == grid) {
                if (copy == 2 && live) {
                    for (int i = 0; i < kSlots; ++i)
                        if (live & (1u<<i)) assert(p.ready[i][2] == seq);
                }
                assert(flags[kPullCnt] == 0 && p.done == (copy == 2 ? seq-1 : seq));
                return;
            }
        }
        std::abort();
    };
    auto verify = [&](bool tail) {
        for (int e = 0; e < kPullEnt; ++e) {
            int i = p.ent[e];
            bool valid = e < width*8 && i >= 0 && i < kSlots && ((live & ~fail) & (1u<<i));
            Addr addr = valid ? (p.dst[i] ? p.dst[i] : (Addr)(staging.data()+i*stride)) : sentinel;
            assert(plan[e] == addr);
        }
        for (int i = 0; i < kSlots; ++i) {
            const bool valid = (live & ~fail) & (1u<<i);
            if (!tail && valid && p.mat[i][2]) ++z.deferred;
            for (int r = 0; r < 3; ++r) {
                const bool now = valid && (r < 2 || tail || !p.mat[i][2]);
                const size_t n = (mats.bytes[r]+15)/16;
                // A late failed read may leave gate/up bytes in an unpublished destination.
                if (late && (live & fail & (1u<<i)) && r < 2) continue;
                for (size_t j = 0; j < units; ++j) {
                    size_t at = i*stride+r*units+j;
                    const auto& want = now && j<n ? (p.mat[i][r] ? mapped : blob)[at] : blank;
                    assert(!std::memcmp(&staging[at], i%2 ? &blank : &want,16));
                    assert(!std::memcmp(&landing[at], i%2 ? &want : &blank,16));
                    z.bytes += 32;
                }
            }
        }
    };
    phase(2);
    verify(false);
    const auto saved = plan;
    assert(!p.pad[0] && !p.pad[1]);
    phase(reverse ? 4 : 3);
    assert(p.pad[0] == (reverse ? unsigned(__builtin_popcount(live & pinned & ~fail)) : 0));
    assert(p.pad[1] == (reverse ? seq : 0));
    assert(plan == saved);
    verify(true);
    z.missing += __builtin_popcount(live & fail);
    ++z.cases;
}

int main(int argc, char**) {
    if (argc > 1) {
        { Host::Drain193 joined{&main_stream, &side_stream}; joined.side = nullptr; }
        assert(!drains && !device_drains);
        { Host::Drain193 abandoned{&main_stream, &side_stream}; }
        assert(drains == 2 && !device_drains);
        fail_stream = true;
        { Host::Drain193 retry{&main_stream, &side_stream}; }
        assert(drains == 4 && device_drains == 1);
        return 0;
    }
    bool on = std::getenv("DS4_TEST_SPLIT193")[0] == '1';
    guards(on);
    const Totals a = exercise<false>(int(on)), b = exercise<true>(int(on));
    assert(a.cases == b.cases && a.bytes == b.bytes && a.barriers == b.barriers);
    std::printf("PASS  %u original and %u fallback schedules in mode %d\n", a.cases, b.cases, int(on));
    if (!on) return 0;
    Summary z;
    for (int w : {4,5,6}) for (bool rev : {false,true}) for (unsigned grid : {1u,3u}) {
        window(z,w,grid,0,0,0,rev,false);
        window(z,w,grid,0xffff,0xffff,0,rev,false);
        window(z,w,grid,0xffff,0,0,rev,false);
        for (bool late : {false,true}) window(z,w,grid,0xfffd,0x5555,0xa088,rev,late);
        for (int i = 0; i < kSlots; ++i) window(z,w,grid,1u<<i,1u<<i,0,rev,false);
    }
    window(z,6,60,0x9007,0x8001,2,true,true);
    assert(z.cases == 253 && z.missing && z.deferred);
    std::printf("PASS  %u split schedules, %u deferred matrices, %u failed slots, %zu bytes checked\n",
                z.cases,z.deferred,z.missing,z.bytes);
}
