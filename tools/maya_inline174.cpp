// Deterministic host test. The dispatched reader is held until wait().
// GPU completion is explicit. No simulation of PCIe timing or visibility.
#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <thread>
#include <vector>

namespace pcie {
#include "pull.inc"
}

struct Layer {
    int il = 0, nm = 1, n_exp = 384, k_exp = 6;
    bool mtp = false;
    struct { size_t trellis[3] = {0, 16, 32}; } lay;
    std::vector<int> ram = std::vector<int>(384);
    int mx_file[3]{}, mx_off[3]{}, mx_stride[3]{};
    Layer() { for (int i = 0; i < 384; ++i) ram[i] = i; }
};
struct LaneCls {
    bool cold = false, fixed174 = false;
    struct { int changes = 4; } rs;
    struct { int verdict = 1; } ab[2];
};
static uint8_t pinned[384][64], staging[16*64];
struct LaneDev { uint8_t* host_dev = staging; size_t hstride = 64; };
struct Store {
    int refs = 0;
    bool pinned() { return true; }
    int acquire(int, int e) { ++refs; return e; }
    unsigned long long dev_mat_of(int e, int i) { return (unsigned long long)mat_of(e,i); }
    uint8_t* mat_of(int e, int i) { return ::pinned[e] + i*16; }
    void unpin(int) { assert(refs > 0); --refs; }
};
struct Reader {
    int pending = 0, calls = 0, starts = 0;
    std::function<void(int)> run;
    void start(int n, const std::function<void(int)>& f) {
        assert(!pending && n > 0);
        ++starts;
        pending = n;
        run = f;
    }
    void wait() {
        assert(pending > 0);
        while (pending) { ++calls; run(--pending); }
    }
};
struct Fixture {
    bool ln_zc = true, cache123 = true, fail = false;
    int ln_readers = 1;
    struct { int seqs = 1; } o;
    struct { int nl = 40, n_mtp = 3; } g;
    std::vector<int16_t> rank131{1};
    std::array<uint8_t,384> zc_slot{};
    uint8_t* ram_part[384][1]{};
    size_t cp_lay[1][3] = {{0,16,32}}, zc_delta[384]{};
    Store* store = nullptr;
    Reader reader, *ln_pool = &reader;
    uint8_t* ln_host = staging;
    size_t ln_stride = 64;
    int staged = 0, polls = 0;
    pcie::Pull* delayed = nullptr;
    pcie::Pull* queued = nullptr;
    unsigned completion_seq = 0;
    struct { bool read_at(int,uint64_t,size_t,uint8_t*) { return false; } } pk;
    bool store_reads(const Layer&, int) { return store != nullptr; }
    size_t mx_part_bytes(const Layer&, int) const { return 16; }
    bool read_mx(const Layer&, int, uint8_t*) { ++staged; return !fail; }
    double tick = 0;
    void complete(pcie::Pull& p) {
        for (int i = 0; i < 16; ++i)
            if (p.src[i]) for (int r = 0; r < 3; ++r) assert(p.ready[i][r] == completion_seq);
        p.done = completion_seq;
    }
    void arm(pcie::Pull& p, unsigned seq) {
        assert(!queued);
        completion_seq = seq;
        if (reader.pending) queued = &p;
        else complete(p);
    }
    double now_ms() {
        // The last reader takes the first clock sample in the poll loop.
        if (queued) { complete(*queued); queued = nullptr; }
        return ++tick;
    }
    void cpu_relax() {
        if (++polls == 4 && delayed) complete(*delayed);
    }
    Fixture() {
        zc_slot.fill(1);
        for (int i = 0; i < 384; ++i) ram_part[i][0] = pinned[i];
    }
#include "zc.inc"
};
struct Original : Fixture {
#include "original.inc"
    Original() { ln_fn = [this](int j) { lane_copy(j); }; }
};
struct Candidate : Fixture {
#include "trial.inc"
    Candidate() { ln_fn = [this](int j) { lane_copy(j); }; }
};
struct Request {
    int n = 0, slot[16]{}, ex[16]{}, se[16]{};
    unsigned long long dst[16]{};
    signed char went[128]{};
    Request(unsigned mask, unsigned seq) {
        for (int i = 0; i < 16; ++i) if (mask & (1u << i)) {
            const int e = int((seq + i*11u) % 384);
            slot[n] = i;
            se[i] = ex[n++] = e;
            if (i % 3) dst[i] = 100000u + i*64u;
        }
        for (int i = 0; i < 128; ++i) went[i] = i%4 ? (signed char)slot[i%n] : -1;
    }
};
static void sequence(bool expect, bool audit) {
    Layer l;
    LaneCls c;
    Original orig;
    Candidate alt;
    alt.configure(c);
    assert(c.fixed174 && alt.on174 == expect && alt.audit174 == audit);
    std::array<pcie::Pull,64> a{}, b{};
    unsigned experts = 0;
    for (unsigned seq = 1; seq <= 65535; ++seq) {
        const unsigned mask = (seq*40503u) & 65535u;
        Request r(mask,seq);
        auto& x = a[seq%64];
        auto& y = b[seq%64];
        const auto* ent = seq % 2 ? r.went : nullptr;
        orig.lane_publish(&x,seq,{},mask,&l,r.se,ent,r.dst);
        alt.lane_publish(&y,seq,{},mask,&l,r.se,ent,r.dst);
        assert(!std::memcmp(&x,&y,sizeof x));
        orig.lane_go(l,0,r.n,r.slot,r.ex,&x,seq,&c,true);
        alt.lane_go(l,0,r.n,r.slot,r.ex,&y,seq,&c,true,true);
        assert(orig.reader.pending == r.n && alt.reader.pending == (expect ? 0 : r.n));
        assert(alt.ln_job.inline174 == expect);
        experts += r.n;
        for (int i = 0; i < 16; ++i) {
            for (int j = 0; j < 4; ++j) {
                const bool published = (mask & (1u << i)) && j < 3;
                assert(x.ready[i][j] != seq);
                assert(y.ready[i][j] == (expect && published ? seq : x.ready[i][j]));
            }
        }
        orig.arm(x,seq);
        alt.arm(y,seq);
        assert(!orig.lane_wait() && !alt.lane_wait());
        assert(!std::memcmp(&x,&y,sizeof x));
        assert(!alt.ln_job.left.load() && !alt.ln_job.n && !alt.ln_no_done.load());
        assert((alt.ln_job.t_done == 0) == expect);
    }
    assert(experts == 524288 && orig.reader.calls == int(experts));
    assert(alt.reader.calls == (expect ? 0 : int(experts)));
    assert(alt.reader.starts == (expect ? 0 : 65535));
    if (audit) assert(alt.eligible174 == 65535 && alt.experts174 == experts && !alt.late174);
    std::printf("masks=65535 experts=%u ready=%u reader_batches=%d reader_jobs=%d\n",
                experts,3*experts,alt.reader.starts,alt.reader.calls);
}

static void fallback(int test) {
    Candidate alt;
    Layer l;
    LaneCls c;
    Store store;
    pcie::Pull p{};
    Request r(0x8129u,11);
    if (test == 0) alt.cache123 = false;
    if (test == 1) alt.rank131.clear();
    if (test == 2) alt.ln_readers = 2;
    if (test == 3) alt.o.seqs = 2;
    if (test == 4) alt.g.nl = 39;
    if (test == 5) alt.g.n_mtp = 2;
    if (test == 6) c.cold = true;
    if (test == 7) c.rs.changes = 3;
    if (test == 8) c.ab[0].verdict = 0;
    if (test == 9) alt.ln_zc = false;
    if (test == 10) l.nm = 2;
    if (test == 11) l.mtp = true;
    if (test == 12) l.n_exp = 256;
    if (test == 13) l.k_exp = 8;
    if (test == 14) alt.ln_no_done.store(true);
    if (test >= 15 && test <= 18) alt.zc_slot[r.ex[r.n-1]] = 0;
    if (test == 16) alt.store = &store;
    if (test == 17) alt.fail = true;
    if (test == 18) l.ram[r.ex[r.n-1]] = -1;
    alt.configure(c);
    alt.lane_publish(&p,11,{},0x8129,&l,r.se,r.went,r.dst);
    if (test == 19) p.mat[15][2] = 0;
    if (test == 20) ++p.mat[15][1];
    if (test == 21) p.src[15] = 0;
    if (test == 22) p.bad[15] = 1;
    if (test == 23) p.seq = 10;
    alt.lane_go(l,0,r.n,r.slot,r.ex,&p,11,test == 24 ? nullptr : &c,test != 25,test != 26);
    assert(!alt.ln_job.inline174 && alt.reader.pending == r.n);
    for (auto& row : p.ready) for (unsigned v : row) assert(!v);
    if (test != 14) alt.arm(p,11);
    const auto bad = alt.lane_wait();
    assert(bad == ((test == 17 || test == 18) ? 1u << 15 : 0u));
    assert(!store.refs && !alt.ln_job.n && !alt.ln_job.left.load());
    assert(alt.staged == (test == 9 ? r.n : int(test == 15 || test == 17)));
    for (int j = 0; j < r.n; ++j)
        for (int k = 0; k < 3; ++k) assert(p.ready[r.slot[j]][k] == 11);
}
static void completion(bool timeout) {
    Candidate alt;
    Layer l;
    LaneCls c;
    pcie::Pull p{};
    Request r(1,17);
    alt.configure(c);
    alt.lane_publish(&p,17,{},1,&l,r.se);
    alt.lane_go(l,0,1,r.slot,r.ex,&p,17,&c,true,true);
    assert(alt.ln_job.inline174);
    alt.completion_seq = 17;
    if (!timeout) alt.delayed = &p;
    alt.drain();
    assert(!alt.ln_job.n && alt.ln_no_done.load() == timeout);
    assert(alt.polls == (timeout ? 64 : 4));
    assert(!alt.ln_job.t_done && !alt.ln_job.t_dev);
    alt.lane_publish(&p,18,{},1,&l,r.se);
    alt.lane_go(l,0,1,r.slot,r.ex,&p,18,&c,true,true);
    assert(alt.ln_job.inline174 == !timeout);
    if (!timeout) alt.arm(p,18);
    assert(!alt.lane_wait());
}
int main(int argc, char** argv) {
    assert(argc == 2);
    const int mode = std::atoi(argv[1]);
    if (mode == 3) {
        for (int i = 0; i < 27; ++i) fallback(i);
        completion(false);
        completion(true);
        std::puts("fallback=27 completion=2");
    } else if (mode == 4) {
        Candidate alt;
        LaneCls c;
        alt.configure(c);
        assert(!c.fixed174);
    } else {
        sequence(mode == 1 || mode == 2,mode == 2 || mode == 5);
    }
}
