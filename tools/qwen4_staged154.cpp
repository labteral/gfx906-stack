// CPU-only. The Python driver extracts the pinned source into private *.inc
// files. Only the memory providers and launch endpoints below are fixtures.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/window_limits.hpp"

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); std::exit(1); } } while (0)
using U64 = unsigned long long;
#include "sink.inc"
#include "limits.inc"

struct Format {
    int gu_type = 23, d_type = 12, n_embd = 2048, n_ff = 512;
    bool had_d = false;
    int had_block = 128;
};
struct Layout {
    bool native = true;
    Format fmt[1];
    size_t max_blob = 1; // one byte per simulated staging slot
    size_t blob_bytes(int) const { return max_blob; }
};
namespace strata::core {
#include "q4s.inc"
}
struct Launch {
    const U64* ptr;
    const int32_t *start, *count, *dst, *tok;
    int64_t groups, entries;
    const void* x;
    void* scratch;
    float* out;
    void* stream;
    int64_t gy;
    bool operator==(const Launch&) const = default;
};
static Launch recorded;
namespace strata::kernels {
#include "width.inc"
namespace cpu {
Layout& expert_layout() { static Layout lay; return lay; }
}
size_t iq_row_bytes(int type, int64_t n) noexcept {
    return size_t(n / 256) * (type == 23 ? 136 : 144);
}
#include "layout.inc"
void native_expert_grouped(const NativeExpertLayout&, const U64* ptr, const int32_t* start, const int32_t* count,
                           const int32_t* dst, const int32_t* tok, int64_t groups, int64_t entries, const void* x,
                           void* scratch, float* out, void* stream, int64_t gy) {
    recorded = {ptr, start, count, dst, tok, groups, entries, x, scratch, out, stream, gy};
}
template<class... Args> void q4s_expert_grouped(const U64*, const int32_t*, const int32_t*, const int32_t*,
                                                const int32_t*, int64_t groups, int64_t entries, Args...) {
    recorded.groups = groups;
    recorded.entries = entries;
}
template<class... Args> void moe_grouped_s2_window(const U64*, const int32_t*, const int32_t*, const int32_t*,
                                                   const int32_t*, int64_t groups, int64_t entries, Args...) {
    recorded.groups = groups;
    recorded.entries = entries;
}
}
using namespace strata::kernels;

// Allocate for the widest 0067 capture (64 rows), keeping the full
// stride even on a short tail. No device pointers are dereferenced by the selector.
struct Window {
    static constexpr int limit = kVerifyLongT;
    int max_t_;
    int groups_[limit + 1]{}, last_t_ = 0, lb_ = 0, le_ = 40;
    int64_t N = 2048, NE = 256, K = 8;
    struct { int n_layers = 40, n_ff = 512; } g;
    bool split_ = false, batch_rec_ = false, tree_rec_ = false, last_batch_ = false;
    bool always_publish_ = false, device_plan_ = false, device_hits_ = false, all_resident_ = false;
    bool no_pcie_share_ = false, peer_ = false, remote_opt_ = false, next_ = false;
    GpuPlanSink sink_;
    alignas(8) int32_t h_plan_[2 * 10000]{};
    uint8_t staging_[16]{};
    int64_t plan_i32_, dst2_off_;
    int G = 1, n = 4, tb = 0, grp = 0;
    bool device_hits_active() const { return false; }
    explicit Window(int capacity = limit) : max_t_(capacity) {
        const int T = max_t_;
#include "allocation.inc"
        sink_.cap = T * K;
        sink_.pcie_mode = 2;
        CHECK(plan_i32_ <= 10000 && plan_i32_ % 2 == 0);
    }
    void slot(int grp) {
#include "slot.inc"
    }
    void capture(int T, int group, bool split) {
        split_ = split;
        last_batch_ = batch_rec_;
        last_t_ = T;
#include "split.inc"
        CHECK(group >= 0 && group < G);
        this->G = G;
        grp = group;
        tb = tb_[grp];
        n = te_[grp] - tb;
        slot(grp);
    }

    Launch launch(int version, bool hit = false, int malformed = 0) {
        auto& lay = cpu::expert_layout();
        const int l = 0;
#include "caps.inc"
        const auto *p_counts = sink_.counts, *p_start = sink_.start, *p_start2 = sink_.start2;
        const auto *p_ptr = sink_.ptr, *p_ptr2 = sink_.ptr2;
        const auto *p_dst = sink_.dst, *p_tok = sink_.tok;
        static uint8_t nat_xq_[limit * 4096 / 32 * 36], hit_xq_[1], hit_scratch_[1];
        static float hit_out[1], nat_xr_[1], hit_xs_[1], had_sh_[1];
        void* cs = this;
        recorded = {};
        auto invoke = [&](auto grouped) {
            if (malformed) {
                grouped(malformed == 1 ? p_ptr : p_ptr2, malformed == 2 ? p_start : p_start2,
                        malformed == 3 ? p_counts : p_counts + 2, kPcieGroupRows, hit_out, false);
            } else if (hit) {
#include "hit.inc"
            } else {
#include "miss.inc"
            }
        };
#define STRATA_HAVE_Q4S 1
        if (version == 0) {
#include "control.inc"
            invoke(grouped);
        } else if (version == 1) {
#define STRATA_HIP_GFX906 1
#define STRATA_Q4_OPT 1
#include "trial.inc"
            invoke(grouped);
        } else if (version == 2) {
#undef STRATA_HAVE_Q4S
#include "trial.inc"
            invoke(grouped);
        } else if (version == 3) {
#undef STRATA_HIP_GFX906
#include "trial.inc"
            invoke(grouped);
        } else {
#undef STRATA_Q4_OPT
#define STRATA_HIP_GFX906 1
#include "trial.inc"
#undef STRATA_HIP_GFX906
            invoke(grouped);
        }
        return recorded;
    }
};

// Feed actual expert_source.cpp admission and group formation from synthetic
// pinned/resident tables. The publication fence and transfers are outside this test.
#include "max.inc"
struct Arena {
    uint8_t bytes[256]{};
    bool available[256];
    bool pcie_layer(int) const { return true; }
    bool pinned(int, int e) const { return available[e]; }
    const uint8_t* blob(int, int e) const { return bytes + e; }
    const uint8_t* device_alias(int, int e) const { return bytes + e; }
};
struct Dispatch {
    Arena arena, *src = &arena;
    int32_t host_res[256];
    uint8_t cache_base[256]{};
    const size_t* cache_slot_off = nullptr;
    int cache_blob = 1, n_expert = 256, layers = 0, remote_count = 0;
    int tail_experts = 0, pcie_experts = 0, pcie_num = 256, fetch_admit = 1;
    struct Share {
        bool on = false;
        int pick(int n, int share) const { return on ? n : share; }
    } pcie_model;
    struct Other {
        bool has(int, int) { return false; }
        bool holds(int, int) { return false; }
        bool take(int, int, U64&) { return false; }
        void note_miss(Arena*, int, int) {}
        bool p2p() { return false; }
        bool direct_mode() { return false; }
    } *peer = nullptr, *remote[1]{}, *fs = nullptr;
    GpuPlanSink* plan;
    std::vector<float> usage;
    bool fetch_can(int) const { return !usage.empty(); }
    Dispatch(GpuPlanSink& sink, int hits, bool adaptive) : plan(&sink) {
        for (int i = 0; i < 256; ++i) {
            host_res[i] = i < hits ? i : -1;
            arena.available[i] = true;
            if (adaptive) usage.push_back(float(i % 11));
        }
    }
};
static int tail = 0;
static int tail_skip_rank() { return tail; }
static bool publish(Dispatch& d, int64_t n_tok, const int32_t* ids) {
    const auto& lay = cpu::expert_layout();
    constexpr int64_t k = 8;
#include "plan.inc"
}

#define STRATA_HIP_GFX906 1
#include "route.inc"
struct dim3 {
    unsigned x, y;
    constexpr dim3(unsigned x_ = 0, unsigned y_ = 0) : x(x_), y(y_) {}
};
static bool gfx1151_exp8(int) { return false; }
struct Active {
    int group, begin, end;
    bool operator==(const Active&) const = default;
};
struct Work {
    std::vector<Active> gu, down;
    size_t scratch_offset = 0;
    bool operator==(const Work&) const = default;
};
static Work schedule(const Launch& launch) {
    const auto L = native_expert_layout(23, 12, 2048, 512);
    const int64_t cap_groups = launch.groups, cap_entries = launch.entries;
    constexpr bool w64_tc_gu_done = false, SKIP_HOT = false;
    constexpr int dev_d = 0;
    dim3 gu, down;
#include "grids.inc"
    CHECK(gu.x == 16 && down.x == 32 && gu.y == cap_groups && down.y == cap_groups);
    // Check the actual hq base expression with a properly sized host buffer.
    using block_q8_1 = uint8_t;
    static uint8_t scratch[kWindowMaxT * 8 * 512 * sizeof(float) * 4];
#include "scratch.inc"
    Work work;
    work.scratch_offset = hq - scratch;
    CHECK(work.scratch_offset == size_t(cap_entries) * 512 * sizeof(float) * 3);
    const auto *n_groups = launch.count, *grp_start = launch.start;
    CHECK(*n_groups >= 0 && *n_groups <= cap_groups);
    for (unsigned y = 0; y < gu.y; ++y) {
        const dim3 blockIdx{0, y};
        // Both guards are independent of X. A surviving group covers all 16
        // gate/up and 32 down tiles at the same absolute entry offsets.
        [&] {
#include "gu.inc"
            work.gu.push_back({g, e0, e1});
        }();
        [&] {
#include "down.inc"
            work.down.push_back({g, e0, e1});
        }();
    }
    CHECK(work.gu == work.down && work.gu.size() == size_t(*n_groups));
    return work;
}

static unsigned plans, trimmed, with_hits, multi_chunk, fallbacks;
static bool seen[3][17]{};

// Capture all the arguments, including the legacy grid_groups hint of four.
static void check_plan(Window& w, int distinct, int hits, bool adaptive, bool holes = false) {
    auto& p = w.sink_;
    Dispatch d(p, hits, adaptive);
    int32_t ids[kMaxWindowEntries]{};
    const int entries = w.n * 8;
    for (int i = 0; i < entries; ++i) ids[i] = i % distinct;
    if (holes) {
        d.pcie_num = 128;
        for (int e = 0; e < 256; e += 3) d.arena.available[e] = false;
        ids[0] = -1;
        ids[1] = 256;
    }
    CHECK(publish(d, w.n, ids));
    CHECK(p.staging_cap == (w.G == 2 ? 8 : 16));
    CHECK(p.staging == (U64) (w.staging_ + w.grp * p.staging_cap));
    const int live = p.counts[2];
    CHECK(0 <= live && live <= p.staging_cap && live <= entries);
    if (!holes && !tail) CHECK(live == std::min<int>(distinct - hits, p.staging_cap));
    seen[w.G][live] = true;
    CHECK(p.start2[0] == p.start[p.counts[0]] && p.start2[live] == p.counts[1] && p.counts[1] <= entries);
    CHECK(w.launch(0, true) == w.launch(1, true));
    Launch base = w.launch(0), trial = w.launch(1);
    CHECK(base.groups == entries && base.entries == entries && base.gy == 4);
    CHECK(base.ptr == p.ptr2 && base.count == p.counts + 2 && base.start == p.start2);
    CHECK(base.dst == p.dst && base.tok == p.tok);
    Launch expected = base;
    expected.groups = std::min<int64_t>(entries, p.staging_cap);
    CHECK(trial == expected && w.launch(2) == trial);
    const Work work = schedule(trial);
    CHECK(work == schedule(base));
    if (live && p.start2[0]) ++with_hits;
    for (auto [group, begin, end] : work.gu) {
        CHECK(begin >= p.start2[0] && begin < end && end <= entries);
        const int eid = ids[p.dst[begin]];
        CHECK(eid >= hits && eid < 256 && d.arena.available[eid]);
        CHECK(p.ptr2[group] == (U64)d.arena.device_alias(0, eid));
        if (end - begin > LDS_NT) ++multi_chunk;
        for (int i = begin; i < end; ++i) {
            CHECK(p.dst[i] >= 0 && p.dst[i] < entries && ids[p.dst[i]] == eid);
            CHECK(p.tok[i] == p.dst[i] / 8 && (i == begin || p.dst[i - 1] < p.dst[i]));
        }
    }
    ++plans;
    trimmed += trial.groups < base.groups;
}

static void fallback_checks() {
    Window w;
    w.capture(4, 0, false);
    auto& lay = cpu::expert_layout();
    auto& f = lay.fmt[0];
    const auto base = w.launch(0);
    CHECK(base.groups == 32 && w.launch(1).groups == 16);
    CHECK(w.launch(3) == base && w.launch(4) == base);
    for (int i = 1; i <= 3; ++i) CHECK(w.launch(0, false, i) == w.launch(1, false, i));
    auto reject = [&](auto& key, auto bad) {
        const auto old = key;
        key = bad;
        CHECK(w.launch(0) == w.launch(1));
        key = old;
        ++fallbacks;
    };
    for (int mode : {-1, 0, 1, 3}) reject(w.sink_.pcie_mode, mode);
    for (bool* b : {&w.always_publish_, &w.device_plan_, &w.device_hits_, &w.all_resident_, &w.no_pcie_share_,
                    &w.peer_, &w.remote_opt_, &w.next_, &f.had_d}) reject(*b, true);
    reject(lay.native, false);
    reject(w.lb_, 1); reject(w.le_, 39); reject(w.g.n_layers, 41); reject(w.g.n_ff, 640);
    reject(w.N, 2560); reject(w.NE, 512); reject(w.K, 10);
    reject(f.n_ff, 640); reject(f.n_embd, 2560);
    for (int t : {-1, 12, 16, 22, 40}) reject(f.gu_type, t);
    for (int t : {-1, 8, 16, 23, 40}) reject(f.d_type, t);
    f.gu_type = f.d_type = strata::core::kNativeTypeQ4s;
    CHECK(w.launch(1) == w.launch(0) && w.launch(1).groups == 32);
    f = {};
    reject(w.G, 0); reject(w.G, 3); reject(w.grp, -1); reject(w.grp, 1);
    reject(w.n, 0); reject(w.n, -1); reject(w.n, 65); reject(w.max_t_, 2);
    // A previous split may leave groups_[T] = 2 at the same width.
    w.capture(4, 1, true);
    w.tree_rec_ = true;
    w.capture(4, 0, true);
    CHECK(w.G == 1 && w.launch(0) == w.launch(1));
    w.tree_rec_ = false;
    w.batch_rec_ = true;
    w.capture(4, 0, true);
    CHECK(w.G == 1 && w.launch(0) == w.launch(1));
    Dispatch d(w.sink_, 0, false);
    int32_t empty[8]{};
    w.sink_.cap = 7;
    CHECK(!publish(d, 1, empty));
    CHECK(!publish(d, kMaxWindowEntries / 8 + 1, empty));
}

int main(int argc, char** argv) {
    CHECK(argc == 2);
    Window w;
    w.capture(4, 0, false);
    if (std::strcmp(argv[1], "sweep") != 0) {
        const int expect = std::atoi(argv[1]);
        CHECK(w.launch(0).groups == 32 && w.launch(1).groups == expect && w.launch(2).groups == expect);
        return 0;
    }
    fallback_checks();
    Window cli(4);
    cli.capture(4, 0, false);
    check_plan(cli, 32, 0, false);
    check_plan(cli, 24, 8, true);
    check_plan(cli, 8, 8, false);  // empty miss plan after a full one
    for (int t = 1; t <= kVerifyLongT; ++t) {
        for (bool split : {false, true}) {
            w.capture(t, 0, split);
            const int groups = w.G;
            for (int grp = 0; grp < groups; ++grp) {
                w.capture(t, grp, split);
                CHECK(w.n > 0 && w.n <= kVerifyMaxT);
                const int max_ids = std::min(256, w.n * 8);
                for (int misses = 0; misses <= std::min(max_ids, 17); ++misses) {
                    const int count = std::max(8, misses);
                    check_plan(w, count, count - misses, misses % 2);
                }
                check_plan(w, max_ids, 0, false);
                check_plan(w, max_ids, 1, true);
                check_plan(w, max_ids, 2, true, true);
                tail = 6;
                check_plan(w, max_ids, 2, false, true);
                tail = 0;
            }
        }
    }
    for (int g : {1, 2})
        for (int i = 0; i <= 16 / g; ++i) CHECK(seen[g][i]);
    CHECK(trimmed && with_hits && multi_chunk);
    std::printf("PASS  max T=%d, %u plans, %u smaller grids, %u mixed hit/miss plans, %u multi-chunk groups, "
                "%u single-field fallbacks\n", kVerifyMaxT, plans, trimmed, with_hits, multi_chunk, fallbacks);
}
