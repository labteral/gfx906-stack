// Build via maya_lane145_math.py. One coroutine per logical thread. A wave
// runs independently until a real block barrier or kernel exit. This checks
// rendezvous and published operands, not device scheduling or memory ordering.
#include <coroutine>
#include "shim.inc"
static Dim blockDim{256, 1};
inline uint2 make_uint2(uint32_t x, uint32_t y) { return {x, y}; }
#include "math.inc"

static_assert(kThreads == 256 && kGuRW == 1 && Ty<kIQ1_S>::TAB == 2048);
constexpr int wave = 64;
struct Step { int group, bx, first, live; };
struct Cursor { size_t step, values; int reads, entries; bool loaded; };
struct Block {
    const Args* a;
    int capacity;
    size_t barriers;
    bool use_wave, needs_table, selectors;
    uint32_t* table;
    const int *shared_es, *shared_xr;
    std::vector<Step> work;
    Cursor lane[kThreads];
    size_t pitch, live_reads, padding_reads, entries;
    Bits bits;
};
static Block block;

static void check(bool ok, const char* message) {
    if (ok) return;
    std::fprintf(stderr, "gate/up %s NE=%d wave_ids=%d block=(%d,%d) tid=%d barriers=%zu\n",
                 message, block.capacity, block.use_wave, blockIdx.x, blockIdx.y, threadIdx.x, block.barriers);
    std::exit(1);
}

static const Step& current() {
    size_t j = block.lane[threadIdx.x].step;
    check(j < block.work.size(), "unexpected batch");
    return block.work[j];
}
static int entry(const Step& s, int slot) {
    if (slot >= s.live) return 0;  // initialized id for an unused source
    int j = s.first + slot;
    return block.a->grp_ptr ? block.a->grp_ent[j] : j;
}

// Observe the actual subscript before dereferencing it. Only the leading live
// lanes of each wave (shared path: of the whole block) may fetch a grouped ID.
struct Entries {
    const int* ptr;
    int operator[](int j) const {
        const auto& s = current();
        const int pos = block.use_wave ? threadIdx.x % wave : threadIdx.x;
        check(pos < s.live && j == s.first + pos, "grouped entry read");
        if (!block.use_wave)
            check(block.barriers == 2 * block.lane[threadIdx.x].step + 1, "shared overwrite barrier");
        ++block.lane[threadIdx.x].entries;
        ++block.entries;
        return ptr[j];
    }
};

static void begin_load(uint32_t* tab, size_t words) {
    check(words == Ty<kIQ1_S>::TAB * (block.selectors ? 2u : 1u), "codebook size");
    auto& lane = block.lane[threadIdx.x];
    check(block.needs_table && !lane.loaded && !block.barriers, "codebook load count/order");
    if (!block.table) {
        block.table = tab;
        std::fill_n(tab, words, 0xdeadbeefu);  // no reuse from the last block
    }
    check(tab == block.table, "codebook not shared");
    lane.loaded = true;
}

static void bind_shared(const int* es, const int* xr) {
    if (!block.shared_es) {
        block.shared_es = es;
        block.shared_xr = xr;
    }
    check(es == block.shared_es && xr == block.shared_xr, "nonuniform shared arrays");
}

static void check_ids(int group, int bx, int mm, int ne, const int* es, const int* xr) {
    auto& c = block.lane[threadIdx.x];
    const auto& s = current();
    check(group == s.group && bx == s.bx && mm == s.first && ne == s.live, "persistent item or batch");
    check((es != block.shared_es) == block.use_wave && (xr != block.shared_xr) == block.use_wave, "ID array alias");
    check(block.barriers == (block.use_wave ? 1 : 2 * (c.step + 1)), "publication before decode");
    const int pos = block.use_wave ? threadIdx.x % wave : threadIdx.x;
    check(c.entries == int(block.a->grp_ptr && pos < ne), "entry fetch count");
    check(c.reads == (block.use_wave ? block.capacity : 0), "broadcast count");
    for (int i = 0; i < (block.use_wave ? block.capacity : ne); ++i) {
        const int e = entry(s, i);
        check(es[i] == e, "expert entry");
        check(xr[i] == (block.a->grp_ptr ? e / 8 : 0), "input row");
    }
    ++c.step;
    c.entries = c.reads = 0;
}

// Per-thread order stays comparable when waves run different numbers of
// batches between block barriers. Halt the numerical comparison at lanes_sum.
template<int RW> float lanes_sum(float v) {
    static_assert(RW == 1);
    auto& n = block.lane[threadIdx.x].values;
    check(n < block.pitch && std::isfinite(v), "invalid reduction input");
    block.bits[threadIdx.x * block.pitch + n++] = std::bit_cast<uint32_t>(v);
    return 0;
}
template<int EPI> float act_out(float, float, float, int) { static_assert(EPI == 0); return 0; }
float act_split(float, float, float, int, int);  // EPI=0 only

struct Lane {
    struct promise_type {
        Lane get_return_object() { return {std::coroutine_handle<promise_type>::from_promise(*this)}; }
        std::suspend_always initial_suspend() noexcept { return {}; }
        std::suspend_always final_suspend() noexcept { return {}; }
        void return_void() {}
        void unhandled_exception() { std::abort(); }
    };
    std::coroutine_handle<> task;
};

struct Stop {
    int site, source = -1, word = 0;
    bool await_ready() const noexcept { return false; }
    void await_suspend(std::coroutine_handle<>) const noexcept;
    int await_resume() const noexcept;
};
static Stop stopped[kThreads];
static int answer;
void Stop::await_suspend(std::coroutine_handle<>) const noexcept { stopped[threadIdx.x] = *this; }
int Stop::await_resume() const noexcept { return answer; }

static Stop publish(int site, int word, int source) {
    const auto& s = current();
    auto& c = block.lane[threadIdx.x];
    check(block.use_wave && block.barriers == 1, "readlane before codebook barrier or on fallback");
    check(source == c.reads && source < block.capacity, "readlane source");
    check(word == entry(s, threadIdx.x % wave), "published lane value");
    ++c.reads;
    return {site, source, word};
}

#undef __shared__
#define __shared__ static
#define __align__(n) __attribute__((aligned(n)))
#define __syncthreads() (co_await Stop{__LINE__})
#define __builtin_amdgcn_readlane(value, src) (co_await publish(__LINE__, (value), (src)))
#ifdef TEST_PERM255
#include "maya_perm255_math.hpp"
#endif
#ifdef TEST_STEP273
static size_t seen273, exits273, total273;
#endif
#ifdef TEST_ADDR276
static size_t writes276, total276;
template<class Row> static void check276(const Args& a, int ne, const Row* rows) {
    const auto& s = current();
    check(block.barriers == 2 * (block.lane[threadIdx.x].step + 1), "rows not published");
    for (int i = 0; i < ne; ++i) {
        const size_t token = a.grp_ptr ? entry(s, i) / 8 : 0;
        check(rows[i].q == a.xq + token * a.n_embd, "wrong Q8 row");
        check(rows[i].d == a.xd + token * (a.n_embd / 32), "wrong scale row");
    }
}
#endif
#include "gate.inc"

#ifdef TEST_STEP273
static_assert(selected<kIQ1_S, 4, true>() && selected<kIQ1_S, 5, true>() && selected<kIQ1_S, 6, true>());
static_assert(!selected<kIQ1_S, 1, true>() && !selected<kIQ1_S, 3, true>() && !selected<kIQ1_S, 8, true>());
static_assert(!selected<kIQ2_XXS, 4, true>() && !selected<kIQ1_M, 4, true>() && !selected<kIQ1_S, 4, false>());
static_assert(!selected<kIQ1_S, 4, true, 1>() && !selected<kIQ1_S, 4, true, 0, true>());
static_assert(!selected<kIQ1_S, 4, true, 0, false, 2>() && !selected<kIQ1_S, 4, true, 0, false, 1, 2>());
static_assert(!selected<kIQ1_S, 4, true, 0, false, 1, 1, true>());
#elif !defined(TEST_PERM255)
static_assert(selected<kIQ1_S, 2, true>() && selected<kIQ1_S, 3, true>() && selected<kIQ1_S, 4, true>());
static_assert(!selected<kIQ1_S, 1, true>() && !selected<kIQ1_S, 5, true>() && !selected<kIQ1_S, 3, false>());
static_assert(!selected<kIQ2_XXS, 3, true>() && !selected<kIQ1_M, 3, true>() && !selected<kIQ4_NL, 3, true>());
static_assert(!selected<kIQ1_S, 3, true, 1>() && !selected<kIQ1_S, 3, true, 2>() && !selected<kIQ1_S, 3, true, 3>());
static_assert(!selected<kIQ1_S, 3, true, 0, true>() && !selected<kIQ1_S, 3, true, 0, false, 2>());
#endif

// Run all 64 lanes to the same instruction. Check the physical source is
// participating, then broadcast its actual register, never a reconstructed ID.
static int advance(Lane* lanes, int base) {
    for (;;) {
        for (int t = base; t < base + wave; ++t) {
            threadIdx.x = t;
            stopped[t] = {0};
            lanes[t].task.resume();
            check(lanes[t].task.done() == (stopped[t].site == 0), "unknown suspension");
            check(stopped[t].site == stopped[base].site && stopped[t].source == stopped[base].source &&
                  block.lane[t].step == block.lane[base].step, "divergent wave");
        }
        const int src = stopped[base].source;
        if (src < 0) return stopped[base].site;  // barrier or exit
        check(src < wave && !lanes[base + src].task.done(), "inactive source");
        answer = stopped[base + src].word;
        if (src < current().live) ++block.live_reads;
        else ++block.padding_reads;
    }
}

using Kernel = Lane (*)(Args, int);
static Bits run(Kernel fn, const Args& a, int groups, bool use_wave, bool selectors = false) {
    block.selectors = selectors;
    block.use_wave = use_wave;
    block.table = nullptr;
    block.shared_es = block.shared_xr = nullptr;
    block.barriers = 0;
    block.live_reads = block.padding_reads = block.entries = 0;
    block.bits.resize(kThreads * block.pitch);
    Lane lanes[kThreads];
    for (int t = 0; t < kThreads; ++t) {
        block.lane[t] = {};
        lanes[t] = fn(a, groups);
    }
    for (;;) {
        int site = -1;
        for (int w : {3, 0, 2, 1}) {
            int stop = advance(lanes, w * wave);
            if (site == -1) site = stop;
            check(stop == site, "divergent block barrier");
        }
        if (!site) break;
        if (++block.barriers == 1) {
            for (auto& c : block.lane) check(c.loaded, "missing codebook contributor");
#ifdef TEST_PERM292
            if (selectors) check292(block.table);
            else
#endif
#ifdef TEST_GATE295
            if (visits292) check295(block.table);
            else
#endif
                check(std::memcmp(block.table, iq1s_grid_gpu, sizeof iq1s_grid_gpu) == 0, "incomplete codebook");
        }
    }
#ifdef TEST_CAP297
    // Blocks with no live batch never consume the eagerly filled table.
    // All their lanes have now returned, so the complete table can be checked.
    if (visits292 && !block.barriers) {
        check(block.work.empty() && block.table, "unpublished table");
        check295(block.table);
    }
#endif
    for (auto& lane : lanes) lane.task.destroy();
    check(block.barriers == (use_wave ? size_t(block.needs_table) : 2 * block.work.size()), "barrier count");
    for (auto& c : block.lane)
        check(c.loaded == block.needs_table && c.step == block.work.size() && c.values == block.pitch,
              "incomplete lane");
    return std::move(block.bits);
}

struct Counts {
    size_t blocks, loaded, batches, ids, fetches, live, padding, old_sync, new_sync, values;
    void print(const char* label) const {
        std::printf("%s blocks=%zu loaded=%zu batches=%zu live_lane_id_pairs=%zu entry_fetches=%zu "
                    "live_broadcasts=%zu padded_broadcasts=%zu barriers=%zu->%zu fp32_values_compared=%zu\n",
                    label, blocks, loaded, batches, ids, fetches, live, padding, old_sync, new_sync, values);
    }
};

// Enumerate work by group and row tile independently of the kernel's strided
// iteration. A null plan slot is skipped. A zero-length grouped range reaches
// the table load but has no entry exchange.
static void schedule(const Args& a, int groups, int capacity, bool persistent) {
    block.a = &a;
    block.capacity = capacity;
    block.work.clear();
    block.needs_table = false;
    block.pitch = 0;
    const int tiles = a.n_ff / kWarps;
    for (int g = 0; g < groups; ++g) {
        if (a.grp_ptr ? g >= *a.n_groups : !a.plan_ptr[g]) continue;
        const int start = a.grp_ptr ? a.grp_start[g] : g;
        const int end = a.grp_ptr ? a.grp_start[g + 1] : g + 1;
        for (int tile = 0; tile < tiles; ++tile) {
            if (persistent ? (g * tiles + tile) % gridDim.x != blockIdx.x
                           : g != blockIdx.y || tile != blockIdx.x) continue;
            block.needs_table = true;
            block.pitch += 2 * (end - start);
            for (int first = start; first < end; first += capacity)
                block.work.push_back({g, tile, first, min(capacity, end - first)});
        }
    }
}

template<int NE, bool PS = true, bool Off = false>
static void compare(Counts& counts, const Args& a, int groups, int blocks, bool expect_wave) {
    Kernel control = original::gate_up_kernel<kIQ1_S, NE, 1, false, 1, 0, PS>;
    Kernel trial = Off ? disabled::gate_up_kernel<kIQ1_S, NE, 1, false, 1, 0, PS>
                       : patched::gate_up_kernel<kIQ1_S, NE, 1, false, 1, 0, PS>;
    gridDim = {blocks, PS ? 1 : groups};
    for (blockIdx.y = 0; blockIdx.y < gridDim.y; ++blockIdx.y)
        for (blockIdx.x = 0; blockIdx.x < gridDim.x; ++blockIdx.x) {
            schedule(a, groups, NE, PS);
#ifdef TEST_STEP273
            seen273 = exits273 = 0;
#endif
#ifdef TEST_PERM255
            permutations = 0;
#endif
            auto ref = run(control, a, groups, false);
#ifdef TEST_FILL292
            finish292(false);
#endif
            const auto before = block.barriers;
            const auto fetches = block.entries;
#ifdef TEST_PERM255
            check(!permutations, "active in control");
#endif
#ifdef TEST_PERM292
            constexpr bool wide = PS && !Off && NE >= 4 && NE <= 6;
#else
            constexpr bool wide = false;
#endif
#ifdef TEST_CAP297
            // Eager staging covers all assigned tiles, even a null-only plan.
            if constexpr (PS && !Off && NE == 4) {
                const int live = a.grp_ptr ? min(groups, *a.n_groups) : groups;
                block.needs_table = blockIdx.x < live * (a.n_ff / kWarps);
            }
#endif
            auto got = run(trial, a, groups, expect_wave, wide);
#ifdef TEST_FILL292
            const bool filled = PS && !Off && NE >= 4 && NE <= 6 && block.needs_table;
            finish292(filled);
            blocks292 += filled;
#endif
#ifdef TEST_STEP273
            size_t tests = 0, exits = 0;
            if constexpr (PS && !Off && NE >= 4 && NE <= 6) {
                // Eight rows per batch, one test loop per 32 weights plus
                // one more per lane in the final gate and up reduction.
                const size_t times = 8 * (a.n_embd / 32 + 32);
                for (const Step& s : block.work) {
                    tests += times * (s.live + (s.live < NE));
                    exits += times * (s.live < NE);
                }
            }
            check(seen273 == tests && exits273 == exits, "unexpected gate exit count");
            total273 += exits273;
#ifdef TEST_ADDR276
            const size_t expected = PS && !Off && NE >= 4 && NE <= 6 ? block.pitch/2 : 0;
            check(writes276 == expected, "address setup count");
            total276 += writes276;
            writes276 = 0;
#endif
#endif
#ifdef TEST_PERM255
            constexpr bool active = PS && !Off && (NE == 1 || NE == 4 || NE == 5 || NE == 6);
            // Each batch visits eight rows of two matrices. The coded table also
            // permutes once per fill word and four times to assemble the indices.
            size_t per = 8, fill = 0;
#ifdef TEST_GATE295
            if (filled) { per = 12; fill = 2048; }
#endif
            check(permutations == (active ? fill + block.work.size() * 8 * 2 * per * (a.n_embd / 32) : 0),
                  "permutations per batch");
#endif
            check(block.entries == fetches * (expect_wave ? kThreads / wave : 1), "entry fetch total");
            if (ref != got) {
                auto j = std::mismatch(ref.begin(), ref.end(), got.begin()).first - ref.begin();
                std::fprintf(stderr, "lane=%zu offset=%zu expected=%08x actual=%08x\n",
                             j / block.pitch, j % block.pitch, ref[j], got[j]);
                check(false, "pre-shuffle gate/up bits");
            }
            ++counts.blocks;
            counts.loaded += block.needs_table;
            counts.batches += block.work.size();
            counts.ids += got.size() / 2;
            counts.fetches += block.entries;
            counts.live += block.live_reads;
            counts.padding += block.padding_reads;
            counts.old_sync += before;
            counts.new_sync += block.barriers;
            counts.values += got.size();
        }
}

int main() {
    constexpr int width = 5120, rows = 2304, tokens = 12;
    constexpr size_t bytes = rows * (width / 256) * sizeof(block_iq1_s);
    // Two distinct generated expert blobs, each with a gate and an up matrix.
    std::mt19937 rng(145);
    std::vector<uint16_t> weights(4 * bytes / 2);
    for (size_t j = 0; j < weights.size(); ++j) {
        uint16_t v = uint16_t(rng());
        if (j % (sizeof(block_iq1_s) / 2) == 0) v = (v & 0x8000) | (v % 0x3c00);
        weights[j] = v;
    }
    const auto p = reinterpret_cast<uintptr_t>(weights.data()), q = p + 2 * bytes;
    std::vector<int4> input(tokens * width / 16);
    for (auto& pack : input) pack = {int(rng()), int(rng()), int(rng()), int(rng())};
    std::vector<float> scales(tokens * width / 32), sink(tokens * 8 * rows);
    for (auto& s : scales) s = float(1 + rng() % 65535) * 0x1p-22f;

    // Starts give lengths 0,1,2,3,4,0,9. Two surplus groups test live_groups.
    unsigned long long experts[] = {p, q, p, q, p, q, q};
    int groups = 7, starts[] = {0, 0, 1, 3, 6, 10, 10, 19}, ids[19];
    for (int i = 0; i < 19; ++i) ids[i] = 8 * ((5 * i) % tokens) + (i % 8);
    Args a{};
    a.grp_ptr = experts;
    a.grp_start = starts;
    a.grp_ent = ids;
    a.n_groups = &groups;
    a.tr[1] = bytes;
    a.n_embd = width;
    a.n_ff = rows;
    a.xq = reinterpret_cast<const int8_t*>(input.data());
    a.xd = scales.data();
    a.h = sink.data();

    Counts full{}, holes{}, fallback{};
#if defined(TEST_PERM255) || defined(TEST_STEP273)
#ifdef TEST_PERM255
    grid255();
#endif
    compare<1>(full, a, 9, 67, false);
    compare<4>(full, a, 9, 67, false);
#ifdef TEST_CAP297
    Counts reversed{}, shared{};
    a.tr[0] = bytes;
    a.tr[1] = 0;
    compare<4>(reversed, a, 9, 240, false);
    a.tr[0] = 0;
    compare<4>(shared, a, 9, 240, false);
    a.tr[1] = bytes;
    check(reversed.values == shared.values && shared.values > 0, "gate/up role coverage");
    reversed.print("up-first");
    shared.print("same-address");
#endif
    compare<5>(full, a, 9, 67, false);
    compare<6>(full, a, 9, 67, false);
    a.n_ff = 32;
    compare<2>(fallback, a, 9, 5, false);
    compare<3>(fallback, a, 9, 5, false);
    compare<8>(fallback, a, 9, 5, false);
    compare<16>(fallback, a, 9, 5, false);
    compare<4, false>(fallback, a, 9, 4, false);
    compare<1, true, true>(fallback, a, 9, 5, false);
    compare<4, true, true>(fallback, a, 9, 5, false);
    groups = 1;
    compare<1>(holes, a, 9, 6, false);
#else
    compare<2>(full, a, 9, 67, true);
    compare<3>(full, a, 9, 67, true);
    compare<4>(full, a, 9, 67, true);

    // Compact cases reuse the same row stride and a 32-row slice.
    a.n_ff = 32;
    compare<1>(fallback, a, 9, 5, false);
    compare<5>(fallback, a, 9, 5, false);
    compare<3, false>(fallback, a, 9, 4, false);
    compare<2, true, true>(fallback, a, 9, 5, false);
    compare<3, true, true>(fallback, a, 9, 5, false);
    compare<4, true, true>(fallback, a, 9, 5, false);
    groups = 1;  // only the empty first group, plus idle blocks
    compare<2>(holes, a, 9, 6, true);
#endif

    // Stride five crosses holes within a block. Plan entries >=8 still use
    // input row zero. Only eager staging fills the table for null-only work.
    unsigned long long plan[] = {0, p, 0, q, 0, 0, p, 0, q, 0, p, 0};
    a.grp_ptr = nullptr;
    a.grp_start = a.grp_ent = a.n_groups = nullptr;
    a.plan_ptr = plan;
#if defined(TEST_PERM255) || defined(TEST_STEP273)
    compare<1>(holes, a, 12, 5, false);
    compare<4>(holes, a, 12, 5, false);
    compare<4>(holes, a, 1, 4, false);
#ifdef TEST_STEP273
    check(total273 > 0, "missing early exits");
    std::printf("step273 CPU simulation, %zu early exits, bitwise FP32 comparisons before lanes_sum\n", total273);
#else
    std::puts("perm255 CPU simulation, bitwise FP32 comparisons before lanes_sum");
#endif
#else
    compare<2>(holes, a, 12, 5, true);
    compare<3>(holes, a, 12, 5, true);
    compare<4>(holes, a, 12, 5, true);
    compare<4>(holes, a, 1, 4, true);

    std::puts("lane145 CPU simulation, wave-wide broadcasts, bitwise FP32 comparisons before lanes_sum");
#endif
#ifdef TEST_ADDR276
    check(total276 != 0, "missing address setup");
    std::printf("addr276 CPU simulation, %zu row pairs checked in every lane\n", total276);
#endif
#ifdef TEST_FILL292
    check(blocks292 > 0, "missing vector fill");
    std::printf("Grouped table CPU simulation, %zu blocks, %zu grid reads\n", blocks292, 2048 * blocks292);
#ifdef TEST_GATE295
    check(tables295 == blocks292 + 1, "missing pair tables");
    std::printf("gate295 CPU simulation, %zu block tables checked against the CPU grid\n", tables295 - 1);
#endif
#ifdef TEST_PERM292
    check(tables292 == blocks292 + 1, "missing expanded codebooks");
    std::printf("perm292 CPU simulation, %zu block tables checked against the CPU grid\n", tables292 - 1);
#endif
#endif
    full.print("grouped");
    holes.print("empty/plan");
    fallback.print("fallback");
}
