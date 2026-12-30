// CPU arithmetic only. The driver supplies the pinned kernels and serializes
// the shared ID writes. Capture the two PAIR chains before the lane reduction.
#include "serial.inc"
#include <cassert>

static size_t cases, partials, merged, fmas, mutations;
#ifdef TEST_GRID296
static size_t grid_cases, broadcast_total, empty_fills;
#endif

#ifdef TEST_DOWN293
#ifdef TEST_CODE294
constexpr int perms_per_subblock = 12;
#else
constexpr int perms_per_subblock = 8;
#endif
static size_t table_calls, total_permutations, total_published;
static const uint32_t* grid293() {
    alignas(16) static uint32_t table[wide293 ? 4096 : 2048];
    static bool ready;
    if (!ready) {
        std::fill_n(table, std::size(table), 0xdeadbeefu);
        const Dim saved = threadIdx;
#ifdef TEST_CODE294
        const auto initial = permutations;
#endif
        for (threadIdx.x = 0; threadIdx.x < kThreads; ++threadIdx.x) fill293(table);
        threadIdx = saved;
#ifdef TEST_CODE294
        assert(permutations - initial == 2048);
        check294(table);
        permutations = initial;
#else
        for (int j = 0; j < 2048; ++j) {
            if constexpr (wide293) {
                for (int i = 0; i < 8; ++i) {
                    int trit = int8_t(iq1s_grid[j] >> (8*i));
                    int selector = (table[2*j + i/4] >> (8*(i%4))) & 255;
                    assert(selector == trit + 1);
                }
            } else assert(table[j] == iq1s_grid_gpu[j]);
        }
#endif
        ready = true;
    }
    ++table_calls;
    return table;
}
#endif

template<int T, int NE, bool Pair>
static Bits run(void (*fn)(Args, int), const Args& a, int live, bool changed, int extra = 0) {
    constexpr int rw = Pair ? 4 : 2;
    const int blocks = a.n_embd / (kWarps * rw);
    const size_t lanes = size_t(a.n_embd) * (32 / rw);
    trace.clear();
    trace.reserve(lanes * live);
    addends.clear();
    selected = 0;
#ifdef TEST_DOWN293
    permutations = published293 = table_calls = 0;
#endif
    std::fill_n(a.part, size_t(128) * a.n_embd, 9.0f);
    // In persistent mode the first group is empty. The others have an
    // ordinary grid, and the same populated group is selected explicitly.
    gridDim = {blocks + extra, 2};
#ifdef TEST_GRID296
    broadcasts296 = 0;
#endif
    for (blockIdx = {0, 1}; blockIdx.x < gridDim.x; ++blockIdx.x)
        for (threadIdx.x = 0; threadIdx.x < kThreads; ++threadIdx.x) fn(a, 2);
    const int padded = (live + NE - 1) / NE * NE;
#ifdef TEST_DOWN293
    const size_t active = changed && T == kIQ1_S ? lanes : 0;
    size_t fills = active;
#ifdef TEST_GRID296
    const bool eager = active && NE == 4;
    assert(broadcasts296 == (eager ? lanes * (padded / NE) : 0));
    if (eager) {
        fills = size_t(std::min(gridDim.x, 2 * blocks)) * kThreads;
        broadcast_total += broadcasts296;
        empty_fills += fills - active;
    }
#endif
    assert(table_calls == fills && published293 == active * live);
    assert(permutations == active * (padded / NE) * (a.n_ff / 256) * perms_per_subblock);
#endif
    assert(trace.size() == lanes * live && addends.size() == (Pair ? lanes * padded : 0));
    assert(selected == (changed ? lanes * live * (a.n_ff / 256) : 0));
    bool used[128]{};
    for (int i = 0; i < live; ++i) used[a.grp_ptr ? a.grp_ent[2+i] : 1] = true;
    for (int i = 0; i < 128; ++i)
        for (int r = 0; r < a.n_embd; ++r)
            assert(a.part[size_t(i) * a.n_embd + r] == (used[i] ? 0.f : 9.f));
    return std::move(trace);
}

template<int T, int NE>
static void exercise(int width, int rows, int live, int pattern, bool grouped = true) {
    constexpr bool ps = T == kIQ1_S;
    constexpr bool change = NE == 4 || ((NE == 5 || NE == 6) && (!stop272 || ps));
    const int padded = (live + NE - 1) / NE * NE;
    assert(live > 0 && live <= 13 && NE <= 8 && (grouped || live == 1));
    std::mt19937 rng(271 + 97 * T + width + live);
    constexpr int words = Ty<T>::B / 2;
    constexpr int prefix = 16;
    std::vector<uint16_t> weight(prefix + size_t(rows) * (width / 256) * words);
    for (size_t j = prefix; j < weight.size(); ++j) {
        auto v = uint16_t(rng());
        weight[j] = (j-prefix) % words ? v : (v & 0x8000) | (v % 0x3c00);
    }
    std::vector<int4> q(128 * width / 16);
    for (auto& pack : q) {
        std::array<int8_t,16> bytes;
        for (auto& x : bytes) {
            uint32_t v = rng();
            x = pattern == 1 ? (v & 1 ? -128 : 127) : pattern == 2 && (v & 0x700) ? 0 : int8_t(v);
        }
        pack = std::bit_cast<int4>(bytes);
    }
    std::vector<float> d(128 * width / 32), sink(128 * rows);
    for (auto& v : d) v = float(int(rng() % 65536) - 32768) * 0x1p-22f;
    unsigned long long ptr[] = {0, reinterpret_cast<uintptr_t>(weight.data())};
    int groups = 2, starts[] = {2, 2, 2+live};
    int entries[] = {1, 2, 127, 3, 18, 11, 0, 66, 27, 8, 77, 91, 4, 105, 23};
    Args a{};
    if (grouped) {
        a.grp_ptr = ptr;
        a.grp_start = starts;
        a.grp_ent = entries;
        a.n_groups = &groups;
    } else a.plan_ptr = ptr;
    a.tr[2] = prefix * 2;
    a.n_embd = rows;
    a.n_ff = width;
    a.hq = reinterpret_cast<const int8_t*>(q.data());
    a.hd = d.data();
    a.part = sink.data();

    auto ordinary = run<T,NE,false>(control::down_kernel<T,NE,1,false,2,ps,false>, a, live, false);
    auto before = run<T,NE,true>(control::down_kernel<T,NE,1,false,4,ps,true>, a, live, false);
    const auto ordered = addends;
    auto after = run<T,NE,true>(trial::down_kernel<T,NE,1,false,4,ps,true>, a, live, change);
#ifdef TEST_DOWN293
    total_permutations += permutations;
    total_published += published293;
#endif
    assert(before == after && ordered == addends);
    fmas += selected;
#ifdef TEST_GRID296
    if constexpr (ps && NE == 4) {
        // A hole followed by a populated group. Exercise the exact end of
        // the live range and a CTA beyond it. Rows can wrap at gridDim.x.
        const int blocks = rows / (kWarps * 4);
        for (int extra : {blocks, blocks + 1}) {
            auto check = run<T,NE,true>(trial::down_kernel<T,NE,1,false,4,true,true>, a, live, true, extra);
            assert(check == before && addends == ordered);
            ++grid_cases;
        }
        if (grouped) {
            groups = 0;
            table_calls = published293 = broadcasts296 = selected = 0;
            blockIdx = {0, 0};
            for (threadIdx.x = 0; threadIdx.x < kThreads; ++threadIdx.x)
                trial::down_kernel<T,NE,1,false,4,true,true>(a, 2);
            assert(!table_calls && !published293 && !broadcasts296 && !selected && addends == ordered);
            groups = 2;
        }
    }
#endif
    // A matched final sum could still hide swapped partials. Compare both
    // positions with separate 16-lane chains and check every unused slot.
    for (int r = 0; r < rows; ++r)
        for (int l = 0; l < 8; ++l)
            for (int i = 0; i < padded; ++i)
                for (int side : {0,1}) {
                    auto bits = i < live ? ordinary[(r*16+l+8*side)*live+i] : 0u;
                    assert(std::isfinite(std::bit_cast<float>(bits)));
                    assert(addends[(r*8+l)*padded+i][side] == bits);
                    if (i < live) ++partials;
                }
    ++cases;
    merged += after.size();
    if constexpr (change && (stop272 || NE == 6)) {
        if (width == 2304 && live == NE) {
            auto bad = run<T,NE,true>(mutant::down_kernel<T,NE,1,false,4,ps,true>, a, live, true);
            size_t changed = 0;
            for (size_t i = 0; i < bad.size(); ++i) changed += bad[i] != before[i];
            assert(changed && addends != ordered);
            mutations += changed;
        }
    }
}

template<int T, int NE>
static void matrix() {
    for (int width : {256,512,2048,2304,2560})
        for (int n = 1; n <= NE; ++n)
            exercise<T,NE>(width, width == 2304 && n == NE ? 5120 : 64, n, (n + width/256) % 3);
    exercise<T,NE>(2304, 64, 1, 0, false);
    if (stop272) {
        exercise<T,NE>(2304, 5120, 1, 2);
        for (int n : {NE+1, 2*NE-1, 2*NE, 2*NE+1})
            exercise<T,NE>(2304, 64, n, n % 3);
    }
}

int main() {
    for (int t : {kIQ1_S,kIQ1_M,kIQ2_XXS,kIQ2_XS})
        for (int n : {1,2,3,4,5,6,8,16})
            for (bool ps : {false,true})
                for (bool pair : {false,true}) {
                    bool ok = ((t == kIQ1_S && ps) || (t == kIQ2_XXS && !ps)) && n >= 4 && n <= 6 && pair;
                    if (stop272 && t == kIQ2_XXS && n != 4) ok = false;
                    assert(enabled(t,n,1,false,4,ps,pair) == ok);
                    assert(!enabled(t,n,4,false,4,ps,pair) && !enabled(t,n,1,true,4,ps,pair));
                    assert(!enabled(t,n,1,false,2,ps,pair));
                }
    matrix<kIQ1_S,4>(); matrix<kIQ1_S,5>(); matrix<kIQ1_S,6>();
    matrix<kIQ2_XXS,4>(); matrix<kIQ2_XXS,5>(); matrix<kIQ2_XXS,6>();
    exercise<kIQ1_S,1>(2304, 64, 1, 1, false);
    exercise<kIQ2_XXS,8>(2304, 64, 7, 2);
#ifdef TEST_GRID296
    assert(grid_cases && broadcast_total && empty_fills);
    std::printf("PASS  grid296 %zu additional grids, %zu first IDs, %zu empty lane fills\n",
                grid_cases, broadcast_total, empty_fills);
#endif
#ifdef TEST_DOWN293
    assert(total_permutations > 0 && total_published > 0);
    std::printf("PASS  down %u KiB, %zu byte permutations, %zu staged rows in serial lanes\n",
                wide293 ? 16 : 8, total_permutations, total_published);
#endif
    std::printf("PASS  %s %zu cases, %zu selected FMAs, %zu live partials, %zu sums, %zu mutations detected\n",
                stop272 ? "stop272" : "pick271", cases, fmas, partials, merged, mutations);
}
