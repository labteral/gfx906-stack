// Serial CPU check of the pinned grouped down_kernel, supplied by maya_groups153_math.py.
#include "shim.inc"

constexpr int embd = 5120, ff = 2304, nsb = ff / 32, nx = 160, poison = 8 * 8;
static_assert(kWarps == 8 && kThreads == 256 && nx * 32 == embd && Ty<kIQ2_XXS>::B == 66);

static void check(bool ok, const char* what) {
    if (ok) return;
    std::fprintf(stderr, "%s grid=(%d,%d) block=(%d,%d) tid=%d\n", what,
                 gridDim.x, gridDim.y, blockIdx.x, blockIdx.y, threadIdx.x);
    std::exit(1);
}

struct Counts {
    size_t grids{}, blocks{}, tiles{}, entries{}, loads{};
    size_t samples{}, lanes{}, padding{}, scalar{}, changes{};
    unsigned widths{};
};

// For each physical block check the owner and ordinal of every logical tile.
// This also observes ordinary blocks rejected by group() beyond n_groups.
static struct {
    bool math;
    int visits, loads, batches, entries;
} probe;

static void visit(bool ps, int g, int x) {
    const int tile = g * nx + x;
    check(g >= 0 && x >= 0 && x < nx, "tile bounds");
    if (ps)
        check(tile % gridDim.x == blockIdx.x && tile / gridDim.x == probe.visits, "PS mapping");
    else
        check(g == blockIdx.y && x == blockIdx.x, "ordinary mapping");
    ++probe.visits;
}

template<int NE>
static bool batch(const Args& a, int g, int x, const uint8_t* blob, int mm, int ne,
                  const int (&es)[NE], int row, int lane) {
    check(g < *a.n_groups && reinterpret_cast<uintptr_t>(blob) == a.grp_ptr[g], "group pointer");
    check(mm == a.grp_start[g] && ne == a.grp_start[g + 1] - mm && ne > 0 && ne <= NE, "width");
    check(row == x * 32 + threadIdx.x / 8 && lane == threadIdx.x % 8, "row/lane");
    for (int i = 0; i < NE; ++i)
        check(es[i] == (i < ne ? a.grp_ent[mm + i] : poison), "entry mask");
    ++probe.batches;
    probe.entries += ne;
    return probe.math;
}

#define MAYA_USE_HIP 1
#define DS4_TEST_GROUPS153 1
#include "down.inc"

template<int NE, bool PS>
static void run(const Args& a, int groups, bool math) {
    probe = {math, 0, 0, 0, 0};
    down_kernel<kIQ2_XXS, NE, 1, false, 4, PS, true>(a, groups);
    const int live = *a.n_groups * nx;
    const int expected = PS ? live / gridDim.x + (blockIdx.x < live % gridDim.x)
                            : int(blockIdx.y < *a.n_groups);
    check(probe.visits == (PS ? expected : 1) && probe.batches == expected, "tile count");
    check(probe.loads == int(expected != 0), "table load count");
}

template<int NE, bool PS>
static void schedule(const Args& a, int groups, int blocks, Counts& c) {
    gridDim = PS ? Dim{blocks, 1} : Dim{nx, groups};
    threadIdx.x = 0;
    int tiles = 0, entries = 0, loads = 0;
    for (blockIdx.y = 0; blockIdx.y < gridDim.y; ++blockIdx.y)
        for (blockIdx.x = 0; blockIdx.x < gridDim.x; ++blockIdx.x) {
            run<NE, PS>(a, groups, false);
            tiles += probe.batches;
            entries += probe.entries;
            loads += probe.loads;
        }
    check(tiles == *a.n_groups * nx && entries == a.grp_start[*a.n_groups] * nx, "grid totals");
    check(loads == (PS ? min(blocks, tiles) : tiles), "grid loads");
    ++c.grids;
    c.blocks += gridDim.x * gridDim.y;
    c.tiles += tiles;
    c.entries += entries;
    c.loads += loads;
}

// Independently unpack the first and last row of each sampled ordinary tile.
static void oracle(const Args& a, int g, int x, int entry, size_t pair, size_t out) {
    const int row = x * 32 + threadIdx.x / 8;
    const auto* w = reinterpret_cast<const uint8_t*>(a.grp_ptr[g]) + a.tr[2] + row * (ff / 256) * 66;
    const auto* h = reinterpret_cast<const uint8_t*>(a.hq) + entry * ff;
    float sums[2]{};
    for (int kb = threadIdx.x % 8; kb < nsb; kb += 8) {
        const float dot = scalar_dot<kIQ2_XXS>(w + kb / 8 * 66, kb % 8, h + kb * 32);
        float& acc = sums[kb / 8 % 2];
        acc = std::fma(a.hd[entry * nsb + kb], dot, acc);
    }
    for (int side : {0, 1})
        check(addends[pair][side] == std::bit_cast<uint32_t>(sums[side]), "scalar partial");
    check(trace[out] == std::bit_cast<uint32_t>(sums[0] + sums[1]), "scalar merge");
}

template<int NE>
static void compare(const Args& a, int groups, int blocks, int id, Counts& c) {
    // Scatter the ordinary grid onto physical owners, retaining its order.
    std::vector<Dim> tiles;
    for (int g = 0; g < *a.n_groups; ++g)
        for (int x = 0; x < nx; ++x)
            if ((g * nx + x) % blocks == id) tiles.push_back({x, g});

    ++c.samples;
    for (threadIdx.x = 0; threadIdx.x < kThreads; ++threadIdx.x) {
        trace.clear();
        addends.clear();
        gridDim = {nx, groups};
        int prev = 0;
        for (Dim tile : tiles) {
            blockIdx = tile;
            const size_t out = trace.size(), pair = addends.size();
            run<NE, false>(a, groups, true);
            const int start = a.grp_start[tile.y], ne = a.grp_start[tile.y + 1] - start;
            check(trace.size() == out + ne && addends.size() == pair + NE, "ordinary trace length");
            for (int i = 0; i < ne; ++i) {
                check(std::isfinite(std::bit_cast<float>(trace[out + i])), "poisoned output");
                if (threadIdx.x < 8 || threadIdx.x >= kThreads - 8) {
                    oracle(a, tile.y, tile.x, a.grp_ent[start + i], pair + i, out + i);
                    ++c.scalar;
                }
            }
            for (int i = ne; i < NE; ++i)
                check(addends[pair + i] == std::array<uint32_t, 2>{}, "inactive PAIR");
            c.widths |= 1u << ne;
            c.changes += prev && prev != ne;
            prev = ne;
        }
        // One invocation must advance the same thread through all its groups.
        const auto ref = trace;
        const auto pairs = addends;
        trace.clear();
        addends.clear();
        gridDim = {blocks, 1};
        blockIdx = {id, 0};
        run<NE, true>(a, groups, true);
        check(addends == pairs, "PS partial bits");
        check(trace == ref, "PS pre-reduction bits");
        c.lanes += trace.size();
        c.padding += addends.size() - trace.size();
    }
}

template<int NE>
static void windows(int first, int last) {
    Counts c{};
    std::mt19937 rng(153);
    // Distinct, overlapping read-only weight views, shifted by one IQ2 block.
    std::vector<uint16_t> weights(8 + (embd * (ff / 256) + 48) * 33);
    for (size_t j = 8; j < weights.size(); ++j) {
        const uint16_t v = rng();
        weights[j] = (j - 8) % 33 ? v : (v & 0x8000) | (v % 0x3c00);
    }
    std::vector<int4> hq((poison + 1) * ff / 16);
    for (auto& h : hq) h = {int(rng()), int(rng()), int(rng()), int(rng())};
    std::vector<float> hd((poison + 1) * nsb), sink((poison + 1) * embd);
    Args a{};
    a.n_embd = embd;
    a.n_ff = ff;
    a.td = kIQ2_XXS;
    a.tr[2] = 16;
    a.hq = reinterpret_cast<const int8_t*>(hq.data());
    a.hd = hd.data();
    a.part = sink.data();

    for (int t = first; t <= last; ++t) {
        const size_t before = c.changes;
        c.widths = 0;
        const int groups = 6 * t;
        std::vector<int> mixed{t}, dense(groups - 1, 1);
        for (int i = 1; i < t; ++i) mixed.push_back(i);
        dense.back() = 2;
        const std::vector<std::vector<int>> layouts{{}, {t}, {1, t}, mixed, dense};
        for (const auto& widths : layouts) {
            const int active = int(widths.size());
            std::vector<unsigned long long> ptr(groups, 0);
            std::vector<int> start(groups + 1, -1), ent(groups, poison);
            std::fill(hd.begin(), hd.end(), std::numeric_limits<float>::quiet_NaN());
            start[0] = 0;
            for (int g = 0; g < active; ++g) {
                ptr[g] = reinterpret_cast<uintptr_t>(weights.data() + g * 33);
                start[g + 1] = start[g] + widths[g];
            }
            check(active < groups && start[active] <= groups, "invalid fixture");
            for (int j = 0; j < start[active]; ++j) {
                // Six occupied slots per eight-entry token stride, no token repeated in a group.
                ent[j] = (j % t) * 8 + (5 - j / t);
                for (int kb = 0; kb < nsb; ++kb)
                    hd[ent[j] * nsb + kb] = float(1 + rng() % 65535) * 0x1p-22f;
            }
            a.grp_ptr = ptr.data();
            a.grp_start = start.data();
            a.grp_ent = ent.data();
            a.n_groups = &active;
            schedule<NE, false>(a, groups, nx, c);
            // Synthetic physical grid sizes, including many passes, a stride
            // cutting across group boundaries and the full capacity launch.
            for (int blocks : {1, 60, 120, 160, 161, 180, 240, 480, nx * groups}) {
                schedule<NE, true>(a, groups, blocks, c);
                if (blocks == 60 || blocks == 160 || blocks == 161 || blocks == 480)
                    for (int id : {0, blocks - 1}) compare<NE>(a, groups, blocks, id, c);
            }
        }
        check(c.widths == (2u << t) - 2 && c.changes > before, "sample coverage");
    }
    check(c.padding && c.scalar && c.loads < c.blocks, "missing partial, scalar or idle cases");
    std::printf("IQ2_XXS down NE=%d T=%d..%d grids=%zu blocks=%zu tiles=%zu entries=%zu "
                "loads=%zu idle=%zu sampled_blocks=%zu pre_sum=%zu padded_pairs=%zu scalar=%zu width_changes=%zu\n",
                NE, first, last, c.grids, c.blocks, c.tiles, c.entries, c.loads, c.blocks - c.loads, c.samples,
                c.lanes, c.padding, c.scalar, c.changes);
}

int main() {
    windows<4>(2, 4);
    windows<5>(5, 5);
    windows<6>(6, 6);
    windows<8>(5, 8);  // Include the NE=8 fallback when ne56() is off.
}
