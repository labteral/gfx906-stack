// Host fixture for the two complete cpu_experts_iq bodies extracted by maya_cpu_offline.py.
// The synthetic kernels exercise row addresses, slot strides and publication, not GGML accuracy.
#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <numeric>
#include <string>
#include <thread>
#include <vector>
#include "ds4_gguf_cpu.hpp"
#include "ds4_lane_quant.hpp"
#include "ds4_lane_wave.hpp"

namespace maya::ds4 {
namespace os {
void pin_thread(std::thread&, int) { std::abort(); }
using Ranges = std::vector<std::pair<const void*, size_t>>;
void prefetch(const Ranges&) { std::abort(); }
void prefetch_cold(const Ranges& r) { assert(r.empty()); }
}
namespace kernels::cpu { constexpr int kExl3CpuMaxN = 8; }
#include "pool.inc"
constexpr int kWin = 16, kSlots = 128, E0 = 5120, F0 = 2304;
constexpr float sentinel = -123456.f;
const char* ds4_env(const char* key) { return std::getenv(key); }
struct Layer {
    int il = 0, lay[3] = {19, 19, 19};
    std::vector<int> ram;
#ifndef MAYA_REAL_IQ
    std::vector<int> fast;
#endif
};
std::atomic<int> gate_calls{0}, quant_calls{0}, quant_blocks{0}, down_calls{0};
namespace gguf {
int expert_type(const int* layout, int r) { return layout[r]; }
#ifndef MAYA_REAL_IQ
bool iq_cpu_fmt(int tg, int td, int e, int ff, IqCpu& f, std::string&) {
    f.tg = tg;
    f.td = td;
    f.n_embd = e;
    f.n_ff = ff;
    f.gu_row = 50 * (e / 256);
    f.d_row = (td == 16 ? 66 : 50) * (ff / 256);
    f.gu_act = f.d_act = 15;
    f.gu_blk = f.d_blk = 256;
    f.gu_blk_bytes = f.d_blk_bytes = 292;
    f.act_bytes = e / 256 * f.gu_blk_bytes;
    f.h_bytes = ff / 256 * f.d_blk_bytes;
    return true;
}
struct Block { float scale; int8_t qs[256]; int16_t sums[16]; };
static_assert(sizeof(Block) == 292);
void iq_cpu_quant(int act, const float* x, int n, void* dst) {
    assert(act == 15 && n > 0 && n % 256 == 0);
    quant_calls.fetch_add(1, std::memory_order_relaxed);
    quant_blocks.fetch_add(n / 256, std::memory_order_relaxed);
    for (int b = 0; b < n / 256; ++b, x += 256) {
        Block block{};
        float peak = 0;
        for (int i = 0; i < 256; ++i) peak = std::max(peak, std::abs(x[i]));
        block.scale = peak / 127;
        if (peak > 0)
            for (int i = 0; i < 256; ++i) {
                block.qs[i] = (int8_t)std::round(x[i] / block.scale);
                block.sums[i / 16] += block.qs[i];
            }
        std::memcpy(static_cast<uint8_t*>(dst) + b * sizeof(Block), &block, sizeof(Block));
    }
}
void iq_cpu_gate_up(const IqCpu& f, const uint8_t* g, const uint8_t* u, const void* const* act,
                    int nt, float* const* h, int r0, int r1, float limit) {
    gate_calls.fetch_add(1, std::memory_order_relaxed);
    assert(r1 > r0 && r1 - r0 <= 64 && 0 < nt && nt <= kMxCpuMaxN);
    for (int t = 0; t < nt; ++t) {
        const auto* x = static_cast<const uint8_t*>(act[t]);
        for (int r = r0; r < r1; ++r) {
            const size_t j = r * f.gu_row;
            // Relative row within a 64-row band is invariant under 256-row rebasing.
            const int a = int(x[(r % 64) * 13 + 4]) - 128;
            float v = (int(g[j]) - 128 + a) / 64.f;
            float w = (int(u[j + f.gu_row - 1]) - 128 - a) / 64.f;
            if (limit > 0) v = std::min(v, limit), w = std::clamp(w, -limit, limit);
            h[t][r] = (v / (1.f + std::exp(-v))) * w;
        }
    }
}
void iq_cpu_down(const IqCpu& f, const uint8_t* d, const void* const* act,
                 int nt, float* const* out, int r0, int r1) {
    down_calls.fetch_add(1, std::memory_order_relaxed);
    for (int t = 0; t < nt; ++t) {
        const auto* h = static_cast<const uint8_t*>(act[t]);
        uint32_t mix = 1;
        // Every consumer samples each block. The post-join comparison checks every byte.
        for (size_t j = 0; j < f.h_bytes; j += sizeof(Block))
            mix = mix * 33u + h[j + (r0 / 8) % sizeof(Block)];
        for (int r = r0; r < r1; ++r)
            out[t][r] = float((mix ^ (r * 65537u) ^ d[r * f.d_row]) & 0x00ffffffu);
    }
}
#endif
template<class... T> void gg_fast_gate_up(T...) { std::abort(); }
template<class... T> void gg_fast_down(T...) { std::abort(); }
}
namespace gg = gguf;

struct Engine {
    std::vector<Pool*> pools;
    int NH = 1;
    std::atomic<uint64_t> cpu_job_ns[4]{}, cpu_job_n[4]{};
#include "common.inc"
};
struct Host : Engine {
    using Ent = LaneEnt;
    struct { int dim = E0, ff = F0, nl = 40, n_mtp = 3; float lim = 0; } g;
    struct { int seqs = 1; } o;
    std::vector<int> devs{0};
    std::mutex lane_mu;
    void* fast_map = nullptr;
    int fast_calls = 0, kFastOwnLow = 0, jobs = 0;
    std::vector<float> c_xh, c_xhd, c_yd;
    void fast_room_locked(int, int) { std::abort(); }
    bool lane_par_layer(const Layer&) { return false; }
    template<class... T> void cpu_experts_par(const T&...) { std::abort(); }
    const uint8_t* fast_mat(const Layer&, int, int) { return nullptr; }
    const uint8_t* mx_mat(const Layer&, int, int) { std::abort(); }
    size_t mx_part_bytes(const Layer&, int) { std::abort(); }
    const uint8_t* ent_part(const Layer&, const Ent& en, int r, int node) {
        const size_t row = r == 2 ? g.dim / NH : g.ff / NH;
        const size_t stride = r == 2 ? (g.ff / 256) * down_size : (g.dim / 256) * 50;
        return en.src[r] + node * row * stride;
    }
    int down_size = 50;
    void run_nodes(int n, const std::function<void(int)>* f) {
        jobs += n * NH;
        Engine::run_nodes(n, f);
    }
};
struct Original : Host {
#include "original.inc"
};
struct Variant : Host {
#include "variant.inc"
};

bool same(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && !std::memcmp(a.data(), b.data(), a.size() * sizeof(float));
}

#ifdef MAYA_REAL_IQ
}  // namespace maya::ds4
#else
struct Stats {
    int cases = 0, fused = 0, entries = 0, slots = 0, before = 0, after = 0;
    int gates[2]{}, quants[2]{};
    void print() const {
        std::printf("%d %d %d %d %d %d %d %d %d %d\n", cases, fused, entries, slots,
                    before, after, gates[0], gates[1], quants[0], quants[1]);
    }
};
struct Fixture {
    // Shared, immutable and deliberately unaligned synthetic matrices with per-expert offsets.
    std::vector<uint8_t> weights = std::vector<uint8_t>(4 * 1024 * 1024);
    static constexpr int stride = E0 + 17;
    std::vector<float> x = std::vector<float>((kWin + 1) * stride);
    Fixture() {
        uint32_t s = 31;
        for (auto& v : weights) v = (s = s * 1664525u + 1013904223u) >> 24;
        for (auto& v : x) v = (int((s = s * 1664525u + 1013904223u) >> 16) - 32768) / 8192.f;
        std::fill_n(x.begin(), stride, 0.f);
    }
    void test(Stats& totals, Pool& main, Pool& other, int ne, int width, int seed,
              bool expect, const std::string& guard = "") {
        Original a;
        Variant b;
        Layer l;
        const int nh = guard == "numa" ? 2 : 1;
        if (guard == "fast") l.fast.assign(384, -1);
        if (guard == "up") l.lay[1] = 16;
        if (guard == "gate") l.lay[0] = l.lay[1] = 16;
        l.lay[2] = guard == "down" ? 22 : (seed % 2 ? 19 : 16);
        std::vector<LaneEnt> ents(ne);
        std::vector<int> order(ne);
        int slots = 0;
        for (int j = 0; j < ne; ++j) {
            auto& e = ents[j];
            e.e = (seed + j * 7) % 384;
            e.slot0 = slots;
            e.n = 1 + (seed + j * 3) % width;
            for (int i = 0; i < e.n; ++i) e.tok[i] = (seed + j + 5 * i) % kWin;
            if (guard == "split" && j < 2) {
                e.e = seed;
                e.n = 8;
                for (int i = 0; i < 8; ++i) e.tok[i] = j * 8 + i;
            }
            for (int r = 0; r < 3; ++r) e.src[r] = weights.data() + e.e * 37 + 1 + r * 7919;
            slots += e.n;
            order[j] = ne - j - 1;
        }
        assert(slots <= kSlots);
        if (guard == "extra") ents.back().tok[0] = kWin;
        const int* ord = seed % 3 == 0 ? order.data() : nullptr;
        int blocks[2], downs[2];
        auto execute = [&](auto& m, int k) {
            m.NH = nh;
            m.pools = {&main, &other};
            m.g.lim = seed % 3 ? 1.5f : 0.f;
            if (guard == "ff") m.g.ff -= 256;
            if (guard == "dim") m.g.dim -= 256;
            m.down_size = l.lay[2] == 16 ? 66 : 50;
            m.c_xh.assign((kWin + slots + 1) * m.g.dim, sentinel);
            m.c_xhd.assign((slots + 1) * m.g.ff, sentinel);
            m.c_yd.assign((slots + 1) * m.g.dim, sentinel);
            gate_calls = quant_calls = quant_blocks = down_calls = 0;
            m.cpu_experts_iq(l, x.data(), ents, stride, ord);
            totals.gates[k] += gate_calls.load();
            totals.quants[k] += quant_calls.load();
            blocks[k] = quant_blocks.load();
            downs[k] = down_calls.load();
            assert(std::find(m.c_yd.begin(), m.c_yd.end(), sentinel) == m.c_yd.begin() + slots * m.g.dim);
            assert(std::all_of(m.c_yd.end() - m.g.dim, m.c_yd.end(), [](float v) { return v == sentinel; }));
        };
        execute(a, 0);
        execute(b, 1);
        assert(same(a.c_xh, b.c_xh) && same(a.c_yd, b.c_yd));
        assert(blocks[0] == blocks[1] && downs[0] == downs[1] && totals.gates[0] == totals.gates[1]);
        assert(a.jobs - b.jobs == (expect ? 28 * ne : 0));
        if (expect && !std::getenv("DS4_CPU_FLOW_CHECK"))
            assert(std::all_of(b.c_xhd.begin(), b.c_xhd.end(), [](float v) { return v == sentinel; }));
        else assert(same(a.c_xhd, b.c_xhd));
        ++totals.cases;
        if (expect) ++totals.fused, totals.entries += ne, totals.slots += slots;
        totals.before += a.jobs;
        totals.after += b.jobs;
    }
};
}  // namespace maya::ds4

int main(int argc, char** argv) {
    using namespace maya::ds4;
    assert(argc == 2);
    const std::string mode = argv[1];
    const bool active = mode == "serial" || mode == "queued" || mode == "parallel" || mode == "flow_check";
    Fixture fixture;
    Stats totals;
    Pool other(1);
    if (mode == "out_of_window") {
        Pool primary(3);
        fixture.test(totals, primary, other, 5, 3, 8, false, "extra");
        return 0;
    }
    for (int workers : {15, 4, 1}) {
        Pool primary(workers - 1);
        fixture.test(totals, primary, other, 4, 8, 3, active);
        if (!active) break;
        for (int ne : {1, 2, 3, 4, 5, 6, 8, 12, 16}) {
            for (int seed = 1; seed <= 4; ++seed) {
                int width = seed == 1 ? 1 : seed == 2 ? 2 : 8;
                fixture.test(totals, primary, other, ne, width, seed, ne * 9 >= 2 * workers);
            }
        }
        if (workers == 4) fixture.test(totals, primary, other, 128, 1, 2, true);
        fixture.test(totals, primary, other, 5, 3, 8, true, "split");
        for (const char* g : {"numa", "fast", "up", "gate", "down", "ff", "dim"})
            fixture.test(totals, primary, other, 5, 3, 8, false, g);
    }
    assert(totals.quants[1] - totals.quants[0] == 8 * totals.slots);
    totals.print();
}
#endif
