// Use Maya's real IQ projections and ggml's Q8_K quantizer with generated finite scales.
#define MAYA_REAL_IQ
#include "maya_cpu_offline.cpp"
#ifdef NDEBUG
#error "The parity checks require assertions."
#endif

// This counter is linked only into the comparison executable. Startup checks
// use eight blocks and must not count as a real gate, up or down operation.
static std::atomic<long long> gate_up_rows{0}, down_rows{0};
static std::FILE* snapshot;
void iq1_record(int blocks, int count) {
    if (blocks == 20) gate_up_rows.fetch_add(count, std::memory_order_relaxed);
    if (blocks == 9) down_rows.fetch_add(count, std::memory_order_relaxed);
}

namespace maya::ds4 {
struct Native {
    static constexpr int stride = E0 + 16, ne = 4;
    uint32_t state = 0x128191u;
    uint32_t next() { return state = state * 1664525u + 1013904223u; }
    std::vector<uint8_t> matrices[ne][3];
    std::vector<float> x = std::vector<float>(kWin * stride);
    int slots_checked = 0, outputs = 0, cases = 0, saved = 0;

    // Both IQ1_S and IQ2_XXS start with a binary16 scale. The remaining fields are packed indices.
    explicit Native(int td) {
        for (auto& v : x) v = (int(next() >> 16) - 32768) / 32768.f;
        std::fill_n(x.begin(), stride, 0.f);
        for (auto& expert : matrices) {
            for (int r = 0; r < 3; ++r) {
                size_t block = r == 2 && td == 16 ? 66 : 50;
                auto& w = expert[r];
                w.resize(size_t(E0) * F0 / 256 * block);
                for (auto& byte : w) byte = next() >> 24;
                for (size_t j = 0; j < w.size(); j += block) {
                    const uint16_t scale = 0x1400u + (next() >> 21);
                    std::memcpy(&w[j], &scale, sizeof(scale));
                }
            }
        }
    }

    void test(int td, int width, Pool& primary) {
        Original a;
        Variant b;
        Layer l;
        l.lay[2] = td;
        std::vector<LaneEnt> ents(ne);
        int slots = 0, order[ne];
        for (int j = 0; j < ne; ++j) {
            auto& e = ents[j];
            e.e = j;
            e.slot0 = slots;
            e.n = width == 3 ? 1 + j % 3 : width;
            for (int i = 0; i < e.n; ++i) e.tok[i] = (j + i * 5) % kWin;
            for (int r = 0; r < 3; ++r) e.src[r] = matrices[j][r].data();
            slots += e.n;
            order[j] = ne - j - 1;
        }
        auto run = [&](auto& m) {
            m.pools = {&primary};
            m.g.lim = width == 3 ? 0.f : 1.5f;
            m.down_size = td == 16 ? 66 : 50;
            m.c_xh.assign((kWin + slots + 1) * E0, sentinel);
            m.c_xhd.assign((slots + 1) * F0, sentinel);
            m.c_yd.assign((slots + 1) * E0, sentinel);
            m.cpu_experts_iq(l, x.data(), ents, stride, width == 3 ? nullptr : order);
        };
        run(a);
        run(b);
#ifdef CHECK_QUEUE169
        assert(a.jobs - b.jobs == (primary.size() == 15 ? ne : 0));
        assert(same(a.c_xhd, b.c_xhd));
#else
        assert(a.jobs - b.jobs == 28 * ne);
        assert(std::all_of(b.c_xhd.begin(), b.c_xhd.end(), [](float v) { return v == sentinel; }));
#endif
        assert(same(a.c_xh, b.c_xh) && same(a.c_yd, b.c_yd));
        for (const auto& e : ents) {
            for (int i = 0; i < e.n; ++i) {
                auto p = b.c_yd.begin() + (e.slot0 + i) * E0;
                assert(std::all_of(p, p + E0, [](float v) { return std::isfinite(v) && v != sentinel; }));
                assert(std::any_of(p, p + E0, [](float v) { return v != 0.f; }) == (e.tok[i] != 0));
                auto h = b.c_xh.begin() + (kWin + e.slot0 + i) * E0;
                static_assert(9 * 292 % sizeof(float) == 0);
                assert(std::all_of(h + 9 * 292 / sizeof(float), h + E0, [](float v) { return v == sentinel; }));
            }
        }
        for (auto* buf : {&b.c_yd, &b.c_xh})
            assert(std::all_of(buf->end() - E0, buf->end(), [](float v) { return v == sentinel; }));
        if (snapshot) {
            const size_t count = (size_t)slots * E0;
            assert(std::fwrite(b.c_yd.data(), sizeof(float), count, snapshot) == count);
            for (int i = 0; i < slots; ++i) {
                const auto* q = b.c_xh.data() + (kWin + i) * E0;
                assert(std::fwrite(q, 292, 9, snapshot) == 9);
            }
        }
        ++cases;
        slots_checked += slots;
        outputs += slots * E0;
        saved += a.jobs - b.jobs;
    }
};
}  // namespace maya::ds4

int main(int argc, char** argv) {
    using namespace maya::ds4;
    assert(argc == 1 || argc == 2);
    bool selected = false;
    if (argc == 2) {
        gg::iq_cpu_iq1s_rows(true);
        selected = gg::iq_cpu_own_rows(19);
        snapshot = std::fopen(argv[1], "wb");
        assert(snapshot);
    }
    for (int td : {19, 16}) {
        Native data(td);
        for (int workers : {1, 4, 15}) {
            Pool primary(workers - 1);
            for (int width : {1, 3, 8}) data.test(td, width, primary);
        }
        std::printf("%d,%d,%d,%d,%d\n", td, data.cases, data.slots_checked, data.outputs, data.saved);
    }
    if (snapshot) {
        assert(std::fclose(snapshot) == 0);
        std::printf("dispatch,%d,%lld,%lld\n", int(selected), gate_up_rows.load(), down_rows.load());
    }
}
