// Built by maya_iq1_bench.py. The support includes Maya's real AVX2 dispatchers.
#include <atomic>
#include <barrier>
#include <chrono>
#include <memory>
#include <mutex>
#include <thread>
#if defined(MAYA_SIMD_DELTA) && defined(MAYA_UNTIMED)
static thread_local int delta_hits[2];
#endif
#include "support.inc"

#ifdef MAYA_SIMD_DELTA
#ifdef MAYA_EMULATE
namespace emu {
inline __m128 _mm_cvtepi32_ps(__m128i x) {
    const auto v = as<int32_t>(x);
    return {float(v[0]), float(v[1]), float(v[2]), float(v[3])};
}
#endif
#define DS4_TEST_IQ1_SINGLE 1
namespace simd_delta {
#include "simd.inc"
}
#undef DS4_TEST_IQ1_SINGLE
#ifdef MAYA_EMULATE
}  // namespace emu
namespace simd_delta = emu::simd_delta;
#endif
namespace baseline = enabled;
namespace variant = simd_delta;
constexpr auto variant_name = "simd_delta";
#elif defined(MAYA_PAIR248)
namespace baseline = original;
namespace variant = pair248;
#if DS4_TEST_INDEX259 == 1
constexpr auto variant_name = "index259";
#elif DS4_TEST_STAGE251 == 1
constexpr auto variant_name = "stage251";
#else
constexpr auto variant_name = "pair248";
#endif
#elif defined(MAYA_PLANES232)
namespace baseline = original;
namespace variant = planes232;
#if defined(MAYA_TRIT281)
constexpr auto variant_name = "trit281";
#elif defined(MAYA_LINE246)
constexpr auto variant_name = "line246";
#elif defined(MAYA_PACK237)
constexpr auto variant_name = "pack237";
#elif defined(MAYA_TILE236)
constexpr auto variant_name = "tile236";
#else
constexpr auto variant_name = "planes232";
#endif
#else
namespace baseline = original;
namespace variant = enabled;
constexpr auto variant_name = "scaled";
#endif

namespace {
using Kernel = decltype(&original::iq1s_rows_n);
constexpr int band = 64;
#ifdef MAYA_UNTIMED
constexpr int passes = 2;
#else
constexpr int passes = 32;
#endif

struct Batch {
    const int nb, rows;
    std::vector<block_iq1_s> w;
    std::vector<block_q8_K> y;
    std::vector<float> expected, out;
#ifdef MAYA_PLANES232
    std::unique_ptr<planes232::Bank> bank;
#endif

    explicit Batch(int blocks)
        : nb(blocks), rows(nb == 9 ? 5120 : 2304), w(passes * rows * nb), y(passes * nb),
          expected(passes * rows), out(expected.size()) {
        // One deterministic RNG stream across the entire bank, including the activations.
        const Case shape{"xs", 1, nb, 0, passes * rows, 0};
        fill(shape, w, y);
#ifdef MAYA_PLANES232
        bank=std::make_unique<planes232::Bank>(w);
#endif
        for (int i = 0; i < passes * rows; ++i) {
            expected[i] = reference(&w[i * nb], &y[(i / rows) * nb], nb, 3);
            if (!std::isfinite(expected[i])) fail(shape, "nonfinite reference", 3, 0, i);
        }
    }

    void job(Kernel kernel, bool rotate, int j) {
        const int offset = j * band;
        const int matrix = rotate ? offset / rows : 0;
        const int first = offset % rows;
        const void* input = &y[matrix * nb];
        float* output = &out[offset];  // distinct even for repeated hot passes
#ifdef MAYA_EMULATE
        // The existing scalar shim has process-wide instrumentation.
        static std::mutex lock;
        std::lock_guard guard(lock);
        emu::lanes.clear();
        emu::widenings = 0;
#endif
#if defined(MAYA_SIMD_DELTA) && defined(MAYA_UNTIMED)
        delta_hits[0] = delta_hits[1] = 0;
#endif
        const int base=matrix*rows*nb;
        const uint8_t* weights=reinterpret_cast<const uint8_t*>(&w[base]);
#if defined(MAYA_PAIR248) && defined(MAYA_UNTIMED)
        pair248::blocks_read=0;
#endif
#ifdef MAYA_PLANES232
        const auto view=bank->at(base);
        const bool packed=kernel==variant::iq1s_rows_n;
        if (packed) weights=reinterpret_cast<const uint8_t*>(&view);
#ifdef MAYA_UNTIMED
        planes232::blocks_read=0;
#endif
#endif
        kernel(weights, nb * sizeof(w[0]), nb * QK_K, &input, 1, &output, first, first + band);
#if defined(MAYA_PAIR248) && defined(MAYA_UNTIMED)
        if (pair248::blocks_read!=(kernel==variant::iq1s_rows_n ? size_t(band*nb) : 0)) std::abort();
#endif
#if defined(MAYA_PLANES232) && defined(MAYA_UNTIMED)
        if (planes232::blocks_read!=(packed ? size_t(band*nb) : 0)) std::abort();
#endif
#if defined(MAYA_SIMD_DELTA) && defined(MAYA_UNTIMED)
        const bool simd = kernel == variant::iq1s_rows_n;
        if (delta_hits[simd] != band * nb || delta_hits[!simd] != 0) {
            std::fprintf(stderr, "wrong delta dispatch nb=%d simd=%d scalar_hits=%d simd_hits=%d\n",
                         nb, simd, delta_hits[0], delta_hits[1]);
            std::exit(1);
        }
#endif
#ifdef MAYA_EMULATE
        if (emu::widenings != size_t(band * nb * (kernel == original::iq1s_rows_n ? 8 : 1)))
            std::abort();
#endif
    }

    void verify(Kernel kernel, bool rotate) const {
        for (int pass = 0; pass < passes; ++pass) {
            const float* ref = &expected[rotate ? pass * rows : 0];
            const float* got = &out[pass * rows];
            if (std::memcmp(ref, got, rows * sizeof(float)) != 0) {
                int r = 0;
                while (r < rows && std::memcmp(ref + r, got + r, sizeof(float)) == 0) ++r;
                std::fprintf(stderr, "mismatch nb=%d rotating=%d %s=%d pass=%d row=%d\n",
                             nb, rotate, variant_name, kernel == variant::iq1s_rows_n, pass, r);
                std::exit(1);
            }
        }
    }
};

// The caller is worker zero. A first job per worker warms each specialization's
// thread-local storage. The remaining jobs share one queue over all passes.
class Team {
    const int count;
    std::barrier<> gate;
    std::vector<std::thread> peers;
    std::atomic<int> next{0};
    Batch* batch = nullptr;
    Kernel kernel = nullptr;
    bool rotate = false;

    bool work(int id) {
        gate.arrive_and_wait();
        if (!kernel) return false;
        const int jobs = passes * batch->rows / band;
        for (int j = id; j < jobs; j = next.fetch_add(1, std::memory_order_relaxed))
            batch->job(kernel, rotate, j);
        gate.arrive_and_wait();
        return true;
    }

public:
    explicit Team(int n) : count(n), gate(n) {
        for (int id = 1; id < n; ++id)
            peers.emplace_back([this, id] { while (work(id)) {} });
    }
    ~Team() {
        kernel = nullptr;
        gate.arrive_and_wait();
        for (auto& t : peers) t.join();
    }

    long long leg(Batch& b, Kernel fn, bool rotating) {
        batch = &b;
        kernel = fn;
        rotate = rotating;
        next.store(count, std::memory_order_relaxed);
        std::fill(b.out.begin(), b.out.end(), std::numeric_limits<float>::quiet_NaN());
#ifndef MAYA_UNTIMED
        using Clock = std::chrono::steady_clock;
        const auto start = Clock::now();
#endif
        work(0);
#ifndef MAYA_UNTIMED
        const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start);
#endif
        b.verify(fn, rotating);
#ifdef MAYA_UNTIMED
        return 0;
#else
        return elapsed.count();
#endif
    }
};
}  // namespace

int main(int argc, char** argv) {
    if (argc != 3 || (std::string_view(argv[2]) != "1" && std::string_view(argv[2]) != "15")) return 2;
#ifdef MAYA_UNTIMED
    if (std::string_view(argv[1]) != "--check") return 2;
#else
    if (std::string_view(argv[1]) != "--run-native") return 2;
#endif
#ifndef MAYA_EMULATE
    if (!supported()) {
        std::fprintf(stderr, "Requires AVX2, FMA, F16C and OS YMM support\n");
        return 77;
    }
#endif
    baseline::g_iq1_fma = 3;
    variant::g_iq1_fma = 3;
    Team team(std::atoi(argv[2]));
    for (int nb : {9, 20}) {
        Batch data(nb);
        for (bool rotate : {false, true}) {
            auto control = [&] { return team.leg(data, baseline::iq1s_rows_n, rotate); };
            auto candidate = [&] { return team.leg(data, variant::iq1s_rows_n, rotate); };
            control();
            candidate();
            control();
#ifndef MAYA_UNTIMED
            for (int round = 1; round <= 9; ++round) {
                const auto before = control();
                const auto trial = candidate();
                const auto after = control();
                std::printf("%d,%d,%d,%d,%d,%lld,%lld,%lld\n", nb, data.rows, rotate, passes,
                            round, before, trial, after);
            }
#else
            std::printf("%d,%d,%d,%d\n", nb, data.rows, rotate, passes);
#endif
        }
    }
}
