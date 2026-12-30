// CPU fixture for the actual host functions extracted by maya_buffers.py.
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#ifdef NDEBUG
#error The allocation and dispatch checks require assertions
#endif

#define __HIP_PLATFORM_AMD__ 1
#define MAYA_USE_HIP 1
#define MAYA_HAS_WMMA 0
#define DS4_IQ_PERSIST_BUILD 0
using cudaStream_t = unsigned;
constexpr int cudaSuccess = 0;
constexpr size_t MiB = 1u << 20;
int device = 0, errors = 0, attempt = 0, reject = 0, bad_free = 0, frees = 0;
bool poison = false;
std::map<void*, size_t> live;
std::vector<void*> owned;

int cudaGetDevice(int* d) { *d = device; return device < 0; }
template<class T> int cudaMalloc(T** out, size_t n) {
    if (++attempt == reject) {
        alignas(256) static unsigned char invalid[256];
        *out = poison ? reinterpret_cast<T*>(invalid) : nullptr;
        return 1;
    }
    void* p = std::malloc(n);
    assert(p && live.emplace(p, n).second);
    owned.push_back(p);
    *out = static_cast<T*>(p);
    return cudaSuccess;
}
int cudaFree(void* p) {
    assert(p && live.count(p) && !owned.empty() && owned.back() == p);
    owned.pop_back();
    if (++frees == bad_free) return 1;
    live.erase(p);
    std::free(p);
    return cudaSuccess;
}
void fail(const char*) { ++errors; }
void reset_allocations() {
    // Drop the mock driver's state only after inspecting outstanding ownership.
    for (auto [p, n] : live) std::free(p);
    live.clear();
    owned.clear();
    attempt = reject = frees = bad_free = errors = 0;
}
size_t bytes() {
    size_t n = 0;
    for (auto entry : live) n += entry.second;
    return n;
}

struct dim3 { unsigned x, y; dim3(unsigned a, unsigned b) : x(a), y(b) {} };
struct SetK { int skip_le; };
int tiles, light, lmax, width;
int8_t* q;
float* scales;
void clear_launch() {
    tiles = -1;
    light = lmax = width = 0;
    q = nullptr;
    scales = nullptr;
}
void check(const char*) {}
struct Quant {};
constexpr Quant light_q8_kernel{};
template<int T, int NE, bool GU, int EPI> constexpr int light_kernel = NE;
void pdl_launch(Quant, dim3 grid, int, int, cudaStream_t, const float*, const uint16_t*, const int*, int,
                int k, const int*, int, int cap, int8_t* xq, float* xd) {
    assert(!q && xq && xd && grid.y > 0 && grid.x == (k / 32u + 7) / 8);
    lmax = cap;
    width = k;
    q = xq;
    scales = xd;
}
template<class A>
void pdl_launch(int lanes, dim3 grid, int, int, cudaStream_t, const A& a, const int8_t* xq, const float* xd) {
    assert(!light && q == xq && scales == xd && grid.y == unsigned(a.n_exp));
    light = lanes;
}

#include "buffers.inc"

iq::SetArgs xs() {
    iq::SetArgs a;
    a.n_embd = 5120;
    a.n_ff = 2304;
    a.n_exp = 384;
    a.max_rows = 16;
    a.tg = iq::kIQ1_S;
    a.td = iq::kIQ2_XXS;
    return a;
}
bool launch(const iq::SetArgs& a, bool gu, cudaStream_t s) {
    clear_launch();
    return gu ? iq::light_gate_up(a, s) : iq::light_down(a, s);
}
void addresses(size_t n) {
    // Write every 32-value block, with distinct scales, then read the same two 16-byte chunks.
    for (size_t block = 0; block < n / 32; ++block) {
        std::memset(q + block * 32, int(block % 127), 32);
        scales[block] = float(block + 1);
    }
    size_t count = 0;
    for (int e = 0; e < 384; ++e)
        for (int i = 0; i < iq::kLightRows; ++i)
            for (int kb = 0; kb < width / 32; ++kb) {
                size_t base = (size_t(e) * iq::kLightRows + i) * width + kb * 32;
                assert(base == count * 32 && base + 31 < n);
                for (int j = 0; j < 32; ++j) assert(q[base + j] == int(count % 127));
                assert(scales[count] == float(count + 1));
                ++count;
            }
    assert(count * 32 == n);
}
void check_light(bool disabled) {
    auto a = xs();
    constexpr size_t n = 384 * 16 * 5120;
    constexpr size_t compact = n + n / 32 * sizeof(float);
    static_assert(compact == 35389440);
#if DS4_TEST_LIGHT223
    constexpr bool trial = true;
#else
    constexpr bool trial = false;
#endif
    if (disabled) {
        assert(!launch(a, true, 0) && !q && bytes() == (trial ? 0 : 72 * MiB));
        std::printf("disabled direct_call_bytes=%zu\n", bytes());
        return;
    }
    device = -1;
    assert(!launch(a, true, 0) && !q && !attempt);
    device = 0;
    reject = trial ? 1 : 2;
    poison = trial;
    assert(!launch(a, true, 0) && !q && bytes() == (trial ? 0 : 64 * MiB));
    const size_t retained = bytes();
    reject = 0;
    const int before = attempt;
    // The narrower projection can be the first call.
    assert(launch(a, false, 0) && width == 2304 && light == 16);
    const auto base = q;
    const auto factors = scales;
    const size_t cost = bytes();
    const int calls = attempt - before;
    assert(cost == (trial ? compact : 72 * MiB) && calls == (trial ? 1 : 2));
    if (trial) assert(reinterpret_cast<int8_t*>(scales) == q + n && live.at(base) == compact);
    else assert(live.at(base) == 64 * MiB && live.at(factors) == 8 * MiB);
    addresses(384 * 16 * width);
    for (int down : {iq::kIQ1_S, iq::kIQ2_XXS})
        for (int groups = 1; groups <= 384; ++groups)
            for (bool gu : {true, false}) {
                a.td = down;
                a.n_exp = groups;
                assert(launch(a, gu, 0) && q == base && scales == factors && light == 16);
                assert(width == (gu ? 5120 : 2304) && size_t(groups) * 16 * width <= n);
            }
    assert(launch(a, true, 0) && attempt == before + calls && bytes() == cost);
    addresses(n);
    if (trial) {
        assert(launch(a, true, 1) && q != base);
        const auto second = q;
        device = 1;
        assert(launch(a, false, 0) && q != base && q != second && bytes() == 3 * compact);
        device = 0;
        // A non-XS call must use the original pool and leave the compact addresses unchanged.
        for (int j = 0; j < 7; ++j) {
            auto other = a;
            if (j == 0) other.n_exp = 385;
            if (j == 1) other.n_exp = 512;
            if (j == 2) other.n_embd = 8192;
            if (j == 3) other.n_ff = 4096;
            if (j == 4) other.tg = iq::kIQ3_S;
            if (j == 5) other.td = iq::kIQ4_XS;
            if (j == 6) other.act = iq::kActOai;
            assert(launch(other, false, 0) && q != base && live.at(q) == 64 * MiB);
            assert(launch(a, true, 0) && q == base && scales == factors);
        }
        a.n_exp = 513;
        assert(!launch(a, true, 0) && !q && bytes() == 3 * compact + 72 * MiB);
    }
    std::printf("light bytes=%zu calls=%d retained_after_failure=%zu cases=1536 values=%zu\n",
                cost, calls, retained, n + size_t(384) * 16 * 2304);
}

void check_scratch() {
    constexpr size_t lens[] = {262144, 131072, 16384, 1048576, 131072, 4194304, 524288};
    size_t total = 0, prior = 0, worst = 0;
    for (auto n : lens) total += n;
    device = -1;
    assert(!scratch(0) && !attempt);
    device = 0;
    poison = true;
    for (int j = 1; j <= 7; ++j) {
        reject = j;
        assert(!scratch(0) && errors == 1 && g_scratch.empty() && attempt == j);
#if DS4_TEST_SCRATCH224
        assert(bytes() == 0 && frees == j - 1);
#else
        assert(bytes() == prior && frees == 0);
#endif
        worst = std::max(worst, bytes());
        prior += lens[j-1];
        const size_t leaked = bytes();
        reject = 0;
        Scratch* sc = scratch(0);
        assert(sc && bytes() == total + leaked && attempt == j + 7);
        void* p[] = {sc->part, sc->xq, sc->xd, sc->hq, sc->hd, sc->mq, sc->md};
        for (int i = 0; i < 7; ++i) assert(live.at(p[i]) == lens[i]);
        assert(scratch(0) == sc && attempt == j + 7);
        g_scratch.clear();
        reset_allocations();
    }
#if DS4_TEST_SCRATCH224
    for (int j = 1; j <= 6; ++j) {
        reject = 7;
        bad_free = j;
        assert(!scratch(0) && g_scratch.empty() && errors == 2 && frees == 6);
        assert(live.size() == 1 && bytes() == lens[6 - j]);
        reset_allocations();
    }
    for (int j = 1; j <= 96; ++j) {
        reject = attempt + 7;
        assert(!scratch(0) && live.empty() && frees == 6*j && errors == j);
    }
    reset_allocations();
#endif
    Scratch* a = scratch(0);
    Scratch* b = scratch(1);
    device = 1;
    Scratch* c = scratch(0);
    assert(a && b && c && a != b && b != c && a != c && attempt == 21 && bytes() == total * 3);
    std::printf("scratch bytes=%zu worst_retained=%zu injection_points=7\n", total, worst);
}

void check_rows(const std::string& mode) {
    auto sa = xs();
    sa.n_exp = 2;
    const int limit = mode == "rows" ? std::atoi(std::getenv("DS4_IQ_LIGHT_MAX")) :
                      mode == "off" ? 0 : 16;
    int pairs = 0, missed = 0, duplicated = 0;
    // Include both the single largest group and smaller groups sharing its set.
    for (auto fn : {mx_gate_up, mx_down}) {
        for (int largest = 1; largest <= 64; ++largest) {
            sa.max_rows = largest;
            clear_launch();
            fn(sa, 0);
            const int cap = mode == "fast" && largest >= 32 ? 4 : limit;
            assert(lmax == cap);
            for (int rows = 1; rows <= largest; ++rows) {
                const bool small = rows <= light;
                const bool tiled = tiles >= 0 && rows > tiles;
                if (small) assert(rows <= lmax && q && scales);
                missed += !small && !tiled;
                duplicated += small && tiled;
                ++pairs;
            }
        }
        // A failed light allocation leaves all groups to the tiles.
        reject = attempt + 1;
        clear_launch();
        fn(sa, 1 + attempt);
        assert(!q && light == 0 && tiles == 0);
        reject = 0;
    }
    assert(pairs == 4160 && duplicated == 0);
#if DS4_TEST_LIMIT225
    assert(missed == 0);
#else
    const int expected = mode == "fast" ? 792 : limit == 4 ? 1308 : limit == 8 ? 840 : 0;
    assert(missed == expected);
#endif
    std::printf("%s limit=%d pairs=%d missed=%d duplicated=%d\n",
                mode.c_str(), mode == "fast" ? -1 : limit, pairs, missed, duplicated);
}

int main(int argc, char** argv) {
    assert(argc == 2);
    const std::string mode(argv[1]);
    if (mode == "scratch") check_scratch();
    else if (mode == "light" || mode == "disabled") check_light(mode == "disabled");
    else check_rows(mode);
    reset_allocations();
}
