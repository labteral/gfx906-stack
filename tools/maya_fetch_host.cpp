// CPU test of the actual typed HIP loop. blockIdx and thread IDs are enumerated.
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

struct alignas(16) uint4 { unsigned v[4]; };
struct Dim { unsigned x; };

#ifdef BURST302_HOST
// The first lane sees the same wave number as the other 63 lanes.
#define __builtin_amdgcn_readfirstlane(value) (value)
static std::vector<unsigned char> writes;
static size_t linear, calls, covered, fast_cases;

static void record(unsigned count, size_t at) {
    // Independent reference from the original strided copy. Each lane keeps
    // its original number of vectors, split across exactly two calls.
    constexpr size_t stride = 60 * 256;
    if (linear >= writes.size()) std::abort();
    const size_t total = (writes.size() - 1 - linear) / stride + 1;
    const size_t last = writes.size() == 144000 ? 4 : 7;
    if ((at & 63) != (linear & 63) ||
        count != (calls % 2 == 0 ? total - last : last)) std::abort();
    ++calls;
    for (unsigned i = 0; i < count; ++i) {
        size_t j = at + i * 64;
        if (j >= writes.size() || writes[j]++) std::abort();
        ++covered;
    }
}
#include "burst302.inc"
#endif

static void check(unsigned blocks, size_t bytes, unsigned threads = 256) {
    constexpr size_t guard = 16;
    const size_t n16 = (bytes + 15) / 16;
    std::vector<uint4> data(n16 + 2 * guard);
    auto* raw = reinterpret_cast<unsigned char*>(data.data());
    for (size_t i = 0; i < data.size() * sizeof(uint4); ++i)
        raw[i] = static_cast<unsigned char>((i * 43u) ^ (i >> 7) ^ (i >> 15));
    const auto original = data;
    auto output = data;
    // A copy into either guard must be observable even at the same offset.
    for (auto& word : output)
        for (auto& v : word.v) v = ~v;
    auto expected = output;
    for (size_t i = guard; i < guard + n16; ++i) expected[i] = data[i];
    const uint4* src = data.data() + guard;
    uint4* dst = output.data() + guard;
    const Dim gridDim{blocks}, blockDim{threads};
#ifdef BURST302_HOST
    const bool fast = blocks == 60 && threads == 256 && (n16 == 144000 || n16 == 190080);
    writes.assign(fast ? n16 : 0, 0);
    calls = covered = 0;
    fast_cases += fast;
#endif
    for (Dim blockIdx{0}; blockIdx.x < blocks; ++blockIdx.x) {
        for (int tid = 0; tid < static_cast<int>(threads); ++tid) {
#ifdef BURST302_HOST
            linear = blockIdx.x * threads + tid;
            if (calls != (fast ? 2 * linear : 0)) std::abort();
#endif
            /* COPY */
        }
    }
#ifdef BURST302_HOST
    if (covered != writes.size() || calls != (fast ? 2 * blocks * threads : 0)) std::abort();
#endif
    const size_t n = output.size() * sizeof(uint4);
    if (std::memcmp(data.data(), original.data(), n) || std::memcmp(output.data(), expected.data(), n))
        std::abort();
}

int main() {
    unsigned cases = 0;
    for (unsigned blocks : {1, 2, 7, 16, 32, 60, 64, 128}) {
        for (int grids : {0, 1, 2, 3, 5, 6, 9}) {
            for (int delta : {-4097, -4096, -17, -16, -15, -1, 0, 1, 15, 16, 17, 4095, 4096, 4097}) {
                int bytes = grids * static_cast<int>(blocks) * 4096 + delta;
                if (bytes >= 0) { check(blocks, bytes); ++cases; }
            }
        }
        for (unsigned bytes : {2304000, 3041280}) { check(blocks, bytes); ++cases; }
    }
#ifdef BURST302_HOST
    for (unsigned bytes : {2304000, 3041280}) {
        for (int delta : {-17, -16, -15, -1, 1, 15, 16, 17}) { check(60, bytes + delta); ++cases; }
        for (unsigned blocks : {59, 61}) { check(blocks, bytes); ++cases; }
        for (unsigned threads : {64, 128, 192}) { check(60, bytes, threads); ++cases; }
    }
    if (fast_cases != 6) std::abort();
    std::printf("PASS  %zu two-burst cases, %zu fallbacks, including padding and guard bytes\n",
                fast_cases, cases - fast_cases);
#else
    std::printf("PASS  %u typed triple-read cases, including padding and guard bytes\n", cases);
#endif
}
