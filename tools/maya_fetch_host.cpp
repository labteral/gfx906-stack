// CPU test of the actual typed HIP loop. blockIdx and thread IDs are enumerated.
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

struct alignas(16) uint4 { unsigned v[4]; };
struct Dim { unsigned x; };

static void check(unsigned blocks, size_t bytes) {
    constexpr size_t guard = 16;
    const size_t n16 = (bytes + 15) / 16;
    std::vector<uint4> data(n16 + 2 * guard);
    auto* raw = reinterpret_cast<unsigned char*>(data.data());
    for (size_t i = 0; i < data.size() * sizeof(uint4); ++i)
        raw[i] = static_cast<unsigned char>((i * 43u) ^ (i >> 7) ^ (i >> 15));
    auto expected = data;
    auto output = data;
    for (size_t i = guard; i < guard + n16; ++i)
        for (auto& v : output[i].v) v = ~v;
    const uint4* src = data.data() + guard;
    uint4* dst = output.data() + guard;
    const Dim gridDim{blocks}, blockDim{256};
    for (Dim blockIdx{0}; blockIdx.x < blocks; ++blockIdx.x) {
        for (int tid = 0; tid < 256; ++tid) {
            /* COPY */
        }
    }
    const size_t n = output.size() * sizeof(uint4);
    if (std::memcmp(data.data(), expected.data(), n) || std::memcmp(output.data(), expected.data(), n))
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
    std::printf("PASS  %u typed triple-read cases, including padding and guard bytes\n", cases);
}
