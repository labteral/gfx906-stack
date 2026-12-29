// Feed the extracted HIP lane body every BF16 payload, including nonfinites.
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

static_assert(std::endian::native == std::endian::little);
static uint16_t decoded[16];
static unsigned used;

static float bf16f(uint16_t value) {
    if (used == 16) std::abort();
    decoded[used++] = value;
    return std::bit_cast<float>(uint32_t(value) << 16);
}

static float dot(const uint16_t* rr, int lane, const float* qr) {
    used = 0;
#include "lane.inc"
    return s;
}

int main() {
    std::mt19937 rng(199);
    unsigned payloads = 0, products = 0;
    for (int offset = 0; offset < 8; ++offset) {
        // The last lane ends at the end of the allocation for every skew.
        std::vector<uint16_t> storage(512 + offset);
        auto* row = storage.data()+offset;
        for (int i = 0; i < 128+1024; ++i) {
            for (int j = 0; j < 512; ++j) {
                if (i < 128) row[j] = uint16_t(i*512+j);
                else row[j] = uint16_t((rng() & 0x807fu) | ((72u + rng()%111u) << 7));
            }
            for (int lane = 0; lane < 32; ++lane) {
                float q[16];
                for (auto& f : q) f = (int(rng()%2049u)-1024)*0x1p-10f;
                const float actual = dot(row,lane,q);
                if (used != 16) return 1;
                float expected = 0;
                for (int j = 0; j < 16; ++j) {
                    const uint16_t key = row[lane*16+j];
                    if (decoded[j] != key) return 2;
                    ++payloads;
                    if (i >= 128) expected += q[j] * std::bit_cast<float>(uint32_t(key)*65536u);
                }
                if (i >= 128) {
                    if (std::bit_cast<uint32_t>(actual) != std::bit_cast<uint32_t>(expected)) return 3;
                    ++products;
                }
            }
        }
    }
    std::printf("PASS  %u BF16 values in order, %u finite lane dots, 8 row offsets\n",payloads,products);
}
