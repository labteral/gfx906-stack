// CPU-only adapter for the default narrow projection and FC216. Included in the FC210 fixture.
void count_full(const Q80Block* p) {
    for (int i = 0; i < 8; i += 2) count_load(p, i);
}

namespace narrow216 {
using uint4 = unsigned __attribute__((ext_vector_type(4)));
using uint2 = unsigned __attribute__((ext_vector_type(2)));
float __half2float(half h) { return h; }
half __ushort_as_half(uint16_t bits) {
    half h;
    std::memcpy(&h, &bits, sizeof(h));
    return h;
}
int __lane_id() { return threadIdx.x & 63; }
void __syncthreads() { std::abort(); }  // WK=1 never uses LDS or a workgroup barrier.
dim3 gridDim(120);
int dot4(uint32_t a, uint32_t b, int c) { return STRATA_DP4A(int(a), int(b), c); }
#include "narrow216.inc"
}  // namespace narrow216

void record_narrow(const void* weights, const void* x, float* y, int in, int out, int t, void* stream) {
    assert(stream && weights == weights_begin && t == 4 && in == N && out == N);
    assert((active->launches == std::vector<int>{-8,8,-4}));
    active->launches.push_back(t);
    // 512 four-row passes for 480 teams. The first eight blocks have a second pass.
    using namespace narrow216;
    static_assert(sizeof(Q81) == sizeof(Q81Block));
    std::vector<Q81> image(4 * 64);
    std::memcpy(image.data(), x, image.size() * sizeof(Q81));
    replay<64>(120, 256, 17, [&] {
        return kernel<Q80, 4, 1, 4, 2, 2>(static_cast<const uint8_t*>(weights), image.data(), y, in, out, t);
    }, {1,1,1,1,1,1,1,1,2,2,2,2,4,4,8,16,32}, 8);
}

#include "kernel216.inc"
void record216(int blocks, int threads, int smem, cudaStream_t s, const Q80Block* w, const Q81Block* x, float* y) {
    assert(w == weights_begin && s && !smem && threads == 128);
    assert(active->launches == std::vector<int>{-12});
    active->launches.push_back(12);
    std::vector<int> order;
#if STRATA_TEST_FC221 == 1
    assert(blocks == 512);
    order.insert(order.end(), 8, 16);
    for (auto [times, bit] : {std::pair{8,8}, {4,4}, {2,2}}) order.insert(order.end(), times, bit);
    for (int i = 0; i < 2; ++i) order.insert(order.end(), {1,16});
    order.insert(order.end(), 4, 1);
    for (int i = 0; i < 4; ++i) order.insert(order.end(), {2,4,8});
    replay<64>(blocks, threads, 42, [&] { return fc221_kernel(w, x, y); }, order);
#else
    assert(blocks == 256);
    for (auto [times, bit] : {std::pair{16,8}, {8,4}, {4,2}, {8,1}, {4,2}})
        order.insert(order.end(), times, bit);
    for (int i = 0; i < 4; ++i) order.insert(order.end(), {1,4,8});
    replay<64>(blocks, threads, 52, [&] { return fc216_kernel(w, x, y); }, order);
#endif
}
#include "launch216.inc"
