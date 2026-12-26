// Isolate the byte-copy loop of a three-matrix expert, not a model benchmark.
// hipcc -O3 -std=c++17 --offload-arch=gfx906 expert_pull.cpp -o expert_pull
#include <hip/hip_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK(call) do { hipError_t e = (call); if (e != hipSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #call, hipGetErrorString(e)); std::exit(1); } } while (0)

// Like the window pull on a discrete GPU, use one block per CU, 256 threads
// and 16-byte reads from mapped host RAM. Omit the producer/consumer handshake,
// routing and plan writes. The ILP variant issues four independent reads.
template<int ILP>
__global__ void pull(uint4* __restrict__ dst, const uint4* __restrict__ src, int last) {
    const int stride = gridDim.x * blockDim.x;
    const int lane = blockIdx.x * blockDim.x + threadIdx.x;
    int start = 0;
    for (int m = 0; m < 3; ++m) {
        const int end = start + (m == 2 ? last : 2304000 / 16);
        int j = start + lane;
        for (; j + (ILP - 1) * stride < end; j += ILP * stride) {
            uint4 v[ILP];
            #pragma unroll
            for (int u = 0; u < ILP; ++u) v[u] = src[j + u * stride];
            #pragma unroll
            for (int u = 0; u < ILP; ++u) dst[j + u * stride] = v[u];
        }
        for (; j < end; j += stride) dst[j] = src[j];
        start = end;
    }
}

int main(int argc, char** argv) {
    const bool queued = argc == 2 && std::strcmp(argv[1], "--queue") == 0;
    if (argc != 1 && !queued) return 2;
    hipDeviceProp_t prop{};
    CHECK(hipGetDeviceProperties(&prop, 0));
    const int cu = prop.multiProcessorCount;
    const char* sdma = std::getenv("HSA_ENABLE_SDMA");
    std::printf("arch=%s cu=%d runtime=%d HSA_ENABLE_SDMA=%s\n", prop.gcnArchName,
                cu, HIP_VERSION, sdma ? sdma : "default");
    if (!prop.canMapHostMemory || cu < 1 || cu > 512) return 2;
    constexpr int cap = 7649280, slots = 8;
    unsigned char *host = nullptr, *mapped = nullptr, *dev = nullptr;
    // Prefill: register existing pages and submit a ring of distinct destinations
    // before waiting, rather than synchronizing after every expert.
    const int buffers = queued ? slots : 1;
    if (queued) {
        if (posix_memalign((void**)&host, 4096, slots * cap) != 0) return 2;
        std::memset(host, 0, slots * cap);
        CHECK(hipHostRegister(host, slots * cap, hipHostRegisterMapped));
        std::puts("queue=8 registered");
    } else {
        CHECK(hipHostMalloc((void**)&host, slots * cap, hipHostMallocMapped));
    }
    CHECK(hipHostGetDevicePointer((void**)&mapped, host, 0));
    CHECK(hipMalloc((void**)&dev, buffers * cap));
    hipStream_t stream;
    CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    std::vector<unsigned char> back(buffers * cap);
    unsigned state = 1214;
    for (int j = 0; j < cap * slots; ++j) {
        state = 1664525u * state + 1013904223u;
        host[j] = state >> 24;
    }
    const char* names[] = {"pull1", "pull4", "async3", "async1"};
    std::puts("bytes,round,arm,method,us,GB_s");
    for (int n : {6912000, cap}) {
        for (int round = -3; round < 12; ++round) {
            for (int arm = 0; arm < 3; ++arm) {
                const int candidate = 1 + (round + 3 + arm) % 3;
                for (int method : {0, candidate, 0}) {
                    auto send = [&](int slot) {
                        const int off = slot * cap;
                        auto dst = dev + (slot % buffers) * cap;
                        const auto src = (const uint4*)(mapped + off);
                        const int last = (n - 4608000) / 16;
                        if (method == 0) pull<1><<<cu,256,0,stream>>>((uint4*)dst, src, last);
                        if (method == 1) pull<4><<<cu,256,0,stream>>>((uint4*)dst, src, last);
                        if (method == 2) {
                            for (int m = 0; m < 3; ++m) {
                                const int p = m * 2304000;
                                CHECK(hipMemcpyAsync(dst + p, host + off + p, m == 2 ? n - p : 2304000,
                                                     hipMemcpyHostToDevice, stream));
                            }
                        }
                        if (method == 3) CHECK(hipMemcpyAsync(dst, host + off, n, hipMemcpyHostToDevice, stream));
                        CHECK(hipGetLastError());
                        if (!queued || slot == slots - 1) CHECK(hipStreamSynchronize(stream));
                    };
                    CHECK(hipMemsetAsync(dev, 0xa5, buffers * cap, stream));
                    CHECK(hipStreamSynchronize(stream));
                    const auto t0 = std::chrono::steady_clock::now();
                    for (int j = 0; j < slots; ++j) send(j);
                    const double us = std::chrono::duration<double, std::micro>(
                        std::chrono::steady_clock::now() - t0).count() / slots;
                    CHECK(hipMemcpy(back.data(), dev, buffers * cap, hipMemcpyDeviceToHost));
                    for (int i = 0; i < buffers; ++i) {
                        auto result = back.data() + i * cap;
                        if (std::memcmp(result, host + (slots - buffers + i) * cap, n)) return 3;
                        for (int j = n; j < cap; ++j) if (result[j] != 0xa5) return 4;
                    }
                    if (round >= 0) std::printf("%d,%d,%d,%s,%.3f,%.4f\n", n, round, arm,
                                                 names[method], us, n / (1000. * us));
                }
            }
        }
    }
    CHECK(hipStreamDestroy(stream));
    CHECK(hipFree(dev));
    if (queued) {
        CHECK(hipHostUnregister(host));
        std::free(host);
    } else {
        CHECK(hipHostFree(host));
    }
    std::puts("PASS");
}
