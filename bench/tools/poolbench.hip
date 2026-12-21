// poolbench.hip - streaming-read rooflines for the expert pool layout (gfx906 swarm-decode-fusion).
//
//   poolbench [reps=200]
//
// For G = 8 (T=1) and G = 20 (T=4) experts of B = 811008 bytes (IQ2_XXS gate+up+down at 2048 / 512) a call reads
// G x B bytes; the experts rotate over a pool of P = 125 slots (101 MB) so every call reads cold (L2 8 MB).
// Layouts: contiguous (the G experts adjacent, one 16 MB window), packed pool slots (stride B, as the engine's cache
// and expdec_bench), 2 MB-aligned slots (stride rounded up to 2 MB), and the pool from hipExtMallocWithFlags
// (hipDeviceMallocContiguous when the runtime has it).  Access: one block of 256 threads per 32 KB chunk of an expert,
// 16-byte loads (stream), and the experts' rows read as the gate/up kernel does (64 rows of 528 B a block).
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>

#define CK(x) do { hipError_t e = (x); if (e != hipSuccess) { std::printf("%s: %s\n", #x, hipGetErrorString(e)); std::exit(1); } } while (0)

__global__ void stream_kernel(const unsigned long long* ptrs, size_t bytes, int chunks, unsigned* sink) {
    const int g = blockIdx.y, c = blockIdx.x;
    const int4* p = reinterpret_cast<const int4*>(reinterpret_cast<const char*>(ptrs[g]) + (size_t) c * (bytes / chunks));
    const int n = (int) (bytes / chunks / 16);
    unsigned acc = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { const int4 v = __ldg(p + i); acc ^= (unsigned) (v.x ^ v.y ^ v.z ^ v.w); }
    if (acc == 0x9e3779b9u) sink[0] = acc;
}
// the gate/up kernel's rows: block (x, g) reads rows 32x .. 32x+31 of the gate part and of the up part (528 B each),
// each 32-lane warp two rows a pass, lane k 8 bytes of call k and k+32 (as native_gu_fused_kernel's general path)
__global__ void gu_rows_kernel(const unsigned long long* ptrs, int row_b, size_t up_off, unsigned* sink) {
    const int g = blockIdx.y, r0 = blockIdx.x * 32;
    const char* blob = reinterpret_cast<const char*>(ptrs[g]);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    unsigned acc = 0;
    for (int p = 0; p < 4; ++p) {
        for (int h = 0; h < 2; ++h) {
            const int i = p * 16 + warp + 8 * h;
            const char* w = blob + (i < 32 ? 0 : up_off) + (size_t) (r0 + (i & 31)) * row_b;
            for (int k = lane; k < 64; k += 32) {
                const int kbx = k / 8, iqs = 2 * (k % 8);
                const unsigned short* q = reinterpret_cast<const unsigned short*>(w + kbx * 66 + 2 + iqs * 4);
                acc ^= q[0] ^ (q[1] << 16) ^ q[2] ^ (q[3] << 16) ^ *reinterpret_cast<const unsigned short*>(w + kbx * 66);
            }
        }
    }
    if (acc == 0x9e3779b9u) sink[0] = acc;
}
// one dword per 4 KB page of each expert (the page-walk rate)
__global__ void page_kernel(const unsigned long long* ptrs, size_t bytes, unsigned* sink) {
    const int g = blockIdx.y;
    const char* blob = reinterpret_cast<const char*>(ptrs[g]);
    unsigned acc = 0;
    for (size_t o = (size_t) (blockIdx.x * blockDim.x + threadIdx.x) * 4096; o < bytes; o += (size_t) gridDim.x * blockDim.x * 4096)
        acc ^= *reinterpret_cast<const unsigned*>(blob + o);
    if (acc == 0x9e3779b9u) sink[0] = acc;
}

int main(int argc, char** argv) {
    const int reps = argc > 1 ? std::atoi(argv[1]) : 200;
    const size_t B = 811008, gu_row = 528, up_off = (size_t) 512 * 528;   // IQ2_XXS 2048 x 512 expert
    const int P = 125;
    hipDeviceProp_t prop;
    CK(hipGetDeviceProperties(&prop, 0));
    std::printf("poolbench: %s, %d CUs\n", prop.name, prop.multiProcessorCount);
    unsigned* sink;
    CK(hipMalloc(&sink, 64));
    unsigned long long* dptr;
    CK(hipMalloc(&dptr, sizeof(unsigned long long) * 32));
    hipEvent_t e0, e1;
    hipEventCreate(&e0); hipEventCreate(&e1);
    struct Layout { const char* name; size_t stride; int flags; };
    const size_t s2m = (B + (2u << 20) - 1) & ~(size_t) ((2u << 20) - 1);
    std::vector<Layout> lays = {{"packed (stride 0.81 MB)", B, 0}, {"2MB-aligned slots", s2m, 0},
                                {"packed, hipExtMallocWithFlags contiguous", B, 1}};
    for (const Layout& L : lays) {
        char* pool = nullptr;
        const size_t bytes = L.stride * P + (2u << 20);
        if (L.flags == 1) {
#ifdef hipDeviceMallocContiguous
            if (hipExtMallocWithFlags((void**) &pool, bytes, hipDeviceMallocContiguous) != hipSuccess) { (void) hipGetLastError(); pool = nullptr; }
#else
            if (hipExtMallocWithFlags((void**) &pool, bytes, hipDeviceMallocFinegrained * 0) != hipSuccess) { (void) hipGetLastError(); pool = nullptr; }
#endif
            if (!pool) { std::printf("%s: allocation failed, skipped\n", L.name); continue; }
        } else {
            CK(hipMalloc(&pool, bytes));
        }
        CK(hipMemset(pool, 1, bytes));
        char* base = reinterpret_cast<char*>(((uintptr_t) pool + (2u << 20) - 1) & ~(uintptr_t) ((2u << 20) - 1));
        std::printf("\n== %s: pool %.1f MB at %p (2MB-aligned base %p)\n", L.name, bytes / 1e6, (void*) pool, (void*) base);
        for (int G : {8, 20}) {
            for (int contiguous = 0; contiguous < 2; ++contiguous) {
                // per rep a different set of G slots: scattered = slots (rep * 37 + j * 6) % P, contiguous = G adjacent slots
                auto set_ptrs = [&](int rep) {
                    unsigned long long h[32];
                    for (int j = 0; j < G; ++j) {
                        const int slot = contiguous ? (rep * G + j) % (P - P % G) : (rep * 37 + j * 6 + j * j) % P;
                        h[j] = (unsigned long long) (base + (size_t) slot * L.stride);
                    }
                    CK(hipMemcpy(dptr, h, sizeof(unsigned long long) * G, hipMemcpyHostToDevice));
                };
                const char* kn[3] = {"stream", "gu rows", "pages"};
                for (int kind = 0; kind < 3; ++kind) {
                    float tot = 0.0f;
                    for (int r = 0; r < reps; ++r) {
                        set_ptrs(r);
                        hipEventRecord(e0);
                        if (kind == 0) stream_kernel<<<dim3((unsigned) (B / 32768 + 1), (unsigned) G), 256>>>(dptr, B - B % 16, (int) (B / 32768 + 1), sink);
                        else if (kind == 1) gu_rows_kernel<<<dim3(16, (unsigned) G), 256>>>(dptr, (int) gu_row, up_off, sink);
                        else page_kernel<<<dim3(4, (unsigned) G), 64>>>(dptr, B, sink);
                        hipEventRecord(e1);
                        CK(hipEventSynchronize(e1));
                        float ms;
                        hipEventElapsedTime(&ms, e0, e1);
                        if (r >= 5) tot += ms;
                    }
                    const double us = 1000.0 * tot / (reps - 5);
                    const double moved = kind == 0 ? (double) G * B : kind == 1 ? (double) G * 16 * 64 * 528 : (double) G * (B / 4096) * 64;
                    std::printf("  G=%2d %-10s %-7s %8.1f us  %7.1f GB/s%s\n", G, contiguous ? "contiguous" : "scattered", kn[kind], us,
                                kind == 2 ? (double) G * (B / 4096) / us : moved / us / 1e3, kind == 2 ? " pages/us (x1e3 = /ms)" : "");
                }
            }
        }
        hipFree(pool);
    }
    return 0;
}
