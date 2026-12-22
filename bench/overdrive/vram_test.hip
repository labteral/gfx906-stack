// vram_test.hip - VRAM pattern test for overclock validation on cards without memory ECC.
// Usage: vram_test GIB SECONDS
// Fills GIB of device memory with a pseudo-random pattern, reads it back on the device (twice in order, then at
// pseudo-random positions) and counts wrong bits;
// alternates the pattern with its complement and changes the seed every pass, until SECONDS have elapsed.
// Exit code 0 = no wrong bit. Build: hipcc -O2 --offload-arch=gfx906 vram_test.hip -o vram_test
#include <hip/hip_runtime.h>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

__device__ inline uint64_t mix(uint64_t x) {
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}

__global__ void fill_kernel(uint64_t* a, uint64_t n, uint64_t chunk, uint64_t seed, uint64_t inv) {
  uint64_t t = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  uint64_t lo = t * chunk, hi = lo + chunk;
  if (hi > n) hi = n;
  for (uint64_t i = lo; i < hi; ++i) a[i] = mix(i ^ seed) ^ inv;
}

__global__ void check_kernel(const uint64_t* a, uint64_t n, uint64_t chunk, uint64_t seed, uint64_t inv,
                             unsigned long long* wrong_bits) {
  uint64_t t = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  uint64_t lo = t * chunk, hi = lo + chunk;
  if (hi > n) hi = n;
  unsigned long long e = 0;
  for (uint64_t i = lo; i < hi; ++i) {
    uint64_t d = a[i] ^ (mix(i ^ seed) ^ inv);
    if (d) e += (unsigned long long)__popcll(d);
  }
  if (e) atomicAdd(wrong_bits, e);
}

// Random-order read-back: every thread verifies `count` words at pseudo-random positions (row-activation stress).
__global__ void check_random_kernel(const uint64_t* a, uint64_t n, uint64_t count, uint64_t seed, uint64_t inv,
                                    uint64_t salt, unsigned long long* wrong_bits) {
  uint64_t t = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  unsigned long long e = 0;
  uint64_t x = mix(t ^ salt);
  for (uint64_t j = 0; j < count; ++j) {
    x = mix(x + j);
    uint64_t i = x % n;
    uint64_t d = a[i] ^ (mix(i ^ seed) ^ inv);
    if (d) e += (unsigned long long)__popcll(d);
  }
  if (e) atomicAdd(wrong_bits, e);
}

#define CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "HIP error %d at %s:%d\n", (int)e_, __FILE__, __LINE__); return 2; } } while (0)

int main(int argc, char** argv) {
  double gib = argc > 1 ? atof(argv[1]) : 12.0;
  double seconds = argc > 2 ? atof(argv[2]) : 60.0;
  uint64_t n = (uint64_t)(gib * 1024.0 * 1024.0 * 1024.0) / 8;
  const unsigned blocks = 960, threads = 256;
  uint64_t chunk = (n + (uint64_t)blocks * threads - 1) / ((uint64_t)blocks * threads);
  uint64_t* a = nullptr;
  unsigned long long* wrong = nullptr;
  CHECK(hipMalloc(&a, n * 8));
  CHECK(hipMalloc(&wrong, sizeof(*wrong)));
  unsigned long long total = 0;
  int passes = 0;
  auto t0 = std::chrono::steady_clock::now();
  double elapsed = 0;
  while (elapsed < seconds) {
    uint64_t seed = 0x1234567ull * (passes + 1);
    uint64_t inv = (passes & 1) ? ~0ull : 0ull;
    CHECK(hipMemset(wrong, 0, sizeof(*wrong)));
    fill_kernel<<<blocks, threads>>>(a, n, chunk, seed, inv);
    check_kernel<<<blocks, threads>>>(a, n, chunk, seed, inv, wrong);
    check_kernel<<<blocks, threads>>>(a, n, chunk, seed, inv, wrong);  // second read of the same data
    check_random_kernel<<<blocks, threads>>>(a, n, chunk / 2, seed, inv, 0x51ed270bull * (passes + 1), wrong);
    unsigned long long w = 0;
    CHECK(hipMemcpy(&w, wrong, sizeof(w), hipMemcpyDeviceToHost));
    total += w;
    ++passes;
    elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (w) printf("pass %d: %llu wrong bits\n", passes, w);
  }
  double gbs = passes * 3.5 * n * 8 / 1e9 / elapsed;
  printf("vram_test: %.1f GiB, %d passes in %.1f s (%.0f GB/s), wrong bits: %llu\n", gib, passes, elapsed, gbs, total);
  return total ? 1 : 0;
}
