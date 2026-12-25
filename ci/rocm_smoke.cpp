// rocm_smoke: small ROCm correctness + throughput check for gfx906.
//  * device info (name, gcnArchName = target ID actually reported by the runtime)
//  * own kernel (STREAM copy/scale/add/triad) -> HBM bandwidth, verified
//  * hipMemcpy H2D/D2H (pinned) and D2D bandwidth
//  * hipBLAS SGEMM, HGEMM, GemmEx(f16 in, f32 compute) and rocBLAS SGEMM:
//    correctness vs a CPU double-precision reference (sampled entries) on
//    1024^3 and a narrow transposed GemmEx, throughput on 4096^3 (or $SMOKE_N)
// Exit code 0 = all checks passed.  Output: key=value lines (grep-able).
// Build: hipcc -O3 --offload-arch=gfx906 rocm_smoke.cpp -lhipblas -lrocblas -o rocm_smoke
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hipblas/hipblas.h>
#include <rocblas/rocblas.h>
#include <chrono>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#define HC(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { printf("FAIL hip %s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(e_)); exit(2); } } while (0)
#define BC(x) do { hipblasStatus_t s_ = (x); if (s_ != HIPBLAS_STATUS_SUCCESS) { printf("FAIL hipblas %s:%d status=%d (%s)\n", __FILE__, __LINE__, (int)s_, hipblasStatusToString(s_)); exit(3); } } while (0)
#define RC(x) do { rocblas_status s_ = (x); if (s_ != rocblas_status_success) { printf("FAIL rocblas %s:%d status=%d (%s)\n", __FILE__, __LINE__, (int)s_, rocblas_status_to_string(s_)); exit(4); } } while (0)

static int g_fail = 0;
static void check(bool ok, const char *what) { printf("check %s = %s\n", what, ok ? "PASS" : "FAIL"); if (!ok) g_fail++; }

__global__ void k_copy(const double *__restrict__ a, double *__restrict__ c, size_t n) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) c[i] = a[i];
}
__global__ void k_scale(double *__restrict__ b, const double *__restrict__ c, double s, size_t n) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) b[i] = s * c[i];
}
__global__ void k_add(const double *__restrict__ a, const double *__restrict__ b, double *__restrict__ c, size_t n) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) c[i] = a[i] + b[i];
}
__global__ void k_triad(double *__restrict__ a, const double *__restrict__ b, const double *__restrict__ c, double s, size_t n) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) a[i] = b[i] + s * c[i];
}
__global__ void k_init(double *a, double v, size_t n) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) a[i] = v;
}

template <class F> static float time_ms(F f, int reps) {
  hipEvent_t e0, e1; HC(hipEventCreate(&e0)); HC(hipEventCreate(&e1));
  f(); HC(hipDeviceSynchronize());
  HC(hipEventRecord(e0));
  for (int i = 0; i < reps; i++) f();
  HC(hipEventRecord(e1)); HC(hipEventSynchronize(e1));
  float ms; HC(hipEventElapsedTime(&ms, e0, e1));
  hipEventDestroy(e0); hipEventDestroy(e1);
  return ms / reps;
}

static void stream_test() {
  const size_t n = 128ull << 20;  // 128 Mi doubles = 1 GiB per array
  double *a, *b, *c;
  HC(hipMalloc(&a, n * 8)); HC(hipMalloc(&b, n * 8)); HC(hipMalloc(&c, n * 8));
  dim3 blk(256), grd(60 * 32);
  k_init<<<grd, blk>>>(a, 1.0, n); k_init<<<grd, blk>>>(b, 2.0, n); k_init<<<grd, blk>>>(c, 0.0, n);
  HC(hipGetLastError()); HC(hipDeviceSynchronize());
  const double s = 3.0;
  float tc = time_ms([&] { k_copy<<<grd, blk>>>(a, c, n); }, 10);
  float ts = time_ms([&] { k_scale<<<grd, blk>>>(b, c, s, n); }, 10);
  float ta = time_ms([&] { k_add<<<grd, blk>>>(a, b, c, n); }, 10);
  float tt = time_ms([&] { k_triad<<<grd, blk>>>(a, b, c, s, n); }, 10);
  printf("hbm_copy_GBps=%.1f\nhbm_scale_GBps=%.1f\nhbm_add_GBps=%.1f\nhbm_triad_GBps=%.1f\n",
         2 * n * 8 / tc / 1e6, 2 * n * 8 / ts / 1e6, 3 * n * 8 / ta / 1e6, 3 * n * 8 / tt / 1e6);
  // verify: replay STREAM recurrence from a=1,b=2,c=0 for 11 iterations each kernel (timed loop runs 1+10)
  // simpler: recompute once deterministically
  k_init<<<grd, blk>>>(a, 1.0, n); k_init<<<grd, blk>>>(b, 2.0, n); k_init<<<grd, blk>>>(c, 0.0, n);
  k_copy<<<grd, blk>>>(a, c, n); k_scale<<<grd, blk>>>(b, c, s, n); k_add<<<grd, blk>>>(a, b, c, n); k_triad<<<grd, blk>>>(a, b, c, s, n);
  HC(hipDeviceSynchronize());
  std::vector<double> h(1 << 20);
  bool ok = true;
  for (size_t off : {size_t(0), n / 2, n - (1 << 20)}) {
    HC(hipMemcpy(h.data(), a + off, h.size() * 8, hipMemcpyDeviceToHost));
    for (double v : h) if (v != 15.0) { ok = false; break; }   // c=1,b=3,c=4,a=3+12=15
  }
  check(ok, "hbm_stream_values");
  // D2D and pinned H2D/D2H
  float td = time_ms([&] { HC(hipMemcpyAsync(b, a, n * 8, hipMemcpyDeviceToDevice, 0)); }, 5);
  printf("d2d_memcpy_GBps=%.1f\n", 2 * n * 8 / td / 1e6);
  double *hp; const size_t hn = 64ull << 20;  // 512 MiB pinned
  HC(hipHostMalloc(&hp, hn * 8));
  float th = time_ms([&] { HC(hipMemcpyAsync(a, hp, hn * 8, hipMemcpyHostToDevice, 0)); }, 5);
  float tdh = time_ms([&] { HC(hipMemcpyAsync(hp, a, hn * 8, hipMemcpyDeviceToHost, 0)); }, 5);
  printf("h2d_pinned_GBps=%.2f\nd2h_pinned_GBps=%.2f\n", hn * 8 / th / 1e6, hn * 8 / tdh / 1e6);
  HC(hipHostFree(hp)); HC(hipFree(a)); HC(hipFree(b)); HC(hipFree(c));
}

// column-major C = A*B, sampled reference
static double ref_entry(const std::vector<float> &A, const std::vector<float> &B, int n, int i, int j) {
  double acc = 0; for (int k = 0; k < n; k++) acc += (double)A[i + (size_t)k * n] * B[k + (size_t)j * n];
  return acc;
}

static void gemm_tests(int N) {
  const int n = 1024;
  std::mt19937 rng(1234); std::uniform_real_distribution<float> U(-1, 1);
  std::vector<float> A(n * n), B(n * n), C(n * n);
  for (auto &v : A) v = U(rng); for (auto &v : B) v = U(rng);
  std::vector<__half> Ah(n * n), Bh(n * n), Ch(n * n);
  std::vector<float> Ar(n * n), Br(n * n);  // half-rounded copies for the half reference
  for (int i = 0; i < n * n; i++) { Ah[i] = __float2half(A[i]); Bh[i] = __float2half(B[i]); Ar[i] = __half2float(Ah[i]); Br[i] = __half2float(Bh[i]); }
  float *dA, *dB, *dC; __half *hA, *hB, *hC; float *dCf;
  // The correctness suite always copies 1024^2 elements, even for small timing runs.
  size_t big = N < n ? (size_t)n * n : (size_t)N * N;
  HC(hipMalloc(&dA, big * 4)); HC(hipMalloc(&dB, big * 4)); HC(hipMalloc(&dC, big * 4)); HC(hipMalloc(&dCf, big * 4));
  HC(hipMalloc(&hA, big * 2)); HC(hipMalloc(&hB, big * 2)); HC(hipMalloc(&hC, big * 2));
  HC(hipMemcpy(dA, A.data(), n * n * 4, hipMemcpyHostToDevice)); HC(hipMemcpy(dB, B.data(), n * n * 4, hipMemcpyHostToDevice));
  HC(hipMemcpy(hA, Ah.data(), n * n * 2, hipMemcpyHostToDevice)); HC(hipMemcpy(hB, Bh.data(), n * n * 2, hipMemcpyHostToDevice));
  hipblasHandle_t h; BC(hipblasCreate(&h));
  rocblas_handle r; RC(rocblas_create_handle(&r));
  const float one = 1, zero = 0; const __half hone = __float2half(1.f), hzero = __float2half(0.f);
  std::mt19937 pick(99); std::uniform_int_distribution<int> P(0, n - 1);
  auto verify = [&](const char *name, auto getc, const std::vector<float> &RA, const std::vector<float> &RB, double tol) {
    double maxrel = 0;
    for (int s = 0; s < 256; s++) {
      int i = P(pick), j = P(pick);
      double ref = ref_entry(RA, RB, n, i, j), got = getc(i, j);
      double rel = fabs(got - ref) / (fabs(ref) + sqrt((double)n) * 1e-2);
      if (rel > maxrel || std::isnan(got)) maxrel = std::isnan(got) ? 1e9 : rel;
    }
    printf("%s_maxrelerr=%.3e\n", name, maxrel);
    check(maxrel < tol, name);
  };
  // hipBLAS SGEMM
  BC(hipblasSgemm(h, HIPBLAS_OP_N, HIPBLAS_OP_N, n, n, n, &one, dA, n, dB, n, &zero, dC, n));
  HC(hipMemcpy(C.data(), dC, n * n * 4, hipMemcpyDeviceToHost));
  verify("hipblas_sgemm_1024", [&](int i, int j) { return (double)C[i + (size_t)j * n]; }, A, B, 1e-4);
  // rocBLAS SGEMM direct
  HC(hipMemset(dC, 0, n * n * 4));
  RC(rocblas_sgemm(r, rocblas_operation_none, rocblas_operation_none, n, n, n, &one, dA, n, dB, n, &zero, dC, n));
  HC(hipDeviceSynchronize());
  HC(hipMemcpy(C.data(), dC, n * n * 4, hipMemcpyDeviceToHost));
  verify("rocblas_sgemm_1024", [&](int i, int j) { return (double)C[i + (size_t)j * n]; }, A, B, 1e-4);
  // hipBLAS HGEMM (half accumulate allowed by API -> looser tolerance)
  BC(hipblasHgemm(h, HIPBLAS_OP_N, HIPBLAS_OP_N, n, n, n, (const hipblasHalf *)&hone, (const hipblasHalf *)hA, n,
                  (const hipblasHalf *)hB, n, (const hipblasHalf *)&hzero, (hipblasHalf *)hC, n));
  HC(hipMemcpy(Ch.data(), hC, n * n * 2, hipMemcpyDeviceToHost));
  // hipblasHgemm on gfx906 selects a Tensile "HB" kernel (fp16 inputs AND fp16
  // accumulation), so with K=1024 and |C|~10 the expected error is ~1e-1 relative
  // (half ulp at 8..16 is 0.0078, accumulated over K).  Tolerance 0.25 catches
  // garbage/NaN/wrong-kernel, not precision; precision is checked by GemmEx.
  verify("hipblas_hgemm_1024", [&](int i, int j) { return (double)__half2float(Ch[i + (size_t)j * n]); }, Ar, Br, 0.25);
  // GemmEx f16 x f16 -> f32, f32 compute
  BC(hipblasGemmEx(h, HIPBLAS_OP_N, HIPBLAS_OP_N, n, n, n, &one, hA, HIP_R_16F, n, hB, HIP_R_16F, n, &zero, dCf, HIP_R_32F, n,
                   HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
  HC(hipMemcpy(C.data(), dCf, n * n * 4, hipMemcpyDeviceToHost));
  verify("hipblas_gemmex_f16f32_1024", [&](int i, int j) { return (double)C[i + (size_t)j * n]; }, Ar, Br, 1e-3);
  // Probe a different Tensile dispatch from square NN. This is a coverage
  // check, not a reconstruction of any particular model's attention trace.
  constexpr int rows = 1023, cols = 17, depth = 512;
  printf("gemmex_probe=TN m=%d n=%d k=%d f16xf16->f32\n", rows, cols, depth);
  HC(hipMemset(dCf, 0xff, rows * cols * sizeof(float)));
  BC(hipblasGemmEx(h, HIPBLAS_OP_T, HIPBLAS_OP_N, rows, cols, depth, &one,
                   hA, HIP_R_16F, depth, hB, HIP_R_16F, depth, &zero, dCf, HIP_R_32F, rows,
                   HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
  HC(hipMemcpy(C.data(), dCf, rows * cols * sizeof(float), hipMemcpyDeviceToHost));
  // Cached attention in Maya also requests half output with FP32 compute.
  // HGEMM above and GemmEx with float output do not test that dispatch.
  printf("gemmex_probe=TN m=%d n=%d k=%d f16xf16->f16 compute=f32\n", rows, cols, depth);
  HC(hipMemset(hC, 0xff, rows * cols * sizeof(__half)));
  BC(hipblasGemmEx(h, HIPBLAS_OP_T, HIPBLAS_OP_N, rows, cols, depth, &one,
                   hA, HIP_R_16F, depth, hB, HIP_R_16F, depth, &zero, hC, HIP_R_16F, rows,
                   HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
  HC(hipMemcpy(Ch.data(), hC, rows * cols * sizeof(__half), hipMemcpyDeviceToHost));
  bool ok = true, half_ok = true;
  for (int j = 0; j < cols; ++j) for (int i = 0; i < rows; ++i) {
    double ref = 0;
    for (int k = 0; k < depth; ++k) ref += (double)Ar[i * depth + k] * Br[j * depth + k];
    if (!(fabs(C[i + j * rows] - ref) < 1e-3 * (fabs(ref) + 0.2))) ok = false;
    if (!(fabs(__half2float(Ch[i + j * rows]) - ref) < 1e-3 * (fabs(ref) + 0.2))) half_ok = false;
  }
  check(ok, "hipblas_gemmex_tn_1023x17x512");
  check(half_ok, "hipblas_gemmex_tn_f16out_1023x17x512");
  // throughput at N
  HC(hipMemset(dA, 0, big * 4)); HC(hipMemset(dB, 0, big * 4)); HC(hipMemset(hA, 0, big * 2)); HC(hipMemset(hB, 0, big * 2));
  double fl = 2.0 * N * N * N;
  float ts = time_ms([&] { BC(hipblasSgemm(h, HIPBLAS_OP_N, HIPBLAS_OP_N, N, N, N, &one, dA, N, dB, N, &zero, dC, N)); }, 10);
  float th = time_ms([&] { BC(hipblasHgemm(h, HIPBLAS_OP_N, HIPBLAS_OP_N, N, N, N, (const hipblasHalf *)&hone, (const hipblasHalf *)hA, N,
                                           (const hipblasHalf *)hB, N, (const hipblasHalf *)&hzero, (hipblasHalf *)hC, N)); }, 10);
  float tx = time_ms([&] { BC(hipblasGemmEx(h, HIPBLAS_OP_N, HIPBLAS_OP_N, N, N, N, &one, hA, HIP_R_16F, N, hB, HIP_R_16F, N, &zero, dCf, HIP_R_32F, N,
                                            HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT)); }, 10);
  printf("sgemm_%d_TFLOPS=%.2f\nhgemm_%d_TFLOPS=%.2f\ngemmex_f16f32_%d_TFLOPS=%.2f\n", N, fl / ts / 1e9, N, fl / th / 1e9, N, fl / tx / 1e9);
  hipblasDestroy(h); rocblas_destroy_handle(r);
  hipFree(dA); hipFree(dB); hipFree(dC); hipFree(dCf); hipFree(hA); hipFree(hB); hipFree(hC);
}

int main() {
  const char *arg = getenv("SMOKE_N");
  char *end = nullptr;
  errno = 0;
  long size = arg ? strtol(arg, &end, 10) : 4096;
  if (errno || (arg && *end) || size < 1 || size > INT_MAX) {
    fprintf(stderr, "SMOKE_N must be a positive int\n");
    return 2;
  }
  int dev = 0; hipDeviceProp_t p; HC(hipGetDeviceProperties(&p, dev));
  printf("device=%s\ngcnArchName=%s\ncu=%d\nsclk_max_MHz=%d\nmem_GiB=%.1f\necc=%d\n", p.name, p.gcnArchName, p.multiProcessorCount,
         p.clockRate / 1000, p.totalGlobalMem / 1073741824.0, p.ECCEnabled);
  stream_test();
  gemm_tests((int)size);
  printf("smoke_failures=%d\n", g_fail);
  return g_fail ? 1 : 0;
}
