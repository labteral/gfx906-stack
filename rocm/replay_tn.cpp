// Replay the shape and strides of a cached FP16 attention projection.
// hipcc -O2 --offload-arch=gfx906 replay_tn.cpp -lhipblas -o replay_tn
// ./replay_tn M N K LDA LDB LDC       (column-major, A transposed)
// -DREFERENCE_ONLY builds a CPU layout self-test, not a GPU result.
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <vector>
#ifndef REFERENCE_ONLY
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#define HIPBLAS_V2
#include <hipblas/hipblas.h>
using Half = __half;
#define HIP(call) do { auto e = (call); if (e != hipSuccess) { \
  fprintf(stderr, "%s: %s\n", #call, hipGetErrorString(e)); return 3; } } while (0)
#define BLAS(call) do { auto s = (call); if (s != HIPBLAS_STATUS_SUCCESS) { \
  fprintf(stderr, "%s: hipblas=%d (%s)\n", #call, int(s), hipblasStatusToString(s)); return 4; } } while (0)
#else
using Half = float;
#endif

int main(int argc, char **argv) {
  if (argc != 7) { fprintf(stderr, "usage: replay_tn M N K LDA LDB LDC\n"); return 2; }
  int shape[6];
  for (int i = 0; i < 6; ++i) {
    char *end;
    errno = 0;
    long x = strtol(argv[i+1], &end, 10);
    if (errno || *end || x < 1 || x > INT_MAX) return 2;
    shape[i] = int(x);
  }
  const int m = shape[0], n = shape[1], k = shape[2];
  const int lda = shape[3], ldb = shape[4], ldc = shape[5];
  const size_t a = size_t(lda)*m, b = size_t(ldb)*n, c = size_t(ldc)*n;
  if (lda < k || ldb < k || ldc < m || a+b+c > (1ULL<<30)) {
    fprintf(stderr, "invalid strides or more than 2 GiB of FP16 matrices\n"); return 2;
  }
  // One nonzero per A column. All expected results are exactly representable.
  // Fill padding with a sentinel so a wrong stride is visible.
  std::vector<Half> A(a, Half(-99.f)), B(b, Half(-99.f)), C(c, Half(-99.f));
  auto value = [](size_t j, size_t p) { return float((j*7+p)%31+1); };
  for (size_t i=0; i<size_t(m); ++i)
    for (int p=0; p<k; ++p) A[i*lda+p] = Half(p == int(i%k) ? 1.f : 0.f);
  for (size_t j=0; j<size_t(n); ++j)
    for (int p=0; p<k; ++p) B[j*ldb+p] = Half(value(j,p));
#ifdef REFERENCE_ONLY
  if (size_t(m)*n > 100000000ULL/k) return 2;
  puts("CPU layout test only");
  for (size_t j=0; j<size_t(n); ++j) for (size_t i=0; i<size_t(m); ++i) {
    float sum = 0;
    for (int p=0; p<k; ++p) sum += A[i*lda+p]*B[j*ldb+p];
    C[j*ldc+i] = sum;
  }
#else
  hipblasHandle_t h;
  BLAS(hipblasCreate(&h));
  Half *da, *db, *dc;
  HIP(hipMalloc(&da,a*sizeof(Half))); HIP(hipMalloc(&db,b*sizeof(Half))); HIP(hipMalloc(&dc,c*sizeof(Half)));
  HIP(hipMemcpy(da,A.data(),a*sizeof(Half),hipMemcpyHostToDevice));
  HIP(hipMemcpy(db,B.data(),b*sizeof(Half),hipMemcpyHostToDevice));
  HIP(hipMemcpy(dc,C.data(),c*sizeof(Half),hipMemcpyHostToDevice));
  size_t free_bytes, total;
  HIP(hipMemGetInfo(&free_bytes,&total));
  fprintf(stderr,"TN f16xf16->f16 compute=f32 m=%d n=%d k=%d lda=%d ldb=%d ldc=%d free_MiB=%zu\n",
          m,n,k,lda,ldb,ldc,free_bytes>>20);
  const float one = 1.f, zero = 0.f;
  BLAS(hipblasGemmEx(h,HIPBLAS_OP_T,HIPBLAS_OP_N,m,n,k,&one,da,HIP_R_16F,lda,
                     db,HIP_R_16F,ldb,&zero,dc,HIP_R_16F,ldc,HIPBLAS_COMPUTE_32F,HIPBLAS_GEMM_DEFAULT));
  HIP(hipDeviceSynchronize());
  HIP(hipMemcpy(C.data(),dc,c*sizeof(Half),hipMemcpyDeviceToHost));
  HIP(hipFree(da)); HIP(hipFree(db)); HIP(hipFree(dc)); BLAS(hipblasDestroy(h));
#endif
  for (size_t j=0; j<size_t(n); ++j) for (size_t i=0; i<size_t(ldc); ++i) {
    float expect = i<size_t(m) ? value(j,i%k) : -99.f;
    if (float(C[j*ldc+i]) != expect) {
      fprintf(stderr,"mismatch row=%zu col=%zu expected=%g got=%g\n",i,j,expect,float(C[j*ldc+i])); return 1;
    }
  }
  puts("PASS: output and padding");
}
