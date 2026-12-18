// sramecc_probe.hip - does this process load (a) its own fat-binary kernel and
// (b) a standalone code object (hipModuleLoad, the rocBLAS/Tensile path)?
// Usage: sramecc_probe [module.hsaco]
// Includes a fp16 (D16-load heavy) kernel so the ISA comparison is meaningful.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <vector>

extern "C" __global__ void axpy_h(const __half *x, const __half *y, float *out, float a, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = a * __half2float(x[i]) + __half2float(y[i]);
}

extern "C" __global__ void pack_h(const __half *x, __half2 *out, int n) {  // sub-dword loads into halves
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n / 2) out[i] = __halves2half2(x[2 * i + 1], x[2 * i]);
}

int main(int argc, char **argv) {
  hipDeviceProp_t p;
  if (hipGetDeviceProperties(&p, 0) != hipSuccess) { printf("no device\n"); return 2; }
  printf("agent=%s\n", p.gcnArchName);
  const int n = 1 << 16;
  std::vector<__half> hx(n), hy(n);
  for (int i = 0; i < n; i++) { hx[i] = __float2half((float)(i % 100)); hy[i] = __float2half(1.0f); }
  __half *x, *y; float *o; __half2 *o2;
  hipMalloc(&x, n * 2); hipMalloc(&y, n * 2); hipMalloc(&o, n * 4); hipMalloc(&o2, n * 2);
  hipMemcpy(x, hx.data(), n * 2, hipMemcpyHostToDevice); hipMemcpy(y, hy.data(), n * 2, hipMemcpyHostToDevice);
  int rc = 0;
  axpy_h<<<n / 256, 256>>>(x, y, o, 2.0f, n);
  hipError_t e = hipDeviceSynchronize();
  if (e == hipSuccess) e = hipGetLastError();
  std::vector<float> ho(n);
  if (e == hipSuccess) {
    hipMemcpy(ho.data(), o, n * 4, hipMemcpyDeviceToHost);
    bool ok = ho[123] == 2.0f * 23 + 1 && ho[n - 1] == 2.0f * ((n - 1) % 100) + 1;
    printf("fatbin_kernel=%s\n", ok ? "OK" : "WRONG_RESULT");
    rc |= ok ? 0 : 1;
  } else {
    printf("fatbin_kernel=FAIL(%s)\n", hipGetErrorString(e));
    rc |= 1;
  }
  if (argc > 1) {
    hipModule_t m; hipFunction_t f;
    e = hipModuleLoad(&m, argv[1]);
    if (e == hipSuccess) e = hipModuleGetFunction(&f, m, "pack_h");
    if (e == hipSuccess) {
      struct { const __half *x; __half2 *o; int n; } args{x, o2, n};
      size_t sz = sizeof(args);
      void *cfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &args, HIP_LAUNCH_PARAM_BUFFER_SIZE, &sz, HIP_LAUNCH_PARAM_END};
      e = hipModuleLaunchKernel(f, n / 512, 1, 1, 256, 1, 1, 0, 0, nullptr, cfg);
      if (e == hipSuccess) e = hipDeviceSynchronize();
    }
    if (e == hipSuccess) {
      std::vector<__half2> h2(n / 2);
      hipMemcpy(h2.data(), o2, n * 2, hipMemcpyDeviceToHost);
      bool ok = __half2float(__low2half(h2[10])) == (float)(21 % 100) && __half2float(__high2half(h2[10])) == (float)(20 % 100);
      printf("module_kernel=%s\n", ok ? "OK" : "WRONG_RESULT");
      rc |= ok ? 0 : 2;
    } else {
      printf("module_kernel=FAIL(%s)\n", hipGetErrorString(e));
      rc |= 2;
    }
  }
  return rc;
}
