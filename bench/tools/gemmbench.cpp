#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <cstdio>
#include <hip/hip_fp16.h>
int main(){
  hipblasHandle_t h; hipblasCreate(&h);
  struct S{int m,n,k;} sh[]={{8192,8192,8192},{4096,4096,4096},{2048,2048,2048},{512,2048,2048},{1024,512,2048},{256,512,2048},{2048,2048,512}};
  void *A,*B,*C; (void)hipMalloc(&A,(size_t)8192*8192*2); (void)hipMalloc(&B,(size_t)8192*8192*2); (void)hipMalloc(&C,(size_t)8192*8192*4);
  (void)hipMemset(A,0,(size_t)8192*8192*2); (void)hipMemset(B,0,(size_t)8192*8192*2);
  hipEvent_t a,b; (void)hipEventCreate(&a); (void)hipEventCreate(&b);
  float one=1,zero=0;
  for(auto s: sh){
    for(int mode=0;mode<2;++mode){
      auto run=[&]{ if(mode==0) return hipblasGemmEx(h,HIPBLAS_OP_T,HIPBLAS_OP_N,s.m,s.n,s.k,&one,A,HIP_R_16F,s.k,B,HIP_R_16F,s.k,&zero,C,HIP_R_32F,s.m,HIPBLAS_COMPUTE_32F,HIPBLAS_GEMM_DEFAULT);
                     __half o=1,z=0; return hipblasHgemm(h,HIPBLAS_OP_T,HIPBLAS_OP_N,s.m,s.n,s.k,(hipblasHalf*)&o,(hipblasHalf*)A,s.k,(hipblasHalf*)B,s.k,(hipblasHalf*)&z,(hipblasHalf*)C,s.m);};
      for(int i=0;i<3;i++) run();
      int it = s.m*(long)s.n*s.k > 1e10 ? 10 : 100;
      (void)hipEventRecord(a); for(int i=0;i<it;i++) run(); (void)hipEventRecord(b); (void)hipEventSynchronize(b);
      float ms; (void)hipEventElapsedTime(&ms,a,b);
      printf("%s m=%d n=%d k=%d: %.2f TFLOPS\n", mode==0?"GemmEx f16->f32":"Hgemm f16      ", s.m,s.n,s.k, 2.0*s.m*s.n*s.k*it/(ms*1e9));
    }
  }
}
