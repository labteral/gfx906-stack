#include <hip/hip_runtime.h>
#include <cstdio>
__global__ void k(float* p, int n){ int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n && (threadIdx.x&63)==0) p[i>>6]=1.f; }
int main(){
  float* d; (void)hipMalloc(&d, 64<<20); hipStream_t s; (void)hipStreamCreate(&s); hipEvent_t a,b; (void)hipEventCreate(&a); (void)hipEventCreate(&b);
  int wgs[]={128,256,384,480,500,508,511,512,513,516,520,600,640,768,1000,1023,1024,1025,2048,4096};
  for(int wg: wgs) for (int bs : {256, 64}) {
    for(int i=0;i<5;i++) k<<<wg,bs,0,s>>>(d, wg*bs);
    (void)hipEventRecord(a,s); for(int i=0;i<200;i++) k<<<wg,bs,0,s>>>(d, wg*bs); (void)hipEventRecord(b,s); (void)hipEventSynchronize(b);
    float ms; (void)hipEventElapsedTime(&ms,a,b); printf("wg=%5d bs=%3d: %.2f us\n", wg, bs, ms*1000/200);
  }
}
