// gfx906: per-kernel cost of a serial chain inside a replayed hipGraph, plus HBM read bandwidth.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <vector>
#define CK(x) do{hipError_t e=(x); if(e!=hipSuccess){printf("err %s line %d\n",hipGetErrorString(e),__LINE__);return 1;}}while(0)
__global__ void empty_k(){}
__global__ void tiny_k(float* p){ if(threadIdx.x==0) p[blockIdx.x]+=1.f; }
__global__ void read_k(const float4* __restrict__ a, size_t n, float* out){
  float4 s={0,0,0,0};
  for(size_t i=blockIdx.x*(size_t)blockDim.x+threadIdx.x;i<n;i+=(size_t)gridDim.x*blockDim.x){float4 v=a[i]; s.x+=v.x;s.y+=v.y;s.z+=v.z;s.w+=v.w;}
  if(s.x+s.y+s.z+s.w==12345.f) out[0]=s.x;
}
int main(){
  hipStream_t st; CK(hipStreamCreateWithFlags(&st, hipStreamNonBlocking));
  float* d; CK(hipMalloc(&d, 1<<20)); CK(hipMemset(d,0,1<<20));
  hipEvent_t e0,e1; hipEventCreate(&e0); hipEventCreate(&e1);
  for (int mode=0; mode<3; ++mode) for (int N : {100, 500, 2000}) {
    hipGraph_t g; hipGraphExec_t ge;
    CK(hipStreamBeginCapture(st, hipStreamCaptureModeGlobal));
    for (int i=0;i<N;++i){ if(mode==0) empty_k<<<1,64,0,st>>>(); else if(mode==1) tiny_k<<<60,256,0,st>>>(d); else tiny_k<<<240,256,0,st>>>(d);} 
    CK(hipStreamEndCapture(st,&g)); CK(hipGraphInstantiate(&ge,g,nullptr,nullptr,0));
    for(int w=0;w<3;++w) CK(hipGraphLaunch(ge,st)); CK(hipStreamSynchronize(st));
    int R=20; hipEventRecord(e0,st); for(int r=0;r<R;++r) hipGraphLaunch(ge,st); hipEventRecord(e1,st); hipEventSynchronize(e1);
    float ms; hipEventElapsedTime(&ms,e0,e1);
    // same chain, plain stream launches
    hipEventRecord(e0,st); for(int r=0;r<R;++r) for(int i=0;i<N;++i){ if(mode==0) empty_k<<<1,64,0,st>>>(); else if(mode==1) tiny_k<<<60,256,0,st>>>(d); else tiny_k<<<240,256,0,st>>>(d);} hipEventRecord(e1,st); hipEventSynchronize(e1);
    float ms2; hipEventElapsedTime(&ms2,e0,e1);
    printf("mode=%s N=%5d graph: %.2f us/kernel   stream: %.2f us/kernel\n", mode==0?"empty(1x64)":mode==1?"tiny(60x256)":"tiny(240x256)", N, 1000.f*ms/(R*N), 1000.f*ms2/(R*N));
    hipGraphExecDestroy(ge); hipGraphDestroy(g);
  }
  size_t bytes = (size_t)4<<30; float4* a; CK(hipMalloc(&a, bytes)); CK(hipMemset(a,0,bytes));
  for (int grid : {240, 480, 960, 1920, 3840}) {
    read_k<<<grid,256,0,st>>>(a, bytes/16, d); hipStreamSynchronize(st);
    hipEventRecord(e0,st); for(int r=0;r<5;++r) read_k<<<grid,256,0,st>>>(a, bytes/16, d); hipEventRecord(e1,st); hipEventSynchronize(e1);
    float ms; hipEventElapsedTime(&ms,e0,e1); printf("read 4 GiB grid=%d: %.1f GB/s\n", grid, 5.0*bytes/(ms*1e6));
  }
  for (size_t mb : {1, 2, 4, 8, 16}) { size_t b2=mb<<20;
    hipEventRecord(e0,st); for(int r=0;r<200;++r) read_k<<<240,256,0,st>>>(a+(r%64)*(b2/16), b2/16, d); hipEventRecord(e1,st); hipEventSynchronize(e1);
    float ms; hipEventElapsedTime(&ms,e0,e1); printf("read %zu MiB per kernel (stream, 240 blocks): %.1f us/kernel, %.1f GB/s\n", mb, 1000*ms/200, 200.0*b2/(ms*1e6)); }
  return 0;
}
