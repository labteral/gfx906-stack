// Standalone gfx906 fixture. No driver, graph or serving changes.
// Launch exactly 256 threads per block, one projection per launch.
#include <hip/hip_runtime.h>
#include "maya_restore284.hpp"
using namespace restore284;
#ifndef RESTORE284_LDS
#define RESTORE284_LDS 0
#endif
static_assert(RESTORE284_LDS>=0 && RESTORE284_LDS<=2);

extern "C" __global__ __launch_bounds__(threads)
void restore284_copy(const Word* __restrict__ src, Word* __restrict__ dst,
                     const Tables* table, unsigned projection) {
    __shared__ Stripe stripes[waves];
    const unsigned tid=threadIdx.x, lane=tid%64, wave=tid/64;
#if RESTORE284_LDS >= 1
    __shared__ uint16_t split[256];
    split[tid]=table->split[tid];
#else
    const uint16_t* split=table->split;
#endif
#if RESTORE284_LDS == 2
    __shared__ uint16_t grid[grid_size];
    stage_grid(grid,table->grid,tid);
#else
    const uint16_t* grid=table->grid;
#endif
    Stripe& s=stripes[wave];
    const unsigned base=wave+blockIdx.x*waves;
    for (unsigned n=base;n<blocks/tile;n+=gridDim.x*waves) {
        if (lane<58) s.src[lane]=src[source(n,projection)+lane];
        __syncthreads(); // Also publishes staged tables on the first iteration.
        const auto* in=reinterpret_cast<const Byte*>(s.src)+(lane/16)*58;
        auto* out=reinterpret_cast<Byte*>(s.dst)+(lane/16)*50;
        const Word v=pair(in,lane%16,split,grid);
        Word hi=high(v,lane%16);
        hi|=__shfl_xor(hi,1,4);
        hi|=__shfl_xor(hi,2,4);
        scatter(in,out,lane%16,v,hi);
        __syncthreads();
        // Source and destination occupy disjoint LDS arrays. The first
        // barrier in the next iteration also protects this read.
        if (lane<50) dst[n*50+lane]=s.dst[lane];
    }
}

extern "C" __global__ __launch_bounds__(threads)
void restore284_original(const uint4* __restrict__ src, uint4* __restrict__ dst) {
    constexpr unsigned count=blocks*50/sizeof(uint4);
    static_assert(count*sizeof(uint4)==blocks*50);
    for (unsigned i=blockIdx.x*threads+threadIdx.x;i<count;i+=gridDim.x*threads)
        dst[i]=src[i];
}

#ifdef RESTORE284_RUNNER
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <vector>
namespace restore284 {
static void ok(hipError_t err) {
    if (err==hipSuccess) return;
    std::fprintf(stderr,"HIP failure: %s\n",hipGetErrorString(err));
    std::exit(1);
}
void device(const Tables& table,const void* original,const void* packed,unsigned count,bool timed) {
    hipDeviceProp_t prop{};
    int id;
    ok(hipGetDevice(&id));
    ok(hipGetDeviceProperties(&prop,id));
    if (std::strncmp(prop.gcnArchName,"gfx906",6) ||
        (prop.gcnArchName[6] && prop.gcnArchName[6]!=':') || prop.warpSize!=64 ||
        !prop.canMapHostMemory || prop.multiProcessorCount!=60) {
        std::fputs("Expected a mapped-host Radeon VII with 60 compute units and wave64\n",stderr);
        std::exit(1);
    }
    constexpr unsigned guard=64, bytes=blocks*50, repeats=8;
    const unsigned output=bytes*count, total=output+2*guard;
    Byte *raw=nullptr,*enc=nullptr,*buf=nullptr;
    Tables* lut=nullptr;
    auto mapped=[](const void* input,unsigned n,Byte** host) {
        void* ptr=nullptr;
        ok(hipHostMalloc(host,n,hipHostMallocMapped));
        std::memcpy(*host,input,n);
        ok(hipHostGetDevicePointer(&ptr,*host,0));
        return static_cast<const Byte*>(ptr);
    };
    const auto* control=mapped(original,output,&raw);
    const auto* candidate=mapped(packed,count*blocks*58,&enc);
    ok(hipMalloc(&buf,total));
    ok(hipMalloc(&lut,sizeof(table)));
    ok(hipMemcpy(lut,&table,sizeof(table),hipMemcpyHostToDevice));
    hipStream_t stream;
    hipEvent_t start,stop;
    ok(hipStreamCreateWithFlags(&stream,hipStreamNonBlocking));
    ok(hipEventCreate(&start));
    ok(hipEventCreate(&stop));
    std::vector<Byte> expected(total,0xa5), result(total);
    std::memcpy(expected.data()+guard,original,output);
    if (timed && count==3) std::puts("lds,matrices,round,arm,visits,elapsed_ms");
    for (unsigned round=0;round<=(timed ? 9u : 0u);++round) {
        for (unsigned arm=0;arm<3;++arm) {
            const unsigned visits=round ? repeats : 1;
            ok(hipMemsetAsync(buf,0xa5,total,stream));
            ok(hipEventRecord(start,stream));
            for (unsigned visit=0;visit<visits;++visit) for (unsigned r=0;r<count;++r) {
                Byte* dst=buf+guard+r*bytes;
                if (arm==1)
                    restore284_copy<<<60,threads,0,stream>>>(reinterpret_cast<const Word*>(candidate),
                                                          reinterpret_cast<Word*>(dst),lut,r);
                else
                    restore284_original<<<60,threads,0,stream>>>(reinterpret_cast<const uint4*>(control+r*bytes),
                                                              reinterpret_cast<uint4*>(dst));
            }
            ok(hipGetLastError());
            ok(hipEventRecord(stop,stream));
            ok(hipEventSynchronize(stop));
            ok(hipMemcpy(result.data(),buf,total,hipMemcpyDeviceToHost));
            if (result!=expected) {
                std::fprintf(stderr,"Mismatch in output or guard, matrices=%u round=%u arm=%u\n",count,round,arm);
                std::exit(1);
            }
            if (round) {
                float ms=0;
                ok(hipEventElapsedTime(&ms,start,stop));
                if (!(ms>0)) std::exit(1);
                std::printf("%d,%u,%u,%u,%u,%.6f\n",RESTORE284_LDS,count,round,arm,visits,ms);
            }
        }
    }
    ok(hipEventDestroy(start));
    ok(hipEventDestroy(stop));
    ok(hipStreamDestroy(stream));
    ok(hipFree(lut));
    ok(hipFree(buf));
    ok(hipHostFree(enc));
    ok(hipHostFree(raw));
    std::fprintf(stderr,"PASS  restore284 HIP lds=%d matrices=%u bytes=%u\n",RESTORE284_LDS,count,output);
}
} // namespace restore284
#endif
