// Run the pinned Strata host dispatchers. HIP calls and kernel launches are recorders.
#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <set>
#include <thread>
#include <vector>

struct Stream { int device; unsigned long long id; };
using hipDevice_t = int;
using hipStream_t = Stream*;
using cudaStream_t = Stream*;
constexpr int hipSuccess=0, cudaSuccess=0, cudaStreamNonBlocking=1;
constexpr int kWindowMaxT=MAX_ROWS;
Stream legacy{},per_thread{};
const auto hipStreamLegacy = &legacy;
thread_local int device=0;
thread_local unsigned long long thread_id=0;
enum Error { none, current, alloc, create, clear, sync_fail, destroy, stream_card, stream_id, release };
thread_local Error fail=none;
struct Allocation {
    size_t bytes;
    int dev;
    char* base;
    bool live;
};
std::mutex memory;
std::vector<Allocation> blocks;
std::atomic<int> open_streams=0, frees=0, syncs=0, failed_frees=0;

int cudaGetDevice(int* d) { *d=device; return fail==current; }
int hipStreamGetDevice(Stream* s,int* d) {
    *d=s && s!=&per_thread && s!=&legacy ? s->device : device;
    return fail==stream_card;
}
int hipStreamGetId(Stream* s,unsigned long long* id) {
    *id=s==&per_thread ? thread_id : s ? s->id : 0;
    return fail==stream_id;
}
int cudaGetLastError() { return 0; }
int cudaMalloc(void** ptr,size_t n) {
    if (fail==alloc) return 1;
    auto* a=new char[n];
    std::memset(a,0x55,n);
    *ptr=a;
    std::lock_guard<std::mutex> hold(memory);
    blocks.push_back({n,device,a,true});
    return 0;
}
int cudaFree(void* ptr) {
    std::lock_guard<std::mutex> hold(memory);
    for (auto& b:blocks) if (b.base==ptr && b.live) {
        assert(b.dev==device);
        ++frees;
        if (fail==release) { ++failed_frees; return 1; }
        b.live=false;
        return 0; // keep the bytes for inspection until the fixture finishes
    }
    std::abort();
}
int cudaStreamCreateWithFlags(Stream** s,int flags) {
    assert(flags==cudaStreamNonBlocking);
    if (fail==create) return 1;
    *s=new Stream{device,999};
    ++open_streams;
    return 0;
}
int cudaMemset(void* p,int v,size_t n) {
    if (fail==clear || fail==release) return 1;
    std::memset(p,v,n);
    return 0;
}
int cudaMemsetAsync(void* p,int v,size_t n,Stream* s) {
    assert(s && s->device==device);
    return cudaMemset(p,v,n);
}
int cudaStreamSynchronize(Stream* s) {
    assert(s && s->device==device);
    ++syncs;
    return fail==sync_fail;
}
int cudaStreamDestroy(Stream* s) {
    assert(s && s->device==device && open_streams>0);
    delete s;
    --open_streams;
    return fail==destroy;
}

#if STRATA_TEST_POOLS234
#include "gfx906_pools234.cuh"
#endif

struct FusedGrArgs {
    float *R, *R_out, *bo_prev, *inj_prev, *w_norm, *lo, *rs, *inject_out, *mixed;
    uint16_t *w_down, *w_up, *w_inject;
    uint8_t *q8_down, *q8_mixed;
    float *s_down, *s_up, eps;
    bool apply;
};
struct dim3 { dim3(unsigned,unsigned,unsigned=1) {} };
thread_local float* captured=nullptr;
thread_local int launches=0;
namespace nhc {
constexpr int HC=4, N=2048, D=HC*N, LR=256;
struct Args {
    float *R, *R_out, *bo, *inj, *wn, *lo, *rs, *inj_out, *mixed, *part;
    uint16_t *wd, *wu, *wi;
    uint8_t *q8;
    unsigned *cnt;
    long long r_stride;
    float eps;
    bool apply;
};
template<int TP> void read_kernel(const Args& a,int t) {
    assert((TP==t || (TP==4 && t==3)) && a.part);
    assert(reinterpret_cast<char*>(a.cnt)==reinterpret_cast<char*>(a.part)+20480);
    ++launches;
    captured=a.part;
}
}
void check_launch(const char*) {}
void hc_norm_kernel(...) { ++launches; }
template<int> void hc_down_kernel(const uint16_t*,const float*,float* part,int,int) {
    ++launches;
    captured=part;
}
void hc_down_sum_kernel(float* part,...) { assert(part==captured); ++launches; }
void router_sum_kernel(float* part,...) { assert(part==captured); ++launches; }
template<int> void hc_up_kernel(...) { ++launches; }
void native_quantize_q8_1(...) { std::abort(); }

namespace strata::kernels {
#include "dispatch.inc"
}
using namespace strata::kernels;
constexpr size_t wide_bytes=size_t(HSL)*kWindowMaxT*HLR*sizeof(float);
struct Input {
    std::vector<float> r=std::vector<float>(64*HD);
    std::vector<float> lo=std::vector<float>(64*HLR);
    std::vector<float> rs=std::vector<float>(64*HS);
    std::vector<float> mixed=std::vector<float>(64*HN);
    FusedGrArgs rows[64]{};
    uint16_t wt=0;
    Input() {
        for (int t=0;t<64;++t) {
            auto& a=rows[t];
            a.R=a.R_out=r.data()+t*HD;
            a.w_down=a.w_up=&wt;
            a.lo=lo.data()+t*HLR;
            a.rs=rs.data()+t*HS;
            a.mixed=mixed.data()+t*HN;
        }
    }
} input;
enum Op { narrow, wide, router };
char* call(Op op,Stream* stream,int t) {
    captured=nullptr;
    launches=0;
    bool q8=false;
    const bool ok=op==narrow ? gfx906_narrow_hc_read(input.rows,t,stream,&q8)
                 :op==wide ? gfx906_wide_hc_read(input.rows,t,nullptr,stream,&q8)
                 :gfx906_wide_router(nullptr,&input.wt,nullptr,nullptr,nullptr,HN,HLR,t,stream);
    assert(!q8 && ok==(captured!=nullptr));
    assert(launches==(ok ? op==narrow ? 1 : op==wide ? 4 : 2 : 0));
    return reinterpret_cast<char*>(captured);
}
int owner(char* p,size_t bytes) {
    assert(p);
    for (auto& b:blocks) {
        const uintptr_t offset=uintptr_t(p)-uintptr_t(b.base);
        if (offset<b.bytes) {
            assert(b.live && offset%bytes==0 && offset+bytes<=b.bytes);
            return b.dev;
        }
    }
    std::abort();
}

void init(int d) {
    device=d;
    gfx906_narrow_init();
    gfx906_wide_init();
}

#if !STRATA_TEST_POOLS234
void reproduce() {
    fail=clear;
    gfx906_narrow_init();
    assert(blocks.size()==1 && blocks.front().live && blocks.front().bytes==82432 && !frees);
    assert(!call(narrow,nullptr,4));
    fail=none;
    init(0);
    Stream a{0,7}, b{0,8}, c{1,7};
    auto* n=call(narrow,nullptr,4);
    assert(n==call(narrow,&a,4));
    auto* w=call(wide,&a,9);
    assert(w==call(router,&b,9));
    init(1);
    assert(owner(call(narrow,&c,2),kSet)==0);
    assert(owner(call(wide,&c,9),wide_bytes)==0);
    std::puts("0067 control reproduced default slot reuse, shared wide sums, both wrong-device pools and 82432 B retained");
}
#else
void failures() {
    assert(!call(narrow,nullptr,4) && !call(wide,nullptr,9));
    for (auto e:{current,alloc,create,clear,sync_fail,destroy,release}) {
        fail=e;
        gfx906_narrow_init();
        assert(!call(narrow,nullptr,1) && open_streams==0);
    }
    assert(frees==5 && failed_frees==1);
    for (auto e:{current,alloc}) {
        fail=e;
        gfx906_wide_init();
        assert(!call(router,nullptr,9) && !call(wide,nullptr,9));
    }
    fail=none;
    size_t before=blocks.size();
    init(-1);
    init(64);
    assert(blocks.size()==before);
    for (int d:{0,1}) {
        init(d);
        init(d);
        for (auto e:{stream_card,stream_id}) {
            fail=e;
            assert(!call(narrow,nullptr,1) && !call(router,nullptr,9) && !call(wide,nullptr,9));
        }
        fail=none;
    }
    assert(blocks.size()==before+4 && syncs==4);
    for (size_t i=before;i<blocks.size();++i) if ((i-before)%2==0) {
        const auto& b=blocks[i];
        assert(b.bytes==82432 && std::all_of(b.base,b.base+b.bytes,[](char x){return x==0;}));
    } else assert(blocks[i].bytes==4*wide_bytes);
}
void isolated() {
    std::set<char*> starts;
    const auto count=blocks.size();
    int checks=0;
    for (int d:{0,1}) {
        device=d;
        Stream a{d,7};
        thread_id=27;
        std::array<Stream*,4> streams{nullptr,&a,&per_thread,&a};
        for (int i=0;i<4;i++) {
            if (i==3) a.id=8; // same handle, a new stream identity
            auto* s=streams[i];
            auto* n=call(narrow,s,4);
            auto* w=call(wide,s,9);
            assert(owner(n,kSet)==d && owner(w,wide_bytes)==d);
            assert(starts.insert(n).second && starts.insert(w).second);
            if (!i) assert(n==call(narrow,hipStreamLegacy,4) && w==call(wide,hipStreamLegacy,9));
            if (s==&a) device=1-d; // explicit stream owns the storage even on a different calling thread
            for (int t=1;t<=64;++t) {
                assert(call(narrow,s,t)==(t<=4 ? n : nullptr));
                for (auto op:{wide,router}) assert(call(op,s,t)==(t>=9 && t<=kWindowMaxT ? w : nullptr));
                checks+=3;
            }
            device=d;
        }
        thread_id=28;
        for (auto op:{narrow,wide,router}) assert(!call(op,&per_thread,op==narrow ? 3 : 9));
        assert(call(narrow,nullptr,4) && call(wide,nullptr,9));
    }
    assert(starts.size()==16 && blocks.size()==count && checks==1536);
}
void concurrent() {
    const auto before=blocks.size();
    constexpr int n=16, rounds=400;
    std::array<Stream,4> streams{};
    for (int j=0;j<4;++j) streams[j]={2,static_cast<unsigned long long>(j+1)};
    std::array<char*,n> small{},large{};
    std::vector<std::thread> threads;
    std::atomic<int> entered{0};
    for (int i=0;i<n;++i) threads.emplace_back([&,i]{
        ++entered;
        while (entered<n) std::this_thread::yield();
        init(2);
        auto* s=&streams[i%4];
        small[i]=call(narrow,s,1);
        large[i]=call(wide,s,9);
        for (int j=0;j<rounds;++j) {
            assert(call(narrow,s,j%4+1)==small[i]);
            assert(call(j%2 ? wide : router,s,9)==large[i]);
        }
    });
    for (auto& t:threads) t.join();
    assert(blocks.size()==before+2 && !open_streams);
    for (int i=0;i<n;++i) {
        assert(owner(small[i],kSet)==2 && owner(large[i],wide_bytes)==2);
        for (int j=0;j<n;++j) {
            assert((small[i]==small[j])==(i%4==j%4));
            assert((large[i]==large[j])==(i%4==j%4));
        }
    }
    std::printf("trial T<=%d, 1536 dispatches, 16 threads, %d repeated lookups, 9 setup failures, 4 identity failures\n",
                kWindowMaxT,2*rounds*n);
}
#endif
int main(int argc,char**) {
    if (argc>1) {
        init(0);
        assert(blocks.empty() && !call(narrow,nullptr,4) && !call(wide,nullptr,9) && !call(router,nullptr,9));
        return 0;
    }
#if STRATA_TEST_POOLS234
    failures();
    isolated();
    concurrent();
#else
    reproduce();
#endif
    for (auto& b:blocks) delete[] b.base;
}
