#!/usr/bin/env python3
"""Emit a stand-alone IQ1_S compilation comparison from pinned Maya sources."""
import subprocess
import sys
from pathlib import Path

src = subprocess.check_output([sys.executable, Path(__file__).with_name("maya_iq1.py"), sys.argv[1]], text=True)
base = src.split("template <int NT, int nb>")[0]
types, body = base.split("alignas(64) static const uint64_t iq1s_grid[]=")
print(types.replace("#define IQ_AVX2\n", '#define IQ_AVX2 __attribute__((target("avx2,fma")))\n'))
print("#ifdef METHOD\nnamespace METHOD {")
print("alignas(64) static const uint64_t iq1s_grid[]=" + body)
print(r"""
void run(const block_iq1_s* w, int nb, const block_q8_K* const* a, float* const* out,
         int row, int nt) {
    auto kernel = nt == 1 ? iq1s_rows_avx2<1> : nt == 2 ? iq1s_rows_avx2<2> : iq1s_rows_avx2<4>;
    kernel((const uint8_t*)w, nb*50, nb, a, out, row, row+64);
}
}
#else
#include <atomic>
#include <barrier>
#include <thread>
#include <sched.h>
#include <cstdlib>
using Fn = void(const block_iq1_s*, int, const block_q8_K* const*, float* const*, int, int);
#define DECLARE(name) namespace name { extern int g_iq1_fma; Fn run; }
DECLARE(reference)
DECLARE(tuned)
DECLARE(nativecpu)
DECLARE(llvm)
DECLARE(llvmcpu)
static Fn* methods[] = {reference::run, tuned::run, nativecpu::run, llvm::run, llvmcpu::run};
static void pin(int core) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(core, &set);
    if (sched_setaffinity(0, sizeof(set), &set)) std::abort();
}
int main() {
    constexpr int threads=15, rows=122880;
    pin(1);
    std::mt19937 rng(1214);
    std::vector<block_iq1_s> w(rows*20);
    std::vector<block_q8_K> x(4*20);
    std::vector<float> results(4*rows), control(4*rows);
    for (auto& b : w) {
        b.d=0x2000+rng()%4096;
        for(auto& q:b.qs) q=rng();
        for(auto& h:b.qh) h=rng();
    }
    for (auto& b : x) {
        b.d=0.001f*(1+rng()%100);
        for(int i=0;i<256;i++) {
            b.qs[i]=int(rng()%256)-128;
            b.bsums[i/16]+=b.qs[i];
        }
    }
    std::barrier sync(threads+1);
    std::atomic<int> next{0};
    std::vector<std::thread> pool;
    int nb=0, nt=0, method=0;
    const block_q8_K* a[]={x.data(),x.data()+20,x.data()+40,x.data()+60};
    for(int id=0;id<threads;id++) pool.emplace_back([&,id] {
        pin(2*id);
        while(true) {
            sync.arrive_and_wait();
            if(method<0) return;
            for (;;) {
                int row=next.fetch_add(64,std::memory_order_relaxed);
                if(row>=rows) break;
                float* out[4];
                for(int t=0;t<nt;t++) out[t]=results.data()+t*rows+row;
                methods[method](w.data(),nb,a,out,row,nt);
            }
            sync.arrive_and_wait();
        }
    });
    auto measure=[&](int v) {
        method=v;
        next.store(0);
        auto start=std::chrono::steady_clock::now();
        sync.arrive_and_wait();
        sync.arrive_and_wait();
        return std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();
    };
    puts("nb,nt,round,compiler,before_us,test_us,after_us");
    for(int blocks:{9,20}) for(int tokens:{1,2,4}) {
        nb=blocks; nt=tokens;
        for(int m=0;m<4;m++) {
            reference::g_iq1_fma=tuned::g_iq1_fma=nativecpu::g_iq1_fma=llvm::g_iq1_fma=llvmcpu::g_iq1_fma=m;
            measure(0);
            control=results;
            for(int v=1;v<=4;v++) {
                std::fill(results.begin(),results.end(),NAN);
                measure(v);
                if(memcmp(results.data(),control.data(),nt*rows*sizeof(float))) {
                    fprintf(stderr,"mismatch %d %d %d %d\n",nb,nt,m,v);
                    std::abort();
                }
            }
        }
        for(int i=0;i<12;i++) for(int j=0;j<4;j++) {
            int v=1+(i+j)%4;
            double before=measure(0), test=measure(v), after=measure(0);
            printf("%d,%d,%d,%d,%.3f,%.3f,%.3f\n",nb,nt,i,v,before,test,after);
        }
    }
    method=-1;
    sync.arrive_and_wait();
    for(auto& t:pool) t.join();
}
#endif
""")
