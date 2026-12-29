// Run the two extracted attention kernels with a 256-thread coroutine scheduler.
#include "gfx906_lanes.hpp"
#include <bit>
#include <random>

using std::max;
using std::min;
struct alignas(16) float4 { float x,y,z,w; };
struct alignas(16) uint4 { uint16_t bits[8]; };
static float __uint_as_float(uint32_t x) { return std::bit_cast<float>(x); }
static uint32_t __float_as_uint(float x) { return std::bit_cast<uint32_t>(x); }
static void pdl_wait() {}
static void pdl_trigger() {}
#define MAYA_USE_HIP 1
#include "types.inc"
static const char* architecture = "gfx906";
static float bf16f(uint16_t x) { return __uint_as_float(uint32_t(x)<<16); }
static float fp8_rt(float x) { return e4m3_round(x); }

// Only the in-place inverse rotation with FP8 rounding is eligible.
// Fail if any of the paths for a different transform runs.
#define block_sum(...) (std::abort(),0.f)
#define rsqrtf(...) (std::abort(),0.f)
#define e2m1_rt(...) (std::abort(),0.f)
#define e2m1_code(...) (std::abort(),0u)
#define e4m3_code(...) (std::abort(),0u)
#define f2bf16(...) (std::abort(),0u)
#define __half_as_ushort(...) (std::abort(),0u)
#define __float2int_rn(...) (std::abort(),0)
#include "kernels.inc"

static void dispatch(Finish f) {
    AttnRows a{};
    const auto valid = [&](const Finish* arg) { return use_shape200(a,arg,64,512,4); };
    assert(valid(&f) && !valid(nullptr));
    for (const char* name : {"gfx90a","gfx906,gfx1100","gfx9060",""}) {
        architecture = name;
        assert(!valid(&f));
    }
    architecture = "gfx906";
    a.gen = 1; assert(!valid(&f)); a.gen = 0;
    a.tree = 1; assert(!valid(&f)); a.tree = 0;
    for (int h : {32,63,64,65,128})
        for (int d : {64,256,511,512,1024})
            for (int T = 0; T <= kWin; ++T)
                assert(use_shape200(a,&f,h,d,T) == (h==64 && d==512 && T>0 && T<=7));
    float x{};
    uint16_t y{};
    int z{};
#define REJECT(field,value) do { Finish off=f; off.field=value; assert(!valid(&off)); } while (0)
    REJECT(w,&x); REJECT(dst,&y); REJECT(pdst,(uint8_t*)&x); REJECT(q8,(int8_t*)&x);
    REJECT(pos_ptr,&z); REJECT(quant,0); REJECT(quant,2); REJECT(inverse,0);
    REJECT(vpp,32); REJECT(pos_step,2); REJECT(rd,-2); REJECT(rd,63); REJECT(rd,514);
    REJECT(freqs,nullptr);
#undef REJECT
}

int main() {
    std::mt19937 rng(200);
    auto sample = [&]() { return (int(rng()%2049u)-1024)*0x1p-10f; };
    float freqs[256], sink[64];
    for (int j=0;j<256;++j) freqs[j] = 1.0f/(j+1);
    for (auto& f:sink) f=sample();
    Finish f{};
    f.vpp=64; f.freqs=freqs; f.rd=64; f.inverse=1; f.quant=1;
    dispatch(f);
    constexpr int counts[]{0,1,2,31,32,63,64,65,127,128,129,255,511,1024};
    constexpr int windows[]{1,31,32,63,64,65,127,128};
    constexpr int rotations[]{0,2,32,64,128,256,510,512};
    constexpr int D=512,H=64;
    unsigned tiles=0,outputs=0,nonzero=0;
    for (int i=0;i<224;++i) {
        const int T=1+i%7,h=(17*i)%H,t=(i/7)%T;
        const int start=i%5,nwin=windows[i%8],nsel=counts[(i/8)%14],cap=nsel+1;
        f.pos=(i%4==0 ? 0 : i%4==1 ? 16384 : 999999-i);
        f.rd=rotations[(i/3)%8];
        if (!f.rd && (i&1)) f.freqs=nullptr; else f.freqs=freqs;
        AttnRows a{};
        a.win0[t]=start; a.nwin[t]=nwin; a.nsel[t]=nsel;
        assert(use_shape200(a,&f,H,D,T));
        blockIdx = {h,t,0}; gridDim = {H,T,1};
        const size_t base = (size_t(t)*H+h)*D;
        std::vector<float> q(base+D,0);
        std::vector<uint16_t> win((start+nwin)*D), kv((size_t(t)*cap+nsel+1)*D);
        std::vector<int> dummy(T*cap);
        const auto key = [&]() { return uint16_t(__float_as_uint(i%11==0 ? 0.0f : sample())>>16); };
        for (int j=0;j<D;++j) q[base+j]=sample();
        for (auto& x:win) x=key();
        for (size_t j=size_t(t)*cap*D;j<kv.size();++j) kv[j]=key();
        const float scale=1.f/std::sqrt(float(D));
        constexpr float sentinel = 987654.f;
        std::vector<float> ref(base+D+16,sentinel),trial(ref),fallback(ref);
        auto run = [&](int mode) {
            // Use a real dummy pointer for the old contiguous kernel's unused selection table.
            const int stages=run_block(256,[&]() {
                if (mode==0) return original<true,0,true>(q.data(),win.data(),kv.data(),dummy.data(),cap,a,
                                                         sink,H,D,scale,ref.data(),f);
                if (mode==1) return candidate<true,0,true,true>(q.data(),win.data(),kv.data(),nullptr,cap,a,
                                                              sink,H,D,scale,trial.data(),f);
                return candidate<true,0,true,false>(q.data(),win.data(),kv.data(),nullptr,cap,a,
                                                     sink,H,D,scale,fallback.data(),f);
            });
            assert(stages==2+4*((nsel+nwin+63)/64));
        };
        run(0); run(1); run(2);
        assert(!std::memcmp(ref.data(),trial.data(),ref.size()*sizeof(float)));
        assert(!std::memcmp(ref.data(),fallback.data(),ref.size()*sizeof(float)));
        for (size_t j=0;j<ref.size();++j) {
            if (j<base || j>=base+D) { assert(ref[j]==sentinel); continue; }
            assert(ref[j]!=sentinel && std::isfinite(ref[j]));
            nonzero+=ref[j]!=0.f;
            ++outputs;
        }
        tiles+=(nsel+nwin+63)/64;
    }
    assert(nonzero>outputs/2);
    std::printf("PASS  224 blocks per arm, %u sparse tiles, %u output floats (%u nonzero) and guarded dispatch\n",
                tiles,outputs,nonzero);
}
