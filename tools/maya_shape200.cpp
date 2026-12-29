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
#if TEST_DUAL
static size_t key_reads=0, value_reads=0;
static void read_key(uint32_t (&bits)[8], const uint16_t* src) {
    std::memcpy(bits,src,sizeof(bits));
    ++key_reads;
}
static uint32_t read_value(const uint16_t* src) {
    uint32_t bits;
    std::memcpy(&bits,src,sizeof(bits));
    ++value_reads;
    return bits;
}
#endif
#include "kernels.inc"

#if TEST_DUAL
static constexpr auto eligible = use_dual203;
static constexpr int first_width = 4;
#else
static constexpr auto eligible = use_shape200;
static constexpr int first_width = 1;
#endif

static void dispatch(Finish f) {
    AttnRows a{};
    const auto valid = [&](const Finish* arg) { return eligible(a,arg,64,512,4); };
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
                assert(eligible(a,&f,h,d,T) == (h==64 && d==512 && T>=first_width && T<=7));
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

#if TEST_HOT
static void check_pairs(Finish f) {
    constexpr float inf = INFINITY;
    constexpr float edge[] = {
        0.f, -0.f, FLT_TRUE_MIN, -FLT_TRUE_MIN, FLT_MIN, -FLT_MIN, 1.e-4f,
        0x1p-10f, 3*0x1p-10f, 0.9375f, 1.0625f, 1.1875f, 400.f, 432.f, 448.f,
        0x1p+100f, -0x1p+100f, FLT_MAX, -FLT_MAX, inf, -inf, NAN
    };
    std::mt19937 rng(202);
    float src[512], ref[512], result[512];
    unsigned n=0;
    for (f.rd=0;f.rd<=512;f.rd+=2) for (int kind=0;kind<5;++kind) {
        const int t=f.rd%7;
        const float den=kind==4 ? 1.125f : 1.f;
        f.pos=kind==0 ? 0 : 999999;
        for (int j=0;j<512;++j) {
            // Same scale within one group, sharp transitions between adjacent groups.
            const int group=j/32;
            float value=edge[(j+f.rd)%std::size(edge)];
            if (kind==0) value=std::ldexp(j%32==31 ? 448.f : edge[j%15],group*6-48);
            if (kind==1) value=std::ldexp((group%2 ? 1.f : -1.f)*float(j%32),group%2 ? -25 : 17);
            if (kind==2) value=group%3 ? std::nextafter(value,j%2 ? inf : -inf) : NAN;
            if (kind==4) value=__uint_as_float((rng()&0x807fffffu)|((rng()%244u)<<23));
            src[j]=value;
            ref[j]=value/den;
            result[j]=123.5f;
        }
        assert(run_block(256,[&]() {return original_finish<false>(ref,512,f,f.pos+t,nullptr,0);})==0);
        assert(run_block(256,[&]() {return pair_finish(result,src,f,t,den);})==0);
        assert(!std::memcmp(ref,result,sizeof(ref)));
        n+=512;
    }
    std::printf("PASS  %u register finish values across 257 rotary widths and 5 input families\n",n);
}
#endif

int main() {
    std::mt19937 rng(200);
    auto sample = [&]() { return (int(rng()%2049u)-1024)*0x1p-10f; };
    float freqs[256], sink[64];
    for (int j=0;j<256;++j) freqs[j] = 1.0f/(j+1);
    for (auto& f:sink) f=sample();
    Finish f{};
    f.vpp=64; f.freqs=freqs; f.rd=64; f.inverse=1; f.quant=1;
    dispatch(f);
#if TEST_HOT
    check_pairs(f);
#endif
    constexpr int counts[]{0,1,2,31,32,63,64,65,127,128,129,255,511,1024};
    constexpr int windows[]{1,31,32,63,64,65,127,128};
    constexpr int rotations[]{0,2,32,64,128,256,510,512};
    constexpr int D=512,H=64;
    unsigned tiles=0,outputs=0,nonzero=0;
    constexpr int heads = TEST_DUAL ? 2 : 1, cases = TEST_DUAL ? 448 : 224;
    bool covered[8][32]{};
    for (int i=0;i<cases;++i) {
        const int T=first_width+i%(8-first_width);
        const int h=TEST_DUAL ? 2*((i/4+17*i)%32) : (17*i)%H;
        const int t=(i/(8-first_width))%T;
        covered[T][h/2]=true;
        const int test=TEST_DUAL ? i/4 : i;
        const int start=i%5,nwin=windows[test%8],nsel=counts[(test/8)%14],cap=nsel+1;
        f.pos=(test%4==0 ? 0 : test%4==1 ? 16384 : 999999-i);
        f.rd=rotations[(i/3)%8];
        if (!f.rd && (i&1)) f.freqs=nullptr; else f.freqs=freqs;
        AttnRows a{};
        a.win0[t]=start; a.nwin[t]=nwin; a.nsel[t]=nsel;
        assert(eligible(a,&f,H,D,T));
        blockIdx = {h,t,0}; gridDim = {H,T,1};
        const size_t base = (size_t(t)*H+h)*D;
        std::vector<float> q(base+heads*D,0);
        std::vector<uint16_t> win((start+nwin)*D), kv((size_t(t)*cap+nsel+1)*D);
        std::vector<int> dummy(T*cap);
        const auto key = [&]() { return uint16_t(__float_as_uint(i%11==0 ? 0.0f : sample())>>16); };
        for (int j=0;j<heads*D;++j) q[base+j]=sample();
        for (auto& x:win) x=key();
        for (size_t j=size_t(t)*cap*D;j<kv.size();++j) kv[j]=key();
        const float scale=1.f/std::sqrt(float(D));
        constexpr float sentinel = 987654.f;
        std::vector<float> ref(base+heads*D+16,sentinel),trial(ref);
#if !TEST_DUAL
        std::vector<float> fallback(ref);
#endif
        auto run = [&](int mode) {
            // Use a real dummy pointer for the old contiguous kernel's unused selection table.
            const int stages=run_block(256,[&]() {
                if (mode==0) return original<true,0,true>(q.data(),win.data(),kv.data(),dummy.data(),cap,a,
                                                         sink,H,D,scale,ref.data(),f);
#if TEST_DUAL
                return candidate<true>(q.data(),win.data(),kv.data(),cap,a,sink,H,scale,trial.data(),f);
#else
                if (mode==1) return candidate<true,0,true,true>(q.data(),win.data(),kv.data(),nullptr,cap,a,
                                                              sink,H,D,scale,trial.data(),f);
                return candidate<true,0,true,false>(q.data(),win.data(),kv.data(),nullptr,cap,a,
                                                     sink,H,D,scale,fallback.data(),f);
#endif
            });
            assert(stages==2-((TEST_HOT || TEST_DUAL) && mode==1)+4*((nsel+nwin+63)/64));
        };
        for (int j=0;j<heads;++j) { blockIdx.x=h+j; run(0); }
        blockIdx.x=h/heads;
        gridDim.x=H/heads;
#if TEST_DUAL
        key_reads=value_reads=0;
#endif
        run(1);
#if TEST_DUAL
        assert(key_reads==size_t(nwin+nsel)*32 && value_reads==size_t(nwin+nsel)*256);
#else
        run(2);
        assert(!std::memcmp(ref.data(),fallback.data(),ref.size()*sizeof(float)));
#endif
        assert(!std::memcmp(ref.data(),trial.data(),ref.size()*sizeof(float)));
        for (size_t j=0;j<ref.size();++j) {
            if (j<base || j>=base+heads*D) { assert(ref[j]==sentinel); continue; }
            assert(ref[j]!=sentinel && std::isfinite(ref[j]));
            nonzero+=ref[j]!=0.f;
            ++outputs;
        }
        tiles+=(nsel+nwin+63)/64;
    }
    assert(nonzero>outputs/2);
    if (TEST_DUAL) for (int t=4;t<=7;++t) for (bool hit:covered[t]) assert(hit);
    std::printf("PASS  %d control and %d trial blocks, %u trial tiles, %u output floats (%u nonzero)"
                " and guarded dispatch\n",cases*heads,cases,tiles,outputs,nonzero);
}
