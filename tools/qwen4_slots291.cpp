// CPU replay of one Q4_K expert group. Feed the deployed packing and trial
// reader identical bytes, then compare lanes, both wave halves and all writes.
#include "gfx906_wave.hpp"
#include <algorithm>
#include <array>
#include <vector>
using std::size_t;
using std::uint8_t;
using std::uint16_t;
using std::uint32_t;

struct uint4 { unsigned x, y, z, w; };
struct half2 { uint16_t x, y; };
struct float2 { float x, y; };
struct alignas(4) block_q4_K { half2 dm; uint8_t scales[12], qs[128]; };
struct alignas(4) block_q8_1 { half2 ds; int8_t qs[32]; };
static_assert(sizeof(block_q4_K) == 144 && sizeof(block_q8_1) == 36 && sizeof(int) == 4);
static constexpr int QR4_K = 2, QI8_1 = 8;
static float widen(uint16_t h) {
    const int e = (h >> 10) & 31;
    if (e == 31) std::abort();
    float f = std::ldexp(float((h & 1023) + (e ? 1024 : 0)), e ? e-25 : -24);
    return h & 0x8000 ? -f : f;
}
static float2 __half22float2(half2 h) { return {widen(h.x), widen(h.y)}; }
static float __low2float(half2 h) { return widen(h.x); }
static int ggml_cuda_dp4a(unsigned a, unsigned b, int c) {
    for (int i = 0; i < 32; i += 8)
        c += int(int8_t(a >> i)) * int(int8_t(b >> i));
    return c;
}
static uint32_t perm291(uint32_t hi, uint32_t lo, unsigned sel) {
    const uint64_t table = (uint64_t(hi) << 32) | lo;
    uint32_t v = 0;
    for (int i = 0; i < 32; i += 8) {
        const unsigned k = (sel >> i) & 255;
        if (k >= 8) std::abort();
        v |= uint32_t((table >> (8*k)) & 255) << i;
    }
    return v;
}

#define __builtin_amdgcn_perm perm291
#define __shfl_xor_sync shuffle
#define __builtin_amdgcn_ds_swizzle swizzle
#define __builtin_amdgcn_mov_dpp dpp
#define __float_as_int(x) (x)
#define __int_as_float(x) (x)
#include "read291.inc"

template<int T> using Split = S27<T>;
struct Layout { int64_t n_embd, n_ff; size_t d_row, down_off; };
struct Grid { unsigned x; };
static unsigned headers, partials, stores, guards, copies, fallbacks;
static Wave sums[4][4][2][4];  // wave, pass, row, active position

static void reject(bool good, int code) { if (!good) std::exit(code); }

#ifdef TEST_BATCH298
using NativeExpertLayout = Layout;
#include "batch298.inc"
#endif

// Run the extracted body in phases. All 256 lanes reach the barrier before
// any reads. Capture each lane before reduction, then replay its writer.
template<int Phase, int TD=12, int NT=256, bool SKIP_HOT=false, bool NV16_SUB8=false, bool HALO_SUB512=false>
static void run(int tid, Grid blockIdx, Layout L, const uint8_t* blob, const block_q8_1* hq,
                int e0, int e1, const int* ent_dst, int* sh_raw, float* out, bool& entered) {
    const int lane = tid & 31, warp = tid >> 5;
    entered = false;
#include "slots291.inc"
}

static uint32_t next_word() {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}
static void random_bytes(void* data, size_t n) {
    auto* p = static_cast<uint8_t*>(data);
    while (n--) *p++ = uint8_t(next_word());
}

static void check_header(const block_q4_K* row, int k, int lane) {
    auto a = S27<12>::load(row, k, lane * 2);
    auto b = weight291(reinterpret_cast<const uint8_t*>(row), k, lane);
    reject(!std::memcmp(a.v,b.v,sizeof(a.v)) && !std::memcmp(a.aux,b.aux,sizeof(a.aux)) &&
           !std::memcmp(&a.dm,&b.dm,sizeof(a.dm)), 2);
    ++headers;
}

static void check_bits() {
    std::array<block_q4_K,2> row{};
    // Cover every header bit alone, every byte value in every scale position
    // and all low/high six-bit combinations for each of the eight columns.
    for (unsigned j = 0; j < 16; ++j) {
        for (unsigned v = 0; v < 256; ++v) {
            row.fill({});
            auto* p = reinterpret_cast<uint8_t*>(row.data());
            p[j] = v;
            p[144+j] = v ^ 255;
            for (int lane = 0; lane < 16; ++lane)
                for (int k = 0; k < 2; ++k) check_header(row.data(),k,lane);
        }
    }
    for (int i = 0; i < 8; ++i) for (int a = 0; a < 64; ++a) for (int b = 0; b < 64; ++b) {
        random_bytes(row.data(),sizeof(row));
        uint8_t* s = row[0].scales;
        if (i < 4) {
            s[i] = (s[i] & 192) | a;
            s[i+4] = (s[i+4] & 192) | b;
        } else {
            s[i-4] = (s[i-4] & 63) | ((a & 48) << 2);
            s[i] = (s[i] & 63) | ((b & 48) << 2);
            s[i+4] = (a & 15) | ((b & 15) << 4);
        }
        check_header(row.data(),0,(i/2)*4+(b&3));
    }
}

template<int N> static void exercise(int n, int e0, int seed) {
    constexpr float marker = 0x1.34p+110f;
    constexpr int slots = N == 1 ? 6 : 9;
    const int dst[9] = {3,1,4,0,2,5,8,7,6};
    const int pad = 1 + seed % 3;
    std::vector<block_q4_K> weights(pad+2*(n+64));
    std::array<block_q8_1,16*slots> hq;
    random_bytes(weights.data(),weights.size()*144);
    random_bytes(hq.data(),sizeof(hq));
    for (auto& w : weights) { w.dm.x &= 0xcfff; w.dm.y &= 0xcfff; }
    for (auto& q : hq) q.ds.x &= 0xcfff;
    const Layout L{n,512,288,size_t(pad)*144};
    std::vector<float> out(n*slots+64,marker), expected=out;
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(weights.data());
    for (unsigned x = 0; x < unsigned((n+63)/64); ++x) {
        Grid grid{x};
        std::array<block_q8_1,16*N+2> shared{};
        int* raw = reinterpret_cast<int*>(shared.data()+1);
        auto* bytes = reinterpret_cast<uint8_t*>(shared.data()+1);
        const auto* input = hq.data()+16*e0;
        bool entered = false;
        auto skip = [&](Layout alt, int entries) {
            run<0>(0,grid,alt,blob,hq.data(),e0,e0+entries,dst,raw,out.data(),entered);
            reject(!entered,3);
            ++fallbacks;
        };
#ifdef TEST_BATCH298
        for (int cn : {5,8}) skip(L,cn);
        auto other = [&](auto invoke) {
            invoke(0,grid,L,blob,hq.data(),e0,e0+N,dst,raw,out.data(),entered);
            reject(!entered,3);
            ++fallbacks;
        };
        other(run<0,13>);
        other(run<0,12,512>);
        other(run<0,12,256,true>);
        other(run<0,12,256,false,true>);
        other(run<0,12,256,false,false,true>);
#else
        for (int cn : {2,3,4,5,8}) skip(L,cn);
#endif
        skip({n,256,288,L.down_off},N);
        skip({n,512,296,L.down_off},N);
        if ((x+1)*64 > unsigned(n)) {
            skip(L,N);
            continue;
        }
        for (int tid=255; tid>=0; --tid) {
            run<0>(tid,grid,L,blob,hq.data(),e0,e0+N,dst,raw,out.data(),entered);
            reject(entered,3);
        }
        reject(!std::memcmp(input,bytes,576*N),3);
        for (int k : {0,16*N+1}) {
            const block_q8_1 zero{};
            reject(!std::memcmp(&zero,&shared[k],36),3);
        }
        ++copies;
        for (int tid=0; tid<256; ++tid) {
            run<1>(tid,grid,L,blob,hq.data(),e0,e0+N,dst,raw,out.data(),entered);
            reject(entered,3);
        }
        for (int wave=0; wave<4; ++wave) for (int p=0; p<4; ++p) {
            auto& current = sums[wave][p];
            Wave a[N], b[N];
            std::copy_n(current[0],N,a);
            std::copy_n(current[1],N,b);
            fold278(a,b);
            for (int side=0; side<2; ++side) for (int j=0; j<N; ++j) {
                Wave ref{};
                for (int i=0; i<64; ++i) {
                    const int row = x*64+p*16+wave*2+i/32+side*8;
                    const int block = (i%32)/16, lane = i%16;
                    const auto* w = weights.data()+pad+row*2;
                    check_header(w,block,lane);
                    const auto r = S27<12>::load(w,block,lane*2);
                    ref.x[i] = 0.0f + S27<12>::apply(r,input+16*j+block*8,lane*2);
                    reject(same(ref.x[i],current[side][j].x[i]),4);
                    ++partials;
                }
                ref = warp_sum(ref);
                for (int i : {0,32}) {
                    const int row = x*64+p*16+wave*2+i/32+side*8;
                    reject(same(ref.x[i],(side ? b : a)[j].x[i]),5);
                    expected[dst[e0+j]*n+row] = ref.x[i];
                    ++stores;
                }
            }
            std::copy_n(a,N,current[0]);
            std::copy_n(b,N,current[1]);
        }
        for (int tid=0; tid<256; ++tid) {
            run<2>(tid,grid,L,blob,hq.data(),e0,e0+N,dst,raw,out.data(),entered);
            reject(entered,3);
        }
        reject(!std::memcmp(out.data(),expected.data(),out.size()*sizeof(float)),6);
    }
    guards += std::count(out.begin(),out.end(),marker);
}

template<int N> static void suite() {
    for (int seed=0; seed<6; ++seed) {
        for (int n=1; n<=130; ++n) exercise<N>(n,seed,seed);
        for (int n : {511,512,513,2047,2048,2049}) exercise<N>(n,seed,seed);
    }
}

int main() {
    check_bits();
    suite<1>();
#ifdef TEST_BATCH298
    suite<2>();
    suite<3>();
    suite<4>();
    const char* label = "batch298";
#else
    const char* label = "slots291";
#endif
    std::printf("PASS  %s headers=%u partials=%u stores=%u guards=%u copies=%u fallbacks=%u\n",
                label,headers,partials,stores,guards,copies,fallbacks);
}
