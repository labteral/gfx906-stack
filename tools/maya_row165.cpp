// CPU simulation only. The extracted #140 harness records raw FP32 bits before
// each shuffle. No HIP scheduling, instruction lowering or BLAS is simulated.
#include <atomic>
#include "cpu.inc"

constexpr int K = 1280, stride = 1050, packed = kQ6Packed140;
static_assert(packed == 0x165006 && K / 256 * 210 == stride);
template<> inline void load_tab<packed>(uint32_t*) { static_assert(Ty<packed>::TAB == 0); }

// Execute the real FP16 row writer and both decode_values outputs. Simulate
// the HIP half conversion with the host compiler's IEEE binary16 conversion.
#define DS4_TEST_Q6140 1
#define __host__
#define __align__(n) alignas(n)
using cudaStream_t = int;
constexpr int cudaSuccess = 0;
int cudaGetLastError() { return cudaSuccess; }
template<int T, bool CT> constexpr int kTabW = 1;
template<int T, bool CT> void load_tab_k(uint32_t*);
struct alignas(16) uint4 { uint32_t v[4]; };
_Float16 __float2half_rn(float x) { return (_Float16)x; }
uint16_t __half_as_ushort(_Float16 x) { return std::bit_cast<uint16_t>(x); }
Dim gridDim{}, blockDim{};
template<class F, class... A>
void pdl_launch(F kernel, unsigned grid, int threads, int, int, A... args) {
    gridDim.x = (int)grid;
    blockDim.x = threads;
    for (blockIdx.x = 0; blockIdx.x < gridDim.x; ++blockIdx.x)
        for (threadIdx.x = 0; threadIdx.x < threads; ++threadIdx.x) kernel(args...);
}
#include "prompt.inc"

namespace gg {
namespace iq { using ::mv_supported; using ::block_values; using ::row_bytes; using ::f16_rows; }
void fail(const char* msg) { ::check(false, msg); }
void check(const char*) {}  // No asynchronous runtime in the CPU fixture.
#include "views.inc"
} // namespace gg

namespace routing {
// Instantiate the host selector with launch descriptors and a simulated
// discrete 64-CU device. The numerical lane tests below use the real kernels.
#define MAYA_USE_HIP 1
struct dim3 { unsigned x, y; dim3(unsigned a, unsigned b) : x(a), y(b) {} };
struct Launch { int type, nc, r; bool hold; };
template<int T, int NC, bool Wide = false> constexpr Launch mv_kernel{T, NC, 0, false};
template<int NC, int T> constexpr Launch mv_q6k_lpr8_kernel{T, NC, -1, false};
template<int T, int NC, int R, bool Wide = false, bool Hold = (NC >= 8)>
constexpr Launch mv_rows_kernel{T, NC, R, Hold};
template<int T, class... A> void mv_heads_nc(A...) {}
int dev_sm_count() { return 64; }
bool q8_wide() { return false; }
constexpr int cudaDevAttrIntegrated = 0, cudaDevAttrMultiProcessorCount = 1;
int cudaGetDevice(int* d) { *d = 0; return 0; }
int cudaDeviceGetAttribute(int* v, int what, int) { *v = what ? 64 : 0; return 0; }
int cudaOccupancyMaxActiveBlocksPerMultiprocessor(int* n, Launch, int, int) { *n = 1; return 0; }
static std::vector<Launch> trace;
void pdl_launch(Launch op, dim3 g, int threads, int, int, const Jobs& jobs) {
    check(threads == 256 && g.y > 0 && g.y <= kMaxJobs, "launch size");
    for (unsigned j = 0; j < g.y; ++j) {
        check(jobs.j[j].type == op.type && jobs.j[j].ncol <= op.nc, "mixed launch");
        trace.push_back(op);
    }
}
#include "dispatch.inc"

static void test(const uint8_t* w) {
    check(mv_supported(packed) && !supported(packed) && !expert_supported(packed) &&
          !down_supported(packed) && expert_supported(kQ6_K), "dense only");
    check(!mv_supported(0x140006) && !mv_supported(0x162006) &&
          gg::type_row_bytes(packed,K) == stride, "private format");
    MvJob q{};
    q.w = w; q.ld = stride; q.k = K; q.n = 32768; q.type = packed;
    for (int c = 1; c <= 16; ++c) {
        trace.clear();
        q.ncol = c;
        check(mv(&q, 1, 0) && trace.size() == 1, "dispatch");
        const Launch l = trace.front();
        check(l.nc == (c <= 4 ? c : c <= 6 ? 6 : c <= 8 ? 8 : 16) &&
              l.r == (c <= 6 ? -1 : c <= 8 ? 2 : 0) && l.hold == (c == 7 || c == 8), "HIP default");
    }
    q.ncol = 1;
    MvJob jobs[] = {q,q,q};
    jobs[1].type = kQ6_K;
    jobs[2].ncol = 7;
    trace.clear();
    check(mv(jobs, 3, 0) && trace.size() == 3 && trace[0].r == 2 && trace[1].type == packed &&
          trace[2].type == kQ6_K && trace[2].r == -1, "same shape, different tags");
    jobs[1].k = 8192; jobs[1].n = 5120; jobs[1].ld = 6720;
    trace.clear();
    check(mv(jobs, 3, 0) && trace.size() == 3 && trace[0].type == packed && trace[1].type == packed &&
          trace[0].nc == 8 && trace[0].r == 2 && trace[2].type == kQ6_K, "tag grouping");
    jobs[2].ld = 6720;
    check(!mv(jobs, 3, 0), "late invalid stride");
    jobs[1].type = packed;
    check(!mv(jobs + 1, 1, 0), "crossed wo_b");
    check(!mv_heads(q, 1, 0, 0, 0, 0, 0), "strided head");
    for (int i = 0; i < 64; ++i) check(row165_ok(w+i,K,1,stride) == !(i&1), "alignment");
    for (int n : {-1, 0, 32769}) check(!row165_ok(w,K,n,stride), "bad N");
    for (int k : {0, 1024, 1536, 8192}) check(!row165_ok(w,k,1,stride), "bad K");
    check(!row165_ok(nullptr,K,1,stride) && !row165_ok(w,K,1,stride+2), "pointer or pitch");
    alignas(16) uint16_t half[K];
    float sub[K], tile[K];
    check(!f16_rows(packed,w+1,K,1,half,K,0) && !f16_rows(packed,w,K,1,half,K-8,0) &&
          !decode_values(packed,w,1024,1,sub,tile,0) && !decode_values(packed,w+1,K,1,sub,tile,0),
          "prompt guards");
}
} // namespace routing

// Recover #140's aligned block representation, then its independent inverse
// reconstructs the original GGUF bits. Address scales byte by byte.
static void inverse_row(const uint8_t* original, const uint8_t* row) {
    const int prefix = (64 - (uintptr_t)row % 64) % 64;
    const auto* a = row + prefix;
    for (int b = 0; b < 5; ++b) {
        alignas(16) uint8_t block[210];
        std::memcpy(block, a + 128*b, 128);
        std::memcpy(block+128, a + 640 + 64*b, 64);
        for (int j = 0; j < 16; ++j) {
            const int i = 16*b+j;
            block[192+j] = i < prefix ? row[i] : a[960+i-prefix];
        }
        std::memcpy(block+208, row + 1040 + 2*b, 2);
        roundtrip(original + 210*b, block);
    }
}

static void signatures() {
    // All-zero, all-one and 14 bit-position signatures for every even residue.
    // The host staging pointer is deliberately unrelated to the device address.
    alignas(64) uint8_t device[stride+64], staging[stride+2], src[stride];
    for (int i = 0; i < 64; i += 2) {
        auto* row = device+i;
        for (int t = 0; t < 16; ++t) {
            std::memset(src, t == 15 ? 0xff : 0, stride);
            if (t < 14)
                for (int b = 0; b < stride*8; ++b) src[b/8] |= ((b >> t) & 1) << (b%8);
            staging[0] = staging[stride+1] = 0xa5;
            std::memcpy(staging+1, src, stride);
            pack_q6_140(staging+1, stride, (uintptr_t)row);
            check(staging[0] == 0xa5 && staging[stride+1] == 0xa5, "boundary write");
            std::memcpy(row, staging+1, stride);
            inverse_row(src, row);
        }
        protected_bits += stride*8;
    }
}

static size_t prompt_values, signed_zeros;
static void prompt(const uint8_t* src, const uint8_t* dst, int first, int n) {
    const auto* a = src + first*stride;
    const int ld = K + (first < 32 && n % 3 == 0 ? 8 : 0);
    std::vector<float> sub(n*K), tile(n*K), ref(n*K), original_sub;
    for (int i = 0; i < n*5; ++i) q6k_values(a + 210*i, ref.data() + 256*i);
    for (int type : {kQ6_K, packed}) {
        gg::x3::Mat m{};
        m.raw = type == packed ? dst : src;
        m.k = K; m.n = first+n; m.fmt = gg::kFmtGG; m.gg_type = type; m.ld = stride;
        auto view = first ? gg::view(m,first,n) : m;
        const auto* w = (const uint8_t*)view.raw;
        check(w == (type == packed ? dst : src) + first*stride && view.n == n &&
              view.gg_type == type && view.ld == stride, "GGUF row view");
        std::fill(sub.begin(), sub.end(), NAN);
        std::fill(tile.begin(), tile.end(), NAN);
        check(decode_values(type,w,K,n,sub.data(),tile.data(),0), "values launch");
        check(!std::memcmp(tile.data(),ref.data(),n*K*sizeof(float)), "prompt tile FP32 bits");
        // Upstream sub multiplies scale * q as integers. Tile uses (d * scale) * q.
        // Zero signs can differ between these outputs. Preserve each one's bits.
        if (type == kQ6_K) {
            original_sub = sub;
            for (int i = 0; i < n*K; ++i) {
                if (bits(sub[i]) == bits(tile[i])) continue;
                check(sub[i] == 0 && tile[i] == 0, "native sub vs tile");
                ++signed_zeros;
            }
        } else check(!std::memcmp(sub.data(),original_sub.data(),n*K*sizeof(float)), "sub FP32 bits");
        std::vector<uint16_t> half(n*ld+8, 0x5555);
        if (ld == K) gg::rows(view,half.data(),false,0);
        else check(f16_rows(type,w,K,n,half.data(),ld,0), "padded FP16 launch");
        for (int i = 0; i < n*ld+8; ++i) {
            const int r = i/ld, col = i%ld;
            const auto want = r < n && col < K ? std::bit_cast<uint16_t>((_Float16)ref[r*K+col]) : 0x5555;
            check(half[i] == want, "FP16 bits or padding");
        }
    }
    prompt_values += n*K;
}

int main() {
    signatures();
    constexpr int n = 129;
    std::vector<uint8_t> original(n*stride), staging(n*stride), device(n*stride+64);
    auto* a = original.data();
    auto* b = device.data() + (64 - (uintptr_t)device.data()%64)%64;
    routing::test(b);
    for (int i = 0; i < n*5; ++i) {
        auto* block = a + 210*i;
        for (int j = 0; j < 208; ++j) block[j] = (uint8_t)next_word();
        const uint16_t edge[] = {0,0x8000,1,0x8001,0x03ff,0x0400,0x7bff,0xfbff};
        uint16_t d = i < 8 ? edge[i] : (uint16_t)(next_word() & 0xfbff);
        std::memcpy(block+208, &d, 2);
    }
    staging = original;
    pack_q6_140(staging.data(), staging.size(), (uintptr_t)b);
    std::memcpy(b, staging.data(), staging.size());
    for (int r = 0; r < n; ++r) {
        inverse_row(a+r*stride, b+r*stride);
        for (int i = 0; i < 5; ++i) compare_block(a+r*stride+210*i, b+r*stride, 8*i);
    }
    std::vector<int4> act(K);
    std::vector<float> scale(K/2), out(n*16);
    for (auto& v : act) v = {(int)next_word(),(int)next_word(),(int)next_word(),(int)next_word()};
    for (float& x : scale) x = (1 + next_word()%256) * 0x1p-10f;
    MvJob j{};
    j.k = K; j.ld = stride; j.y = out.data(); j.ycs = n;
    j.xq = reinterpret_cast<const int8_t*>(act.data()); j.xd = scale.data();
    // Every 32-row tail and every even starting phase, including odd-row views.
    for (int r = 0; r < 32; ++r) {
        j.n = r+1;
        const auto* x = a+r*stride;
        const auto* y = b+r*stride;
        prompt(a,b,r,j.n);
        j.ncol = 5; verify<6,1,true,true>(x,y,j);
        j.ncol = 7; verify<8,2,true>(x,y,j);
    }
    for (int count : {1,7,8,15,16,31,32,33,63,64,65,n}) {
        j.n = count;
        columns<1>(a,b,j); columns<2>(a,b,j); columns<3>(a,b,j); columns<4>(a,b,j);
        columns<5>(a,b,j); columns<6>(a,b,j); columns<8>(a,b,j); columns<16>(a,b,j);
        j.ncol = 7; verify<8,4,true>(a,b,j); verify<8,0,false>(a,b,j);
        for (int t = 9; t < 16; ++t) { j.ncol = t; verify<16,0,false>(a,b,j); }
    }
    prompt(a,b,0,n);
    prompt(a,b,128,1);
    check(signed_zeros > 0, "missing signed zero coverage");
    std::printf("PASS  %zu upstream sub/tile zero-sign differences preserved\n", signed_zeros);
    std::printf("PASS  32 alignment phases, %zu bit positions, %zu block inverses, %zu codes, "
                "%zu FP32 and FP16 prompt values per layout\n", protected_bits, blocks, codes, prompt_values);
    std::printf("PASS  T=1..16 dispatch, mixed jobs and guards, %zu lane cases, %zu row-column pairs, "
                "%zu matching pre-shuffle FP32 operands\n", cases, rows, lane_values);
}
