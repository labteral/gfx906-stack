// Execute the extracted Maya Q6_K decoders, row packer, shape guard and lane kernels on the CPU.
#define TEST_ROW162 1
#include "maya_q6.cpp"
#include "guard.inc"

constexpr int K = 8192, stride = 6720;
static_assert(kQ6Packed140 == 0x162006 && K / 256 * 210 == stride);

static void signatures() {
    // Encode the source position of each bit across 16 rows, plus all-zero and all-one inputs.
    // Reconstruct via the independent inverse, including d and both signed scales.
    alignas(64) uint8_t dst[64+stride+64], src[stride], block[210];
    auto* out = dst + 64;
    check(row162_ok(out,K,5120,stride), "output");
    for (int i = 1; i < 64; ++i) check(!row162_ok(out+i,K,5120,stride), "unaligned");
    for (int k : {0, 1280, K-1, K+256}) check(!row162_ok(out,k,1,stride), "K");
    for (int n : {-1, 0, 5121}) check(!row162_ok(out,K,n,stride), "N");
    for (int s : {0, 210, stride-1, stride+64}) check(!row162_ok(out,K,1,s), "stride");
    check(!row162_ok(nullptr,K,1,stride), "null");
    for (int t = 0; t < 18; ++t) {
        std::memset(dst, 0xa5, sizeof dst);
        std::memset(src, t == 17 ? 0xff : 0, sizeof src);
        if (t < 16)
            for (int b = 0; b < stride * 8; ++b) src[b/8] |= ((b >> t) & 1) << (b%8);
        std::memcpy(out, src, stride);
        pack_q6_140(out, stride);
        for (int i = 0; i < 32; ++i) {
            std::memcpy(block, out + 128*i, 128);
            std::memcpy(block + 128, out + 4096 + 64*i, 64);
            std::memcpy(block + 192, out + 6144 + 16*i, 16);
            std::memcpy(block + 208, out + 6656 + 2*i, 2);
            roundtrip(src + 210*i, block);
        }
        for (int j = 0; j < 64; ++j) check(dst[j] == 0xa5 && out[stride+j] == 0xa5, "boundary");
    }
    protected_bits = stride * 8;
}

static void matrix(int n) {
    std::vector<uint8_t> original(n*stride), packed(n*stride+63);
    auto* a = original.data();
    auto* b = packed.data() + ((64 - ((uintptr_t)packed.data() & 63)) & 63);
    check(row162_ok(b,K,n,stride), "matrix");
    for (int p = 0; p < n*stride; p += 210) {
        for (int i = 0; i < 208; ++i) a[p+i] = (uint8_t)next_word();
        const uint16_t fixed[] = {0,0x8000,1,0x8001,0x03ff,0x7bff,0xfbff,0x3c00};
        const uint16_t d = p/210 < 8 ? fixed[p/210] : (uint16_t)(next_word() & 0xfbff);
        std::memcpy(a+p+208,&d,2);
    }
    std::memcpy(b,a,n*stride);
    pack_q6_140(b,n*stride);
    for (int r = 0; r < n; ++r)
        for (int block = 0; block < 32; ++block)
            compare_block(a + r*stride + block*210, b + r*stride, 8*block);

    std::vector<int4> act(K);
    std::vector<float> scale(K/2), out(n*16), bias(n);
    for (auto& v : act) v = {(int)next_word(),(int)next_word(),(int)next_word(),(int)next_word()};
    for (float& v : scale) v = (float)(1+(next_word() % 256)) * 0x1p-10f;
    MvJob job{};
    job.k = K; job.n = n; job.ld = stride; job.y = out.data(); job.ycs = n;
    job.xq = reinterpret_cast<const int8_t*>(act.data()); job.xd = scale.data();
    columns<1>(a,b,job); columns<2>(a,b,job); columns<3>(a,b,job); columns<4>(a,b,job);
    columns<5>(a,b,job); columns<6>(a,b,job); columns<8>(a,b,job); columns<16>(a,b,job);
    job.ncol = 5;
    verify<6,1,true>(a,b,job);
}

int main() {
    signatures();
    for (int n : {1, 7, 8, 15, 16, 31, 32, 33, 63, 64, 65}) matrix(n);
    std::printf("PASS  %zu bit positions, %zu block inverses, %zu codes and prompt values, "
                "%zu decode cases, %zu row-column pairs, %zu matching pre-shuffle lane sums\n",
                protected_bits, blocks, codes, cases, rows, lane_values);
}
