// Reuse the independent scalar decoder, synthetic records and writer checks.
// The HIP builds never see this single-threaded CPU emulation.
#include "reference.inc"
using int2 = int __attribute__((ext_vector_type(2)));
static int4 make_int4(int a, int b, int c, int d) { return int4{a, b, c, d}; }

// Each lane has four blocks, two rows and two words from each. First record
// all sources in the workgroup, then replay with the real XOR-2 partner.
static int sent[256][16], index_qh, pass;
static int exchange_qh(int word, int pattern) {
    check(pattern == ((2 << 10) | 31) && index_qh < 16, "swizzle address");
    const int slot = index_qh++;
    int& src = sent[threadIdx.x][slot];
    if (!pass) src = word;
    else check(src == word, "non-repeatable source");
    return pass ? sent[threadIdx.x ^ 2][slot] : 0;
}
#define __builtin_amdgcn_ds_swizzle exchange_qh
#include "head.inc"
#undef __builtin_amdgcn_ds_swizzle

template<int T>
static void compare_head(int rows) {
    std::mt19937 gen(906 + T);
    Q81Block x[T*64];
    for (auto& q : x) {
        const unsigned ds = gen();
        q.ds = (ds & 0xffff0000u) | finite_half(ds);
        for (auto& v : q.qs) v = int8_t(gen());
    }
    for (int first = 0; first < rows; first += 512) {
        const int n = std::min(rows-first, 512);
        std::vector<Q6KBlock> w(8*n);
        std::vector<Q6Row> packed_rows(n);
        for (auto& b : w) {
            for (int j = 0; j < 208; j += 4) {
                const uint32_t word = gen();
                std::memcpy(reinterpret_cast<unsigned char*>(&b)+j, &word, 4);
            }
            const uint16_t bits = finite_half(gen());
            std::memcpy(&b.d, &bits, 2);
        }
        const auto saved = w;
        for (int i = 0; i < n; ++i) pack_q6(w.data()+8*i, packed_rows[i]);
        const auto raw = run<T,2>(control::q6k_wide_kernel<T,2>, w.data(), x, n);
        const auto reordered = run<T,2>(packed::q6k_wide_kernel<T,2>, packed_rows.data(), x, n);
        std::vector<float> out(n*T);
        writes.assign(n*T, 0);
        for (blockIdx.x = 0; blockIdx.x * 32 < n; ++blockIdx.x) {
            for (pass = 0; pass <= 1; ++pass) {
                for (threadIdx.x = 255; threadIdx.x >= 0; --threadIdx.x) {
                    index_qh = op = 0;
                    head::q6k_head_kernel<T>(w.data(), x, out.data(), 2048, n);
                    const bool active = blockIdx.x * 32 + (threadIdx.x / 16) * 2 < n;
                    check(index_qh == (active ? 16 : 0) && op == 32*T, "exchange count");
                }
            }
        }
        check(!std::memcmp(saved.data(), w.data(), w.size()*sizeof(Q6KBlock)), "changed weights");
        for (int i = 0; i < n; ++i) for (int t = 0; t < T; ++t) {
            const int j = t*n+i;
            const float ref = reference(w.data()+8*i, x+64*t);
            check(writes[j] == 1 && std::isfinite(ref) && !std::memcmp(&out[j], &ref, 4)
                  && !std::memcmp(&raw[j], &ref, 4) && !std::memcmp(&reordered[j], &ref, 4), "head mismatch");
        }
    }
}

int main() {
    static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__);
    compare_head<1>(65);
    compare_head<2>(65);
    compare_head<3>(65);
    compare_head<4>(248320);
}
