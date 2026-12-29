// CPU simulation of the actual 0012 and #163 kernels extracted in scratch.
#include "reference.inc"

// Replay all 16 lanes from the previous pass's sends. Each pass makes one
// more dependent exchange exact. All four have arrived before pass 4 stores.
// No simulated lane depends on the order in which the CPU visits its peers.
static int sent[2][16][16 * 6], pass, moves;
static int stage_size;
static int exchange(int word, int mask) {
    check(stage_size >= 4 && stage_size <= 24 && moves < 4 * stage_size, "unexpected stage length");
    const int g = threadIdx.x & 15, off = 8 >> (moves / stage_size);
    check(moves < 16 * 6 && mask == ((off << 10) | 31), "wrong swizzle or partner");
    const int slot = moves++;
    sent[pass & 1][g][slot] = word;
    return sent[(pass & 1) ^ 1][g ^ off][slot];
}

static float& paired_output(float* y, std::size_t i, int n) {
    const int lane = threadIdx.x;
    const int row = blockIdx.x * 32 + lane / 8;
    check(lane % 8 == 0 && row < n && int(i % n) == row, "wrong writer or tail");
    return output(y, i);
}

#define __builtin_amdgcn_ds_swizzle exchange
#include "pair.inc"
#undef __builtin_amdgcn_ds_swizzle

template<int T>
static void compare_pair(int n) {
    std::mt19937 gen(163 + 906 * T + n);
    std::vector<Q81Block> x(T * 64);
    for (auto& q : x) {
        const unsigned ds = gen();
        q.ds = (ds & 0xffff0000u) | finite_half(ds);
        for (auto& v : q.qs) v = int8_t(gen());
    }
    std::vector<Q6KBlock> w(8 * n);
    for (auto& b : w) {
        for (int j = 0; j < 208; j += 4) {
            const uint32_t word = gen();
            std::memcpy(reinterpret_cast<unsigned char*>(&b) + j, &word, 4);
        }
        const uint16_t bits = finite_half(gen());
        std::memcpy(&b.d, &bits, 2);
    }
    const auto weights = w;
    const auto activations = x;
    const auto base = run<T, 2>(control::q6k_wide_kernel<T, 2>, w.data(), x.data(), n);
    const auto off = run<T, 2>(trial::q6k_wide_kernel<T, 2>, w.data(), x.data(), n);
    check(!std::memcmp(base.data(), off.data(), base.size() * sizeof(float)), "disabled kernel changed");

    stage_size = 4 * T;
    std::vector<float> out(n * T);
    writes.assign(n * T, 0);
    for (blockIdx.x = 0; blockIdx.x * 32 < n; ++blockIdx.x) {
        for (int group = 0; group < 256; group += 16) {
            std::memset(sent, 0, sizeof(sent));
            for (pass = 0; pass <= 4; ++pass) {
                for (threadIdx.x = group; threadIdx.x < group + 16; ++threadIdx.x) {
                    moves = op = 0;
                    trial::q6k_pair163_kernel<T>(w.data(), x.data(), out.data(), 2048, n);
                    check(moves == 16 * T && op == 0, "unexpected reduction schedule");
                }
            }
        }
    }
    check(!std::memcmp(w.data(), weights.data(), w.size() * sizeof(Q6KBlock)), "changed weights");
    check(!std::memcmp(x.data(), activations.data(), x.size() * sizeof(Q81Block)), "changed activations");
    for (int t = 0; t < T; ++t) for (int row = 0; row < n; ++row) {
        const int i = t * n + row;
        const float ref = reference(w.data() + 8 * row, x.data() + 64 * t);
        check(writes[i] == 1 && std::isfinite(ref), "missing output or nonfinite reference");
        check(!std::memcmp(&base[i], &ref, 4), "0012 vs scalar");
        check(!std::memcmp(&out[i], &ref, 4), "paired vs scalar");
    }
}

int main() {
    static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__ && sizeof(float) == 4);
    int rows = 0;
    auto test = [&](int n) {
        compare_pair<1>(n);
        compare_pair<2>(n);
        compare_pair<3>(n);
        compare_pair<4>(n);
        compare_pair<5>(n);
        compare_pair<6>(n);
        rows += n;
    };
    for (int n = 1; n <= 33; ++n) test(n);
    for (int n : {63, 64, 65, 257, 1025}) test(n);
    std::fprintf(stderr, "PASS  %d bitwise outputs (scalar, 0012, disabled, paired), all 32 tails, T=1..6\n",
                 rows * 21);
}
