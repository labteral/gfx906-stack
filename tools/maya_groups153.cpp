// Compare the two real launch_dn selectors with a recorder in place of HIP.
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "ds4_iq_dn_pair.hpp"
using namespace maya::ds4::gguf::iq;

constexpr int kIQ1_S = 19, kIQ1_M = 29, kIQ2_XXS = 16, kIQ3_XXS = 18, kIQ3_S = 21;
constexpr int kWarps = 8, kThreads = 256, kDnRW = 2;
struct Args { int n_embd, n_ff; const int *grp_ptr, *n_groups; };
using cudaStream_t = int;
struct dim3 {
    unsigned x, y, z;
    dim3(unsigned x = 1, unsigned y = 1, unsigned z = 1): x(x), y(y), z(z) {}
    bool operator==(const dim3&) const = default;
};
struct Call {
    int kernel;
    dim3 grid;
    int groups;
    bool operator==(const Call&) const = default;
};
struct Iq1Var { int rp, ah; };
Iq1Var iq1_var() { return {1, 0}; }
bool dn_rw4() { return true; }
bool pair_on, use_ps;
unsigned limit;
bool dn_pair() { return pair_on; }
bool persist_on() { return use_ps; }
template<int T, int> constexpr bool kPersist = T == kIQ1_S;
template<int T> bool persist_plain() { return persist_on(); }
template<int T> constexpr bool kAhead = false;
template<int T, int NE, int RP = 1, bool AH = false, int RW = kDnRW, bool PS = false, bool PAIR = false>
constexpr int down_kernel = (T << 20) | (NE << 12) | (RP << 8) | (AH << 7) | (RW << 2) | (PS << 1) | PAIR;
template<auto K> unsigned persist_blocks(long long items) {
    return limit ? std::min(limit, unsigned(items)) : unsigned(items);
}
static Call last;
static int launches;
static const Args* expected;
void pdl_launch(int kernel, dim3 grid, int threads, int shared, int stream, const Args& a, int groups) {
    assert(threads == 256 && !shared && stream == 17 && &a == expected);
    last = {kernel, grid, groups};
    ++launches;
}
#include "selectors.inc"

static int cases, hits;
template<int T, int NE>
void test(bool active) {
    int tag = 1;
    for (unsigned mode = 0; mode < 256; ++mode)
    for (unsigned n : {1u, 6u, 11u, 12u, 13u, 18u, 24u, 30u, 36u, 42u, 48u, 49u, 54u, 96u}) {
        pair_on = mode & 1;
        use_ps = mode & 2;
        limit = mode & 4 ? (mode & 8 ? 180 : 240) : (mode & 8 ? 16000 : 0);
        const Args a{mode & 16 ? 5120 : 4096, mode & 32 ? 2304 : 2560,
                     mode & 64 ? &tag : nullptr, mode & 128 ? &tag : nullptr};
        expected = &a;
        const dim3 grid(a.n_embd / 16, n);
        launches = 0;
        control::launch_dn<T, NE>(a, grid, 17);
        const auto ref = last;
        trial::launch_dn<T, NE>(a, grid, 17);
        const auto got = last;
        other::launch_dn<T, NE>(a, grid, 17);
        assert(launches == 3 && last == ref);
        const bool change = active && T == 16 && (NE == 4 || NE == 5 || NE == 6 || NE == 8)
                            && (mode & 0xf7) == 0xf7 && n >= 12 && n <= 48 && n % 6 == 0;
        if (change) {
            const Call want{down_kernel<16, NE, 1, false, 4, true, true>, dim3(limit), int(n)};
            assert(got == want && ref.grid == dim3(160, n) && (ref.kernel | 2) == want.kernel);
            ++hits;
        } else assert(got == ref);
        ++cases;
    }
}

int main(int argc, char**) {
    const bool active = argc == 2;
    test<16, 1>(active); test<16, 2>(active); test<16, 3>(active); test<16, 4>(active);
    test<16, 5>(active); test<16, 6>(active); test<16, 8>(active); test<16, 16>(active);
    test<19, 4>(active); test<18, 4>(active);
    assert(cases == 35840 && hits == (active ? 56 : 0));
    std::printf("%d %d\n", cases, hits);
}
