// Host-only launch recorder. Include the real gu_ne and dn_ne selectors.
#include <cstdio>
#include <cstdlib>

struct Args { int n_embd, n_ff; const int* grp_ptr; };
using dim3 = int;
using cudaStream_t = int;
constexpr int kIQ1_S = 19, kIQ2_XXS = 16;
struct Call { int type, ne, epi, grid, stream; const Args* args; };
static Call selected;
static int launches;
template<int T, int NE, int EPI>
void launch_gu(const Args& a, dim3 grid, cudaStream_t s) {
    selected = {T, NE, EPI, grid, s, &a};
    ++launches;
}
template<int T, int NE>
void launch_dn(const Args& a, dim3 grid, cudaStream_t s) {
    selected = {T, NE, -1, grid, s, &a};
    ++launches;
}
#include "selectors.inc"

static int cases;
template<int T, int EPI>
void test(bool gate, bool down, bool mid) {
    for (int mask = 0; mask < 8; ++mask) {
        const Args a = {mask & 1 ? 5120 : 4096, mask & 2 ? 2304 : 2560, mask & 4 ? &mask : nullptr};
        for (int n = 1; n <= 16; ++n) {
            const bool trial = (EPI == 0 && T == 19 && gate) ||
                               (EPI == -1 && (T == 16 || T == 19) && down);
            int expected = n <= 1 ? 1 : n <= 4 ? 4 : mid && n <= 6 ? n : n <= 8 ? 8 : 16;
            if (trial && mask == 7 && (n == 2 || n == 3)) expected = n;
            launches = 0;
            if constexpr (EPI == -1) dn_ne<T>(a, 11, n, 7);
            else gu_ne<T, EPI>(a, 11, n, 7);
            if (launches != 1 || selected.type != T || selected.epi != EPI || selected.ne != expected ||
                selected.grid != 11 || selected.stream != 7 || selected.args != &a) {
                std::fprintf(stderr, "type %d epi %d mask %d n %d want %d got %d\n",
                             T, EPI, mask, n, expected, selected.ne);
                std::exit(1);
            }
            ++cases;
        }
    }
}
template<int T>
void check_format(bool gate, bool down, bool mid) {
    test<T, -1>(gate, down, mid);
    test<T, 0>(gate, down, mid);
    test<T, 1>(gate, down, mid);
    test<T, 2>(gate, down, mid);
    test<T, 3>(gate, down, mid);
}

int main(int argc, char** argv) {
    if (argc != 4) return 1;
    const bool gate = std::atoi(argv[1]), down = std::atoi(argv[2]), mid = std::atoi(argv[3]);
    // Repeat the matched cases in-process to check one-time diagnostics.
    for (int i = 0; i < 2; ++i) {
        check_format<19>(gate, down, mid);
        check_format<16>(gate, down, mid);
        check_format<18>(gate, down, mid);
        check_format<29>(gate, down, mid);
    }
    std::printf("%d\n", cases);
}
