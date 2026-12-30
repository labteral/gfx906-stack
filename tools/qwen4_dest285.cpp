// CPU replay of the wave address exchange and the two post-reduction writers.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

using std::size_t;
static_assert(sizeof(uintptr_t) == 8);
struct Layout { int64_t n_embd; };
static constexpr int TD = 12, NT = 256, LDS_RB = 64, kWarps = NT / 32;
static constexpr bool SKIP_HOT = false, NV16_SUB8 = false, HALO_SUB512 = false;
static constexpr float sd = 1.0f;

struct Indices {
    const int *values;
    int first, end;
    unsigned& count;
    int operator[](int i) const {
        if (i < first || i >= end) std::exit(2);
        ++count;
        return values[i];
    }
};

struct Exchange {
    unsigned words[2][64]{};
    bool collecting;
    int lane, calls;
    unsigned read(unsigned word, int from) {
        if (from < 0 || from >= 64 || calls == 8) std::exit(3);
        const int half = calls++ % 2;
        if (collecting) {
            words[half][lane] = word;
            return 0;
        }
        if (word != words[half][lane]) std::exit(3);
        return words[half][from];
    }
};

#define __builtin_amdgcn_readlane(value, from) exchange.read(value, from)
#include "dest285.inc"

static unsigned waves, staged, outputs, guards, reads, original_reads;

template<int N> static void replay(int nrow, int c0) {
    // All chunks have displaced destinations, and the final one ends exactly
    // at the last legal entry. Unselected output slots must remain untouched.
    constexpr float marker = -1.0f;
    const int indices[] = {7, 0, 3, 10, 4, 6, 8, 1, 5, 2, 9};
    const Layout layout{nrow};
    std::vector<float> ref(12 * nrow + 2, marker), result = ref;
    Indices ent{indices, c0, c0 + N, reads}, old{indices, c0, c0 + N, original_reads};
    for (int block = 0; block * LDS_RB < nrow; ++block) {
        for (int wave = 0; wave < NT / 64; ++wave) {
            Exchange exchange{};
            ++waves;
            float* addr[64][4];
            unsigned before = reads;
            // Publish all lane values before consuming any of them.
            for (int pass = 0; pass < 2; ++pass) {
                exchange.collecting = pass == 0;
                for (int i = 0; i < 64; ++i) {
                    exchange.lane = i;
                    exchange.calls = 0;
                    stage(result.data() + 1, layout, ent, c0, N, 64*wave+i, exchange, addr[i]);
                    if (exchange.calls != 8) std::exit(3);
                    if (pass) for (int j = 0; j < 4; ++j) {
                        auto expected = result.data() + 1 + (j < N ? indices[c0+j] : 0) * nrow;
                        if (addr[i][j] != expected) std::exit(4);
                        ++staged;
                    }
                }
                if (reads - before != N) std::exit(5);
                if (!pass) reads = before;  // the two emulator phases represent one load
            }
            for (int i = 0; i < 64; ++i) {
                const int tid = 64*wave+i, lane = tid & 31, warp = tid >> 5;
                const struct { int x; } blockIdx{block};
                auto store = [&](int r0, int r1, bool two) {
                    float a[N], b[N];
                    for (int j = 0; j < N; ++j) {
                        a[j] = 100000 * lane + 10000 * j + r0;
                        b[j] = 100000 * lane + 10000 * j + r1;
                    }
                    original<N>(ref.data()+1, layout, old, c0, r0, r1, two, lane, a, b);
                    candidate<N>(addr[i], r0, r1, two, lane, a, b);
                };
                rows(blockIdx, nrow, warp, store);
            }
        }
    }
    for (size_t i = 0; i < result.size(); ++i) {
        if (ref[i] != result[i]) std::exit(6);
        if (ref[i] == marker) ++guards;
    }
    for (int j = 0; j < N; ++j) for (int r = 0; r < nrow; ++r) {
        if (result[1 + indices[c0+j]*nrow + r] != 10000*j+r) std::exit(7);
        ++outputs;
    }
    if (std::count(result.begin(), result.end(), marker) != int(result.size()) - N*nrow) std::exit(7);
}

int main() {
    for (int rows = 1; rows <= 130; ++rows) for (int c0 : {0, 1, 4, 7}) {
        replay<1>(rows, c0); replay<2>(rows, c0); replay<3>(rows, c0); replay<4>(rows, c0);
    }
    replay<1>(2048, 7); replay<2>(2048, 7); replay<3>(2048, 7); replay<4>(2048, 7);
    std::printf("PASS  dest285 %u waves, %u pointers, %u outputs, %u guards, %u to %u index expressions\n",
                waves, staged, outputs, guards, original_reads, reads);
}
