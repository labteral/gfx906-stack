// Run the two extracted Q8_1 staging loops in different thread orders.
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using std::size_t;
struct block_q8_1 { int word[9]; };
static_assert(sizeof(block_q8_1) == 36 && sizeof(int) == 4);
static int *begin_out;
static size_t live, copies, cases, words;
static std::vector<unsigned char> writes;

static void record(int *dst, const int *src, size_t bytes) {
    const auto offset = size_t(dst - begin_out);
    if (offset >= live || bytes != 12 || offset % 3 || offset+3 > live) std::exit(2);
    for (size_t j = offset; j < offset+3; ++j) if (++writes[j] != 1) std::exit(3);
    std::memcpy(dst, src, bytes);
    ++copies;
}

#include "rows275.inc"

#ifdef STRATA_TEST_OUT277
constexpr int active = 12, other = 23;
constexpr bool contiguous = true;
constexpr auto experiment = "out277";
#else
constexpr int active = 23, other = 12;
constexpr bool contiguous = false;
constexpr auto experiment = "rows275";
#endif

template<int TG, int NT, bool Skip, bool NV, bool Sub>
static void run(int xb, int count) {
    constexpr bool packed = TG == active && NT == 256 && !Skip && !NV && !Sub;
    constexpr int prefix = 3, pad = 17;
    const int rows = contiguous ? prefix+count : 7;
    std::vector<block_q8_1> xq(rows*xb);
    for (int r = 0; r < rows*xb; ++r)
        for (int k = 0; k < 9; ++k)
            xq[r].word[k] = int((9u*r+k+1u)*0x9e3779b9u);
    std::vector<int> tokens(prefix+count, 0);
    for (int i = 0; i < count; ++i) tokens[prefix+i] = contiguous ? prefix+i : (6+3*i+i*i)%rows;
    const size_t stride = 9*xb;
    const std::vector<int> blank(4*stride+2*pad, 0);
    for (int pos = 0; pos < count; pos += 4) {
        const int c0 = prefix+pos, n = count-pos < 4 ? count-pos : 4;
        auto ref = blank, trial = blank, tracked = blank, want = blank;
        live = n*stride;
        writes.assign(live, 0);
        const size_t old = copies;
        begin_out = tracked.data()+pad;
        for (int j = 0; j < n; ++j)
            std::memcpy(want.data()+pad+j*stride, xq.data()+tokens[c0+j]*xb, stride*sizeof(int));
        for (int t = 0; t < NT; ++t) {
            original<TG, NT, Skip, NV, Sub>(ref.data()+pad, xq.data(), tokens.data(), xb, c0, n, t);
            candidate<TG, NT, Skip, NV, Sub>(trial.data()+pad, xq.data(), tokens.data(), xb, c0, n, NT-1-t);
            instrumented<TG, NT, Skip, NV, Sub>(begin_out, xq.data(), tokens.data(), xb, c0, n, (73*t+37)%NT);
        }
        if (ref != want || trial != want || tracked != want) std::exit(4);
        if (copies-old != (packed ? live/3 : 0)) std::exit(5);
        for (auto v : writes) if (v != int(packed)) std::exit(6);
        ++cases;
        words += live;
    }
}

int main() {
    for (int xb : {1, 8, 16, 24, 32, 48, 64, 80, 85, 86, 87, 96, 128, 255, 256, 257}) {
        for (int n = 1; n <= 17; ++n) run<active,256,false,false,false>(xb, n);
        run<other,256,false,false,false>(xb, 9);
        run<active,512,false,false,false>(xb, 9);
        run<active,256,true,false,false>(xb, 9);
        run<active,256,false,true,false>(xb, 9);
        run<active,256,false,false,true>(xb, 9);
    }
    std::printf("PASS  %s %zu chunks, %zu words, %zu packed copies\n", experiment, cases, words, copies);
}
