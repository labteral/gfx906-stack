// CPU-only recorder for the pinned C++ selectors. No HIP translation unit includes this file.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

using cudaStream_t = void*;
using half = _Float16;
struct Q81Block { unsigned ds; int8_t qs[32]; };
struct Q6KBlock { unsigned char bytes[210]; };
struct Q6KTraits { using Block = Q6KBlock; };
struct Q5KTraits {};
struct Q4KTraits {};
struct dim3 { dim3(int, int) {} };
constexpr int Q8K = 32, WARP = 32, WARPS = 4;
static_assert(sizeof(Q81Block) == 36 && sizeof(Q6KBlock) == 210);

static void check(bool valid) {
    if (!valid) { std::fprintf(stderr, "selector invariant failed\n"); std::exit(1); }
}
static std::string plan;
static int rows;
static void note(const char* label, int columns, int rr = 0, int blocks = 0, int threads = 0) {
    if (rr) {
        const int group = !std::strcmp(label, "wave") ? 64 : 16;
        check(threads > 0 && threads % group == 0);
        const int tile = (threads / group) * rr;
        check(blocks == (rows + tile - 1) / tile);
    }
    if (!plan.empty()) plan += "+";
    plan += std::string(label) + "/" + std::to_string(columns);
    if (rr) plan += "/" + std::to_string(rr) + "/" + std::to_string(threads);
}
namespace nd {
    struct Q81 {}; struct Q80 {}; struct Iq4xs {}; template<bool> struct Kq {};
}
struct DQ8 {}; struct DQ6 {}; struct DIq4xs {}; template<bool> struct DKq {};
template<class D, int TP, int PR, int DP, int LB>
void dense(const void*, const void*, float*, int, int, int t, int, void*) { note("0066", t); }
template<class D>
void dense_launch(const void*, const void*, float*, int, int, int t, void*) { note("0046", t); }
template<class F>
void launch_multi(const void*, const void*, float*, int, int, int t, void*) { note("multi", t); }
void check_launch(const char*) {}
void launch_check() {}
bool dense_i8_tc_mmvq(int, const void*, const void*, float*, int, int, int, void*) { std::abort(); }
namespace strata::dispatch {
constexpr int kDense = 0;
void kernel(int, int, int, int, int, int) {}
}
#define __HIPCC__ 1
#define STRATA_HIP_GFX906 1
#include "selector.inc"

// All roles deliberately return the same pointer. The recorder never reads
// the weight payload. Back the split-column pointer arithmetic with arrays.
alignas(16) static Q6KBlock weights[8];
static Q81Block activations[64 * 128];
static float logits[64 * 248320];
struct Head {
    int format;
    char role;
    bool is_split() const { return role == 'S'; }
    bool on_host() const { return role == 'H'; }
    bool bitplane() const { return role == 'B'; }
    bool loaded() const { return true; }
    int max_split_t() const { return 0; }  // test the final call when split handling declines
    int type() const { return format; }
    const void* weights() const { return ::weights; }
};

int main() {
    char role, registration;
    int type, N, HT;
    while (std::scanf(" %c %d %d %d %d %c", &role, &type, &N, &rows, &HT, &registration) == 6) {
        const Head head{type, role};
        const auto* head_ = &head;
        const int n_vocab_ = rows;
        const int T = HT;
        auto* head_logits_ = logits;
        const void* xq_ = activations;
        auto* hl = logits;
        void* cs = &registration;
        // Invalid arguments must never reach the new kernel.
        if (registration == 'A') xq_ = reinterpret_cast<const char*>(activations) + 1;
        if (registration == 'N') xq_ = nullptr;
        if (registration == 'S') cs = nullptr;
        auto& table = q6_packed_registry();
        table.clear();
        g_multi_exact = registration != 'M';
        g_q6_bypass = registration == 'X' || registration == 'Y';
        // S26 match (+), wrong geometry (K/R), other key (O), non-exact
        // multi-column mode (M) and self-test with/without an entry (X/Y).
        if (std::strchr("+KROMX", registration)) {
            auto& desc = table[registration == 'O' ? weights+4 : weights];
            desc.n_in = registration == 'K' ? N+256 : N;
            desc.n_out = registration == 'R' ? rows-1 : rows;
        }
        plan.clear();
        try {
            if (role == 'D') native_mmvq(type, weights, xq_, hl, N, rows, HT, cs);
            else if (role == 'Q') native_q6_k_mmvq(weights, xq_, hl, N, rows, HT, cs);
            else {
#include "caller.inc"
            }
        } catch (const std::invalid_argument&) {
            check(plan.empty());
            plan = "invalid";
        }
        check(!plan.empty());
        std::puts(plan.c_str());
    }
}
