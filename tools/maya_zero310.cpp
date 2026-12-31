// Compare fresh and reused Q8_K activations through the public Maya CPU API.
#include "ds4_gguf_cpu.hpp"
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <vector>
#ifdef NDEBUG
#error "zero310 requires assertions"
#endif

namespace {
using namespace maya::ds4::gguf;
static_assert(QK_K == 256 && sizeof(block_q8_K) == 292);
constexpr int emb = 5120, ff = 2304;
uint32_t state = 0x53061u;
uint32_t word() { return state = 1664525u*state + 1013904223u; }

std::vector<uint8_t> weights(size_t bytes) {
    std::vector<uint8_t> out(bytes*emb*ff/QK_K);
    for (auto& b : out) b = uint8_t(word()>>24);
    for (size_t j=0; j<out.size(); j+=bytes) {
        uint16_t scale = uint16_t(0x1400u+(word()>>21));
        std::memcpy(&out[j], &scale, sizeof scale);
    }
    return out;
}

void save(FILE* file, const void* src, size_t bytes) {
    assert(std::fwrite(src, 1, bytes, file) == bytes);
}

void run(FILE* snapshot, bool fixed, int td, bool gate, int nt, int pattern) {
    IqCpu f;
    std::string err;
    assert(iq_cpu_fmt(19, td, emb, ff, f, err));
    const int n = gate ? emb : ff, rows = gate ? ff : emb, nb = n/QK_K;
    const int act = gate ? f.gu_act : f.d_act;
    assert(f.gu_blk_bytes == sizeof(block_q8_K) && f.d_blk_bytes == sizeof(block_q8_K));
    std::vector<block_q8_K> fresh(nt*nb), scratch(nt*nb+2);
    std::vector<float> x(n), prior(n);
    const void* a[4]{};
    const void* b[4]{};
    std::memset(scratch.data(), 0x56, scratch.size()*sizeof(block_q8_K));
    const auto guard = scratch.front();
    int zeros = 0, stale = 0;
    for (int t=0; t<nt; ++t) {
        auto* left = fresh.data()+t*nb;
        auto* right = scratch.data()+1+t*nb;
        a[t] = left;
        b[t] = right;
        for (int i=0; i<n; ++i) {
            prior[i] = ((t+i/256)&1) ? -1.f : 1.f;
            bool zero = pattern == 0 || (pattern == 1 && (i/256+t)%3 == 0);
            x[i] = zero ? (i%2 ? -0.f : 0.f) : (int(word()>>16)-32768)/32768.f;
        }
        iq_cpu_quant(act, prior.data(), n, right);
        iq_cpu_quant(act, x.data(), n, left);
        // Full rows and the same slices as a worker quantizing partial rows.
        for (int start=0; start<nb;) {
            const int count = std::min(nb-start, nt==1 ? nb : 1+(start+t)%4);
            iq_cpu_quant(act, x.data()+QK_K*start, QK_K*count, right+start);
            start += count;
        }
        for (int k=0; k<nb; ++k) {
            const bool zero = pattern == 0 || (pattern == 1 && (k+t)%3 == 0);
            zeros += zero;
            assert((left[k].d == 0.f) == zero);
            assert(!std::memcmp(&left[k], &right[k], offsetof(block_q8_K, bsums)));
            for (int j=0; j<16; ++j) {
                int sum = 0;
                for (int i=0; i<16; ++i) sum += left[k].qs[16*j+i];
                assert(left[k].bsums[j] == sum);
                if (right[k].bsums[j] != sum) ++stale;
                assert(right[k].bsums[j] == (zero && !fixed ? -2032 : sum));
            }
        }
        save(snapshot, left, nb*sizeof(block_q8_K));
    }
    assert(!std::memcmp(&scratch.front(), &guard, sizeof guard));
    assert(!std::memcmp(&scratch.back(), &guard, sizeof guard));
    assert(stale == (fixed ? 0 : 16*zeros));
    auto w = weights(gate || td==19 ? 50 : 66);
    auto u = gate ? weights(50) : std::vector<uint8_t>{};
    auto project = [&](const void* const* inputs) {
        std::vector<float> out(nt*rows, NAN);
        float* dest[4]{};
        for (int t=0; t<nt; ++t) dest[t] = out.data()+t*rows;
        if (gate) iq_cpu_gate_up(f, w.data(), u.data(), inputs, nt, dest, 0, rows, 1.5f);
        else iq_cpu_down(f, w.data(), inputs, nt, dest, 0, rows);
        for (float v : out) assert(std::isfinite(v) && (pattern || v == 0.f));
        return out;
    };
    const auto clean = project(a), reused = project(b);
    int changed = 0, unequal = 0;
    for (int j=0; j<nt*rows; ++j) {
        changed += std::memcmp(&clean[j], &reused[j], 4)!=0;
        unequal += clean[j]!=reused[j];
    }
    if (fixed) assert(!changed && !unequal);
    save(snapshot, clean.data(), clean.size()*sizeof(float));
    std::printf("%d,%s,%d,%d,%d,%d,%d,%d,%d,%d\n", td, gate ? "gate-up" : "down", nt,
                pattern, nb*nt, zeros, stale, rows*nt, changed, unequal);
}
}

int main(int argc, char** argv) {
    if (argc!=3 || (std::strcmp(argv[1],"base") && std::strcmp(argv[1],"zero310"))) return 2;
    FILE* file = std::fopen(argv[2], "wb");
    assert(file);
    for (int td : {19, 16})
        for (bool gate : {true,false})
            for (int nt : {1,4})
                for (int pattern : {0,1,2}) run(file, !std::strcmp(argv[1],"zero310"), td, gate, nt, pattern);
    assert(std::fclose(file)==0);
}
