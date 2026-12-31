// Run the actual benchmark writer before and after the patch, without a GPU.
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>
#include "strata/kernels/qsa.hpp"

enum Fault { none, copy, header, token, newline, stream, close_error };

struct Writer {
    Fault fault;
    int round = -1, writes = 0, copies = 0, closes = 0;
    std::string text;
    struct { int hc = 2, n_embd = 2048; } g;
    struct {
        int round = 0;
        float rows[4 * 2 * 2048]{};
        void next(int r) {
            round = r;
            rows[0] = float(r + 1);
        }
        const float* final_R_all() const { return rows; }
    } ver;

    explicit Writer(Fault test) : fault(test) {}

    static constexpr int cudaSuccess = 0, cudaMemcpyDeviceToHost = 1;
    const char* cudaGetErrorString(int) const { return "injected"; }
    int cudaMemcpy(float* dst, const float* src, size_t n, int direction) {
        round = ver.round;
        writes = 0;
        ++copies;
        assert(direction == cudaMemcpyDeviceToHost && n == (round ? sizeof ver.rows : sizeof ver.rows / 4));
        if (round == 2 && fault == copy) return 1; // leave window 1 in the host buffer
        std::memcpy(dst, src, n);
        return cudaSuccess;
    }
    template<class... Args>
    int print_row(std::FILE* f, const char* fmt, Args... args) {
        ++writes;
        if (round == 2 && ((fault == header && writes == 1) || (fault == token && writes == 3) ||
                           (fault == newline && writes == 6))) return -1;
        if constexpr (sizeof...(Args) == 0) return std::fputs(fmt, f);
        else return std::fprintf(f, fmt, args...);
    }
    int file_error(std::FILE* f) const { return (fault == stream && round == 2) || std::ferror(f); }
    int close_file(std::FILE* f) {
        ++closes;
        std::rewind(f);
        char row[128];
        while (std::fgets(row, sizeof row, f)) text += row;
        assert(std::fclose(f) == 0);
        return fault == close_error ? EOF : 0;
    }
    int run(bool patched, bool enabled = true) {
        auto* hashes = enabled ? std::tmpfile() : nullptr;
        assert(!enabled || hashes);
        std::vector<float> hash_rows;
        std::vector<int32_t> outv{1, 2, 3, 4};
        if (patched) {
#include "after.inc"
        } else {
#include "before.inc"
        }
        return 0;
    }
};

int main() {
    const auto shape = strata::kernels::qsa_real_shapes();
    assert(strata::core::kCompiledGeometry.n_layers == 40 && shape.idx_block == 4 && shape.idx_top_k == 2048);
    for (int n = 2048; n <= 2054; ++n)
        assert(strata::kernels::qsa_selection_width(n, shape) == (n <= 2051 ? n : 2051));
    Writer original(none), current(none), off(copy), stale(copy);
    assert(original.run(false) == 0 && current.run(true) == 0 && current.text == original.text);
    assert(current.copies == 3 && current.closes == 1);
    assert(off.run(true, false) == 0 && !off.copies && !off.closes && off.text.empty());
    assert(stale.run(false) == 0); // demonstrate the old code accepted a failed transfer
    std::istringstream input(current.text);
    std::string first, second, third;
    assert(std::getline(input, first) && std::getline(input, second) && std::getline(input, third));
    assert(first.find("0 2047 1 ") == 0 && second.find("1 2048 4 ") == 0 && third.find("2 2050 4 ") == 0);
    const auto prefix = first + "\n" + second + "\n";
    assert(second.substr(9, 16) != third.substr(9, 16));
    assert(stale.text == prefix + "2 2050 4 " + second.substr(9) + "\n");
    for (auto fault : {copy, header, token, newline, stream, close_error}) {
        Writer checked(fault);
        assert(checked.run(true) == 1 && checked.closes == 1 && checked.copies == 3);
        if (fault == copy) assert(checked.text == prefix && !checked.writes);
    }
    std::puts("PASS  windows322 QSA 2048..2054, original stale row reproduced, 6 failures rejected, valid bytes and disabled path preserved");
}
