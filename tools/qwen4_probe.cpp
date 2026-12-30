// Standalone Strata projections on synthetic data. No graph, model, or live routes.
#include "qwen4_layout.hpp"
#include "gfx906_run.hpp"
#include <iterator>

namespace {
constexpr int ff = 512, slots = 8, max_entries = 4*slots, guard = 64;
constexpr uint32_t poison = 0x80808080u;
constexpr int mixed[] = {15, 15, 15, 7, 8, 14, 1, 3, 12, 5, 10, 1, 2, 4, 8};
struct Routes {
    unsigned long long ptr[max_entries];
    int32_t start[max_entries+1], live, index[max_entries];
};

QwenLayout layout(int mode) {
    QwenLayout l{};
    l.gu_type = mode == 2 ? 23 : 16;
    l.d_type = 12;
    l.n_embd = mode == 1 ? 2560 : 2048;
    l.n_ff = ff;
    l.gu_row = (l.gu_type == 16 ? 66 : 136) * (l.n_embd/256);
    l.d_row = 144*(ff/256);
    l.up_off = ff*l.gu_row;
    l.down_off = 2*l.up_off;
    l.bytes = l.down_off + l.n_embd*l.d_row;
    return l;
}

// All input sums here are small, exactly representable multiples of 2^-shift.
uint16_t half_sum(int sum, int shift) {
    if (!sum) return 0;
    int x = std::abs(sum), exp = 15+10-shift;
    insist(x <= 1024, "inexact activation sum");
    while (x < 1024) { x <<= 1; --exp; }
    return uint16_t((sum < 0 ? 0x8000 : 0) | (exp<<10) | (x-1024));
}

// Independent Q4_K scalar unpack. The generated D and Dmin are 2^-8 and
// 2^-9, activation scale 2^-5. Even the absolute sum fits 24 significant bits.
float dot(const uint8_t* w, const QwenBlock* x) {
    int total = 0;
    for (int b = 0; b < ff/256; ++b, w += 144) {
        const uint8_t* s = w+4;
        for (int i = 0; i < 8; ++i) {
            const int a = i < 4 ? s[i]&63 : (s[i+4]&15) | ((s[i-4]>>6)<<4);
            const int m = i < 4 ? s[i+4]&63 : (s[i+4]>>4) | ((s[i]>>6)<<4);
            for (int j = 0; j < 32; ++j) {
                int q = (w[16+(i/2)*32+j] >> (4*(i%2))) & 15;
                total += (2*a*q-m)*x[8*b+i].q[j];
            }
        }
    }
    return float(total)/16384;
}

struct Qwen {
    static constexpr int cases = 6;
    const bool down;
    QwenLayout l;
    const int input_blocks, words, tiles, dynamic;
    Buffer weights, input, routes{sizeof(Routes)}, output;
    std::vector<uint8_t> host_weights;
    std::vector<QwenBlock> data;
    std::vector<uint32_t> blank;
    std::vector<float> expected;
    Routes mapping{};
    int capacity = 0, owner[max_entries]{};
    uint32_t state = 0xa92e7u;

    uint32_t word() {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return state;
    }

    explicit Qwen(int mode)
        : down(mode == 3), l(layout(mode)), input_blocks(int(down ? ff : l.n_embd)/32),
          words(down ? int(l.n_embd) : ff/32*9), tiles(down ? int(l.n_embd)/64 : ff/32),
          dynamic(4*input_blocks*36), weights(max_entries*l.bytes),
          input((down ? max_entries : 4)*input_blocks*sizeof(QwenBlock)),
          output((max_entries*words+2*guard)*4), host_weights(weights.bytes),
          data(input.bytes/sizeof(QwenBlock)), blank(output.bytes/4, poison),
          expected(down ? max_entries*words : 0) {
        for (int g = 0; g < max_entries; ++g) {
            uint8_t* blob = host_weights.data()+g*l.bytes;
            auto* start = blob+(down ? l.down_off : 0);
            auto* end = blob+(down ? l.bytes : l.down_off);
            const int stride = down ? 144 : l.gu_type == 16 ? 66 : 136;
            for (auto* p = start; p < end; p += stride) {
                for (int i = 0; i < stride; ++i) p[i] = uint8_t(word());
                p[0] = 0;
                p[1] = down ? 0x1c : l.gu_type == 16 ? 0x1c : 0x10;
                if (down) { p[2] = 0; p[3] = 0x18; }
            }
            if (down) continue;
            for (auto* part : {blob, blob+l.up_off}) {
                // In the first block a single row has one unit dot product per
                // input unit. The active lane identifies the physical expert.
                std::memset(part, 0, 32*l.gu_row);
                auto* p = part+g*l.gu_row;
                p[1] = 0x3c;  // d=1. IQ2 grid[0]=8, odd=1, no sign flips.
                if (l.gu_type == 23) {
                    p[2] = 2; p[4] = 1; p[8] = 8; // (33-32)*kvalues_iq4nl[8]=1
                }
                if (!g) std::memset(part+(ff-32)*l.gu_row, 0, 32*l.gu_row);
            }
        }
        for (int t = 0; t < (down ? max_entries : 4); ++t) {
            for (int b = 0; b < input_blocks; ++b) {
                auto& block = data[t*input_blocks+b];
                int sum = 0;
                for (auto& q : block.q) {
                    q = int8_t(int(word()%15)-7);
                    sum += q;
                }
                block.scale = 0x2800;
                block.sum = half_sum(sum, 5);
                if (!down && !b) {
                    block = {};
                    block.scale = 0x3c00;
                    block.q[0] = int8_t(32+8*t);
                    block.sum = half_sum(block.q[0], 0);
                }
            }
        }
        weights.put(host_weights.data());
        input.put(data.data());
    }

    void prepare(int shape) {
        const int positions = std::min(shape+1, 4);
        capacity = slots*positions;
        std::fill_n(owner, max_entries, -1);
        mapping = {};
        mapping.live = shape < 4 ? slots : shape == 4 ? int(std::size(mixed)) : max_entries;
        int n = 0, used[4]{};
        for (int g = 0; g < mapping.live; ++g) {
            const int mask = shape < 4 ? (1<<positions)-1 : shape == 4 ? mixed[g] : 1<<(g%4);
            mapping.start[g] = n;
            mapping.ptr[g] = reinterpret_cast<uintptr_t>(weights.device)+g*l.bytes;
            for (int j = 0; j < 4; ++j) {
                const int t = (g+3-j)%4;
                if (!(mask & (1<<t))) continue;
                const int dst = slots*t+(3*used[t]++ + 5*t + 1)%slots;
                insist(n < capacity && dst < capacity && used[t] <= slots, "bad group size");
                mapping.index[n] = down ? dst : t;
                const int e = down ? dst : n;
                insist(owner[e] < 0, "duplicate output");
                owner[e] = g;
                if (down) {
                    const auto* part = host_weights.data()+g*l.bytes+l.down_off;
                    for (int r = 0; r < words; ++r)
                        expected[dst*words+r] = dot(part+r*l.d_row, data.data()+n*input_blocks);
                }
                ++n;
            }
        }
        insist(n == capacity, "incomplete route");
        mapping.start[mapping.live] = n;
        // Poison each half of a Q8_1 header separately. A skipped sum can
        // otherwise look like a finite negative value with intact payload.
        if (!down) {
            for (int e = 0; e < max_entries; ++e)
                for (int b = 0; b < ff/32; ++b)
                    blank[guard+e*words+9*b] = e < capacity ? 0x7e007e00u : poison;
        }
        routes.put(&mapping);
    }

    void reset() { output.put(blank.data()); }
    void verify() const { routes.verify(&mapping); }
    void verify_inputs() const {
        weights.verify(host_weights.data());
        input.verify(data.data());
    }
    int blocks(const Image&) const { return tiles*capacity; }
    void launch(const Image& image, int count) {
        auto* r = static_cast<Routes*>(routes.device);
        auto* ptr = r->ptr;
        auto* start = r->start;
        auto* live = &r->live;
        auto* index = r->index;
        auto* dest = static_cast<uint32_t*>(output.device)+guard;
        void* params[] = {&ptr, &start, &live, &index, &input.device, &l, &dest};
        RUN(hipModuleLaunchKernel(image.function, tiles, count/tiles, 1, 256, 1, 1, dynamic,
                                  nullptr, params, nullptr));
    }

    void check_gate(const uint32_t* row, int e) const {
        constexpr uint16_t scales[4] = {0x4808, 0x4a4d, 0x4c89, 0x4e2c};
        constexpr uint16_t sums[4] = {0x6400, 0x6640, 0x6880, 0x6a20};
        const int t = mapping.index[e];
        for (int b = 0; b < ff/32; ++b) {
            QwenBlock y;
            std::memcpy(&y, row+9*b, sizeof y);
            insist(y.scale < 0x7c00 && (y.sum&0x7fff) < 0x7c00, "invalid Q8_1 header");
            for (auto q : y.q) insist(q != -128, "unwritten Q8_1 lane");
            if (!b) {
                // For X>=32, 1+exp(-X) rounds to 1. The sole nonzero
                // output is X^2, so the scale and sum have known half bits.
                insist(y.scale == scales[t] && y.sum == sums[t], "wrong Q8_1 scale or sum");
                for (int i = 0; i < 32; ++i)
                    insist(y.q[i] == (i == owner[e] ? 127 : 0), "wrong gate lane");
            }
            if (!owner[e] && b == ff/32-1) {
                insist(!y.scale && !(y.sum&0x7fff), "wrong all-zero header");
                for (auto q : y.q) insist(!q, "nonzero all-zero lane");
            }
        }
    }

    std::vector<uint32_t> read() const {
        std::vector<uint32_t> out(blank.size());
        output.get(out.data());
        auto* first = out.data()+guard;
        for (auto p = out.data(); p != first; ++p) insist(*p == poison, "prefix changed");
        for (auto p = first+capacity*words; p != out.data()+out.size(); ++p)
            insist(*p == poison, "suffix or unused entry changed");
        for (int e = 0; e < capacity; ++e) {
            if (!down) check_gate(first+e*words, e);
            else for (int r = 0; r < words; ++r) {
                float value;
                std::memcpy(&value, first+e*words+r, sizeof value);
                insist(value == expected[e*words+r], "wrong Q4_K result");
            }
        }
        return out;
    }
};
}

int main(int argc, char** argv) {
    const int mode = argc > 4 ? number(argv[4]) : -1;
    if (mode == 3) return run_probe<Qwen, 3>(argc, argv, mode, 2304);
    if (mode >= 0 && mode <= 2) return run_probe<Qwen, 4>(argc, argv, mode, mode == 1 ? 11520 : 9216);
    return 2;
}
