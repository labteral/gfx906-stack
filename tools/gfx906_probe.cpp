// Compare the same synthetic expert inputs across the unmodified IQ file,
// a paired control and its grid-cap change. Never loads model or routing data.
#include "gfx906_maya.hpp"
#include "gfx906_run.hpp"
#include <array>

namespace {
constexpr int emb = 5120, ff = 2304, groups = 6, positions = 4;
constexpr size_t matrix = size_t(emb) * ff / 256 * 50;
constexpr int entries = positions * 8, guard = 64;
constexpr uint32_t poison = 0x7fc051ab;
constexpr int partial[groups] = {1, 2, 3, 4, 2, 4};

struct Routes {
    unsigned long long ptr[groups];
    int start[groups+1], ent[groups*positions], live;
};

struct Input {
    int8_t xq[positions*emb], hq[entries*ff];
    float xd[positions*emb/32], hd[entries*ff/32];
};

struct Maya {
    static constexpr int cases = 6;
    const bool gate;
    const int width;
    Buffer weights{3*matrix*groups}, input{sizeof(Input)}, routes{sizeof(Routes)}, output;
    std::vector<uint8_t> host_weights;
    Input data{};
    Routes mapping{};
    int owner[entries];
    std::vector<uint32_t> blank;
    MayaArgs args{};
    int capacity = groups * positions;
    uint32_t state = 0x570406u;

    uint32_t word() {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return state;
    }

    void fill(int8_t* q, float* scale, int count, int size) {
        for (int j = 0; j < count; ++j) {
            for (int i = 0; i < size; ++i) q[i] = i < 256 ? 0 : int8_t(word());
            for (int i = 0; i < size/32; ++i) scale[i] = float(1 + word()%4) / 512;
            q[0] = int8_t(-32-j);
            scale[0] = 1;
            q += size;
            scale += size/32;
        }
    }

    explicit Maya(bool use_gate)
        : gate(use_gate), width(gate ? ff : emb), output((entries*width+2*guard)*4),
          host_weights(weights.bytes), blank(output.bytes/4, poison) {
        for (size_t i = 0; i < weights.bytes; i += 50) {
            host_weights[i] = uint8_t(word());
            host_weights[i+1] = 0x14;  // finite binary16 scales near 2^-10
            for (int j = 2; j < 50; ++j) host_weights[i+j] = uint8_t(word());
        }
        for (int g = 0; g < groups; ++g) {
            const size_t start = 3*g*matrix;
            mapping.ptr[g] = reinterpret_cast<uintptr_t>(weights.device) + start;
            // Output zero in each matrix has one nonzero sub-block. Grid
            // entry zero encodes -7/8 in gate/down and -9/8 in up.
            for (int m = 0; m < 3; ++m) {
                uint8_t* row = host_weights.data() + start + m*matrix;
                std::memset(row, 0, (m == 2 ? ff : emb)/256*50);
                row[1] = 0x3c;  // half 1
                row[35] = m == 1 ? 0x80 : uint8_t(g << 4);
            }
        }
        weights.put(host_weights.data());
        fill(data.xq, data.xd, positions, emb);
        fill(data.hq, data.hd, entries, ff);
        input.put(&data);
        auto* x = static_cast<Input*>(input.device);
        auto* r = static_cast<Routes*>(routes.device);
        args.grp_ptr = r->ptr;
        args.grp_start = r->start;
        args.grp_ent = r->ent;
        args.n_groups = &r->live;
        args.tr[1] = matrix;
        args.tr[2] = 2*matrix;
        args.n_embd = emb;
        args.n_ff = ff;
        args.tg = args.td = 19;
        args.xq = x->xq;
        args.xd = x->xd;
        args.hq = x->hq;
        args.hd = x->hd;
        (gate ? args.h : args.part) = static_cast<float*>(output.device) + guard;
    }

    void prepare(int shape) {
        std::fill_n(owner, entries, -1);
        std::fill_n(mapping.ent, groups*positions, -1);
        mapping.live = shape == 5 ? 1 : groups;
        int n = 0;
        for (int g = 0; g < groups; ++g) {
            mapping.start[g] = n;
            if (g >= mapping.live) continue;
            const int count = shape < 4 ? shape+1 : shape == 4 ? partial[g] : 4;
            for (int t = 0; t < count; ++t) {
                int e = 8*t + 1 + (g+2*t)%groups;
                insist(owner[e] < 0, "duplicate destination");
                mapping.ent[n++] = e;
                owner[e] = g;
            }
        }
        mapping.start[groups] = n;
        routes.put(&mapping);
    }

    void reset() { output.put(blank.data()); }
    void verify() const { routes.verify(&mapping); }
    void verify_inputs() const {
        weights.verify(host_weights.data());
        input.verify(&data);
    }
    int blocks(const Image& image) const { return std::min(capacity*(gate ? ff/8 : emb/32), image.capacity); }
    void launch(const Image& image, int count) {
        void* params[] = {&args, &capacity};
        RUN(hipModuleLaunchKernel(image.function, count, 1, 1, 256, 1, 1, 0, nullptr, params, nullptr));
    }

    std::vector<uint32_t> read() const {
        std::vector<uint32_t> out(blank.size());
        output.get(out.data());
        for (size_t i = 0; i < out.size(); ++i) {
            if (i < guard || i >= out.size()-guard || owner[(i-guard)/width] < 0) {
                insist(out[i] == poison, "inactive slot or guard changed");
                continue;
            }
            float value;
            std::memcpy(&value, &out[i], sizeof value);
            insist(std::isfinite(value), "missing or nonfinite output");
            if ((i-guard)%width == 0) {
                const int e = int((i-guard)/width);
                const float f = float(32 + (gate ? e/8 : e)) / 8;
                // Gate >= 28, so 1 + exp(-gate) rounds to one in binary32.
                const float expected = 7*f*(2*owner[e]+1) * (gate ? 9*f : 1);
                insist(value == expected, "wrong expert, slot or row");
            }
        }
        return out;
    }
};
}

int main(int argc, char** argv) {
    // Device, target, symbol, projection, timing and one path/resource tuple per build.
    if (argc != 18) return 2;
    const int device = number(argv[1]), gate = number(argv[4]), timed = number(argv[5]);
    if (device < 0 || (gate != 0 && gate != 1) || (timed != 0 && timed != 1)) return 2;
    hipDeviceProp_t prop{};
    int version = 0;
    if (!select_device(device, argv[2], prop, version)) return 3;
    try {
        Image images[3];
        for (int i = 0; i < 3; ++i) {
            const int pos = 6 + 4*i;
            images[i].load(argv[pos], argv[3], 0, number(argv[pos+1]), number(argv[pos+2]), number(argv[pos+3]));
        }
        Maya fixture(gate != 0);
        compare(images, fixture, timed != 0);
    } catch (const Failure&) {
        return 4;
    }
    return closed ? 0 : 5;
}
