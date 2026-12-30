// Explicit module launches for synthetic inputs only. No engine process.
#pragma once
#include "gfx906_device.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

struct Failure {};
static bool closed = true;

static void insist(bool pass, const char* message) {
    if (!pass) {
        std::fprintf(stderr, "%s\n", message);
        throw Failure{};
    }
}

#define RUN(call) insist(OK(call), "probe stopped")

struct Buffer {
    void* device = nullptr;
    size_t bytes;
    explicit Buffer(size_t size) : bytes(size) { RUN(hipMalloc(&device, size)); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { if (device && !OK(hipFree(device))) closed = false; }

    void put(const void* src) { RUN(hipMemcpy(device, src, bytes, hipMemcpyHostToDevice)); }
    void get(void* dst) const { RUN(hipMemcpy(dst, device, bytes, hipMemcpyDeviceToHost)); }
    void verify(const void* src) const {
        std::vector<uint8_t> copy(bytes);
        get(copy.data());
        insist(!std::memcmp(src, copy.data(), bytes), "read-only input changed");
    }
};

struct Image {
    hipModule_t module = nullptr;
    hipFunction_t function = nullptr;
    int capacity = 0;
    Image() = default;
    Image(const Image&) = delete;
    Image& operator=(const Image&) = delete;
    ~Image() { if (module && !OK(hipModuleUnload(module))) closed = false; }

    void load(const char* path, const char* symbol, int dynamic, int vgpr, int lds, int blocks) {
        RUN(hipModuleLoad(&module, path));
        RUN(hipModuleGetFunction(&function, module, symbol));
        Resources r;
        insist(r.query(function, dynamic) && r.threads >= 256 && r.vgpr == vgpr && r.lds == lds &&
               !r.local && r.blocks == blocks && blocks > 0, "module resource or occupancy mismatch");
        capacity = blocks * 60;
    }
};

struct Event {
    hipEvent_t handle = nullptr;
    Event() { RUN(hipEventCreate(&handle)); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
    ~Event() { if (handle && !OK(hipEventDestroy(handle))) closed = false; }
};

// Each build occupies each order position twice. Reverse each rotation to
// balance which build precedes a measurement. Keep the individual observations.
template<int N, class Fixture>
static void compare(Image (&images)[N], Fixture& fixture, bool timed) {
    using Output = std::vector<uint32_t>;
    std::vector<Output> controls;
    auto run = [&](int shape, int round, int slot, int arm) {
        const auto& image = images[arm];
        const int blocks = fixture.blocks(image);
        const int launches = round ? 16 : 1;
        float ms = 0.0f;
        fixture.reset();
        if (round) {
            Event start, end;
            RUN(hipEventRecord(start.handle, nullptr));
            for (int i = 0; i < launches; ++i) fixture.launch(image, blocks);
            RUN(hipEventRecord(end.handle, nullptr));
            RUN(hipEventSynchronize(end.handle));
            RUN(hipEventElapsedTime(&ms, start.handle, end.handle));
            insist(std::isfinite(ms) && ms > 0, "invalid GPU interval");
        } else {
            fixture.launch(image, blocks);
        }
        insist(closed, "event release failed");
        Output out = fixture.read();
        if (!round && !slot) controls.push_back(out);
        insist(out == controls.at(shape), "output differs from first control");
        std::printf("%d,%d,%d,%d,%d,%d,%.9g\n", shape, round, slot, arm, blocks, launches, double(ms));
    };

    for (int shape = 0; shape < fixture.cases; ++shape) {
        fixture.prepare(shape);
        for (int i = 0; i < N; ++i) run(shape, 0, i, i);
        run(shape, 0, N, 0);
        fixture.verify();
    }
    fixture.verify_inputs();
    if (!timed) return;
    for (int shape = 0; shape < fixture.cases; ++shape) {
        fixture.prepare(shape);
        for (int r = 0; r < 2*N; ++r) {
            for (int i = 0; i < N; ++i) {
                int arm = (r/2 + (r%2 ? N-1-i : i)) % N;
                run(shape, r+1, i, arm);
            }
        }
        fixture.verify();
    }
    fixture.verify_inputs();
}

// Device, target, symbol, fixture mode, timing and one path/resource tuple per build.
template<class Fixture, int N>
static int run_probe(int argc, char** argv, int mode, int dynamic) {
    if (argc != 6+4*N) return 2;
    const int device = number(argv[1]), timed = number(argv[5]);
    if (device < 0 || (timed != 0 && timed != 1)) return 2;
    hipDeviceProp_t prop{};
    int version = 0;
    if (!select_device(device, argv[2], prop, version)) return 3;
    try {
        Image images[N];
        for (int i = 0; i < N; ++i) {
            const int pos = 6 + 4*i;
            images[i].load(argv[pos], argv[3], dynamic, number(argv[pos+1]),
                           number(argv[pos+2]), number(argv[pos+3]));
        }
        Fixture fixture(mode);
        compare(images, fixture, timed != 0);
    } catch (const Failure&) {
        return 4;
    }
    return closed ? 0 : 5;
}
