// Called by gfx906_occupancy.py with a verified set of AMDGPU images.
// Resolve one function per module, query resources and unload without a launch.
#include "gfx906_device.hpp"

int main(int argc, char** argv) {
    // Device ordinal, target, symbol, dynamic LDS, two or three code objects.
    if (argc != 7 && argc != 8) return 2;
    const int device = number(argv[1]), dynamic = number(argv[4]);
    if (device < 0 || (dynamic != 0 && dynamic != 2304 && dynamic != 9216)) return 2;
    hipDeviceProp_t p{};
    int version = 0;
    if (!select_device(device, argv[2], p, version)) return 3;
    for (int i = 5; i < argc; ++i) {
        hipModule_t module = nullptr;
        hipFunction_t f = nullptr;
        Resources r;
        if (!OK(hipModuleLoad(&module, argv[i]))) return 4;
        const bool ok = OK(hipModuleGetFunction(&f, module, argv[3])) && r.query(f, dynamic);
        if (!OK(hipModuleUnload(module)) || !ok) return 4;
        std::printf("%d,%s,%d,%d,%d,%d,%d,%d,%d,%d\n", i-5, p.gcnArchName, version, p.multiProcessorCount,
                    r.threads, r.vgpr, r.lds, r.local, dynamic, r.blocks);
    }
    return 0;
}
