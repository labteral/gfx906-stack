// Called by gfx906_occupancy.py with a verified set of AMDGPU images.
// Resolve one function per module, query resources and unload without a launch.
#include <hip/hip_runtime_api.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static bool check(hipError_t result, const char* call) {
    if (result == hipSuccess) return true;
    std::fprintf(stderr, "%s failed (%d, %s)\n", call, int(result), hipGetErrorName(result));
    return false;
}

#define OK(call) check((call), #call)

static int number(const char* arg) {
    char* end = nullptr;
    long n = std::strtol(arg, &end, 10);
    return end != arg && !*end && n >= 0 && n <= 65536 ? int(n) : -1;
}

int main(int argc, char** argv) {
    // Device ordinal, target, symbol, dynamic LDS, two or three code objects.
    if (argc != 7 && argc != 8) return 2;
    const int device = number(argv[1]), dynamic = number(argv[4]);
    if (device < 0 || (dynamic != 0 && dynamic != 2304 && dynamic != 9216)) return 2;
    hipDeviceProp_t p{};
    int version = 0;
    if (!OK(hipRuntimeGetVersion(&version))) return 3;
    if (version != 70253211 || HIP_VERSION != version) {
        std::fprintf(stderr, "Expected HIP 7.2.53211, got headers %d and runtime %d\n", HIP_VERSION, version);
        return 3;
    }
    if (!OK(hipGetDeviceProperties(&p, device))) return 3;
    const char* arch = p.gcnArchName;
    const bool gfx906 = !std::strcmp(arch, "gfx906") || !std::strncmp(arch, "gfx906:", 7);
    if (!gfx906 || (std::strcmp(argv[2], "gfx906") && std::strcmp(arch, argv[2])) ||
        p.multiProcessorCount != 60 || p.warpSize != 64 || p.sharedMemPerMultiprocessor != 65536) {
        std::fprintf(stderr, "Unexpected device %s, %d CUs, wave %d, %zu LDS bytes for %s\n",
                     arch, p.multiProcessorCount, p.warpSize, p.sharedMemPerMultiprocessor, argv[2]);
        return 3;
    }
    if (!OK(hipSetDevice(device))) return 3;
    for (int i = 5; i < argc; ++i) {
        hipModule_t module = nullptr;
        hipFunction_t f = nullptr;
        int vgpr = -1, lds = -1, local = -1, threads = -1, blocks = -1;
        if (!OK(hipModuleLoad(&module, argv[i]))) return 4;
        const bool ok =
            OK(hipModuleGetFunction(&f, module, argv[3])) &&
            OK(hipFuncGetAttribute(&threads, HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, f)) &&
            OK(hipFuncGetAttribute(&vgpr, HIP_FUNC_ATTRIBUTE_NUM_REGS, f)) &&
            OK(hipFuncGetAttribute(&lds, HIP_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, f)) &&
            OK(hipFuncGetAttribute(&local, HIP_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, f)) &&
            OK(hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, f, 256, dynamic));
        if (!OK(hipModuleUnload(module)) || !ok) return 4;
        std::printf("%d,%s,%d,%d,%d,%d,%d,%d,%d,%d\n", i-5, arch, version, p.multiProcessorCount,
                    threads, vgpr, lds, local, dynamic, blocks);
    }
    return 0;
}
