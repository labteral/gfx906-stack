// Host-only HIP setup shared by the inspection and synthetic launch tools.
#pragma once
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

static bool select_device(int device, const char* target, hipDeviceProp_t& p, int& version) {
    if (!OK(hipRuntimeGetVersion(&version))) return false;
    if (version != 70253211 || HIP_VERSION != version) {
        std::fprintf(stderr, "Expected HIP 7.2.53211, got headers %d and runtime %d\n", HIP_VERSION, version);
        return false;
    }
    if (!OK(hipGetDeviceProperties(&p, device))) return false;
    const char* arch = p.gcnArchName;
    const bool gfx906 = !std::strcmp(arch, "gfx906") || !std::strncmp(arch, "gfx906:", 7);
    if (!gfx906 || (std::strcmp(target, "gfx906") && std::strcmp(arch, target)) ||
        p.multiProcessorCount != 60 || p.warpSize != 64 || p.sharedMemPerMultiprocessor != 65536) {
        std::fprintf(stderr, "Unexpected device %s, %d CUs, wave %d, %zu LDS bytes for %s\n",
                     arch, p.multiProcessorCount, p.warpSize, p.sharedMemPerMultiprocessor, target);
        return false;
    }
    return OK(hipSetDevice(device));
}

struct Resources {
    int vgpr = -1, lds = -1, local = -1, threads = -1, blocks = -1;
    bool query(hipFunction_t f, int dynamic) {
        return OK(hipFuncGetAttribute(&threads, HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, f)) &&
               OK(hipFuncGetAttribute(&vgpr, HIP_FUNC_ATTRIBUTE_NUM_REGS, f)) &&
               OK(hipFuncGetAttribute(&lds, HIP_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, f)) &&
               OK(hipFuncGetAttribute(&local, HIP_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, f)) &&
               OK(hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, f, 256, dynamic));
    }
};
