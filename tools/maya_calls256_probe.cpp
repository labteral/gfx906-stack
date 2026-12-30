// Read the calibrated mode even when the paired reader is disabled.
// This extra symbol exists only in the CPU benchmark executable.
#include "maya/src/ds4/ds4_iq_cpu.cpp"

namespace maya::ds4::gguf {
extern "C" int calls256_mode() {
    return isa().avx2 && isa().f16c && own_nt(GGML_TYPE_IQ1_S,1) && !fast_iq1s_cfg().ok
        ? g_iq1_fma : 0;
}
}
