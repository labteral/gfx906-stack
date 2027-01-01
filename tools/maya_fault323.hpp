// Included only in disposable CPU tests. The copied reader calls this on
// first use. Neither ggml nor the original reader sees the replacement.
static const uint64_t* fault_grid323() {
    static const auto grid = [] {
        std::vector<uint64_t> copy(iq2xxs_grid, iq2xxs_grid + 256);
        copy[255] = copy[0];
        std::fputs("fault323: substituted entry 255\n", stderr);
        return copy;
    }();
    return grid.data();
}
