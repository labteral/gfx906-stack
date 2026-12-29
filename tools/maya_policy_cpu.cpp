#include "maya_policy_cpu.hpp"

using namespace gfx906_vote;
// In-memory test adapter. Inputs are distinct-pick masks, in window/layer order.
extern "C" size_t maya_policy_scores(const uint64_t *input, uint64_t *output, size_t windows) {
    auto state = std::make_unique<Policy>();
    for (size_t t = 0; t < windows; ++t) {
        for (int layer = 0; layer < layers; ++layer) {
            Bits query;
            std::memcpy(query.data(), input, sizeof(query));
            if (!count(query) || count(query) > 96) return 0;
            state->visit(layer, query, output);
            input += query.size();
            output += experts;
        }
    }
    return sizeof(Policy);
}
