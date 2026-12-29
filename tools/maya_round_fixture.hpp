#pragma once
// Host model for serial lookup and draft observer tests. The clock advances by one ms per call.
#include <algorithm>
#include <cassert>
#include <cmath>
#include <memory>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>
#include "maya/spec/draft_policy.hpp"
#include "maya/spec/suffix_drafter.hpp"

using Seq = std::vector<int>;
double now_ms() {
    static double t = 0;
    return ++t;
}

namespace maya::ds4 {
struct Model {
    Seq context, draft_input, verified;
    std::vector<float> confidences;
    int accept = 0, calls = 0;
    bool sampled = false, fail = false, tree = false, alternate = false;
    const Seq& tokens() const { return context; }
    int pos() const { return (int) context.size(); }
    int draft_block() const { return 5; }
    int verify_max() const { return 16; }
    bool drafts_sampled() const { return sampled; }
    bool has_tree_draft() const { return false; }
    bool last_verify_was_tree() const { return tree; }
    int last_verify_T() const { return (int) verified.size() + 1 + tree; }
    void set_tree_lookup(const int*, int, int) { alternate = true; }
    bool step(int, bool, std::string&) { return true; }
    int sample(float, float, int, float, uint64_t, uint64_t) { return 99; }
    bool draft(int, Seq& d, std::vector<float>& c, std::string&, float, float, int, float, uint64_t,
               uint64_t, int, float, float, int) {
        ++calls;
        d = draft_input;
        if (confidences.empty()) c.assign(d.size(), 1);
        else c = confidences;
        return true;
    }
    bool verify(int, const Seq& d, float, float, int, float, uint64_t, uint64_t, int& a, int& next,
                std::string&, Seq* = nullptr, int = 0) {
        verified = d;
        assert(accept >= 0 && accept <= (int) d.size());
        a = accept;
        next = 99;
        return !fail;
    }
};
}  // namespace maya::ds4
