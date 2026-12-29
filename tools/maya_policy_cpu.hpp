#pragma once
// CPU reference for the votes policy. One instance per independent stream.
// The scorer sees only the current layer's 384 presence bits and its own state.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <vector>

namespace gfx906_vote {
constexpr int layers = 40, experts = 384, stride = 4;
constexpr int history = 1024, neighbors = 32;
using Bits = std::array<uint64_t, experts / 64>;

inline int count(const Bits &bits) {
    int n = 0;
    for (auto v : bits) n += __builtin_popcountll(v);
    return n;
}

struct Policy {
    Bits past[layers][history]{};
    uint32_t seen[layers][experts]{};
    uint16_t context[history]{};
    uint8_t sizes[layers / stride][history]{};
    int keys[history]{};
    int used = 0, cursor = 0, matches = 0;
    uint64_t unit = 1;
    struct Vote { int index; uint64_t weight; };
    Vote votes[neighbors]{};

    void match(int layer, const Bits &query) {
        const int n = count(query);
        auto &length = sizes[layer / stride];
        int total = 0;
        // A key must have three strictly earlier successors than this visit.
        for (int j = 0; j < used - 3; ++j) {
            const int index = (cursor + history - used + j) % history;
            Bits common;
            for (size_t w = 0; w < common.size(); ++w)
                common[w] = query[w] & past[layer][index][w];
            const int dice = 2048 * count(common) / (n + length[index]);
            const int score = layer ? (3 * context[j] + dice) / 4 : dice;
            context[j] = static_cast<uint16_t>(score);
            if (score) keys[total++] = score * history + j;
        }
        length[cursor] = static_cast<uint8_t>(n);
        matches = std::min(total, neighbors);
        if (total > matches)
            std::nth_element(keys, keys + matches, keys + total, std::greater<int>());
        uint64_t sum = 0;
        for (int k = 0; k < matches; ++k) {
            const int j = keys[k] % history;
            const uint64_t score = keys[k] / history;
            const uint64_t weight = score * score * score * score;
            votes[k] = {(cursor + history - used + j) % history, weight};
            sum += weight;
        }
        unit = sum ? 9 * sum : 1;
    }

    void visit(int layer, const Bits &query, uint64_t *out) {
        if (layer % stride == 0) match(layer, query);
        for (int e = 0; e < experts; ++e) {
            auto &v = seen[layer][e];
            out[e] = unit * (4 * (v & 1u) + 2 * __builtin_popcount(v & 15u) + __builtin_popcount(v));
            v = (v << 1) | ((query[e / 64] >> (e % 64)) & 1u);
        }
        for (int k = 0; k < matches; ++k) {
            for (int d = 1; d <= 3; ++d) {
                const auto &bits = past[layer][(votes[k].index + d) % history];
                const uint64_t add = 256 * (5 - d) * votes[k].weight;
                for (size_t w = 0; w < bits.size(); ++w)
                    for (auto v = bits[w]; v; v &= v - 1)
                        out[64 * w + __builtin_ctzll(v)] += add;
            }
        }
        past[layer][cursor] = query;
        if (layer == layers - 1) {
            cursor = (cursor + 1) % history;
            used = std::min(history, used + 1);
        }
    }
};

// Owned by one service thread. No incomplete window may supply a future vote.
struct Stream {
    Policy state;
    unsigned next = 0;
    int expected = 0, width = 0;
    uint64_t completed = 0, resets = 0, skipped = 0;

    void invalidate() {
        if (expected || state.used) ++resets;
        expected = 0;
        state.used = state.cursor = state.matches = 0;
        // The valid ring length, keys and context restart at the next layer zero.
        std::memset(state.seen, 0, sizeof(state.seen));
    }

    template<class Row>
    bool submit(int layer, unsigned seq, int n, int k, int exp, const Row* ids, std::vector<uint64_t>& out) {
        out.clear();
        // Drafter visits can separate complete windows. A gap *within* one
        // window makes its history unusable. Resume only from layer zero.
        if (expected && (layer != expected || n != width || seq != next)) invalidate();
        if (layer != expected || n < 1 || n > 16 || k != 6 || exp != experts || !ids) {
            if (state.used || expected) invalidate();
            ++skipped;
            return false;
        }
        Bits query{};
        for (int t = 0; t < n; ++t) {
            for (int i = 0; i < 6; ++i) {
                const int e = ids[t][i];
                if (e < 0 || e >= experts) {
                    invalidate();
                    ++skipped;
                    return false;
                }
                for (int j = 0; j < i; ++j) {
                    if (ids[t][j] == e) {
                        invalidate();
                        ++skipped;
                        return false;
                    }
                }
                query[e / 64] |= uint64_t(1) << (e % 64);
            }
        }
        out.resize(experts);
        state.visit(layer, query, out.data());
        width = n;
        next = seq + 1;
        expected = (layer + 1) % layers;
        if (!expected) ++completed;
        return true;
    }
};
}  // namespace gfx906_vote
