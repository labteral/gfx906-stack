// Compare the observer with an independent, offline sort. No model or GPU.
#include "maya_next184.hpp"
#include <algorithm>
#include <array>
#include <cstdlib>
#include <numeric>
#include <random>
#include <stdexcept>
#include <tuple>
#include <vector>

using maya::ds4::next184::Probe;
struct Request { int T = 1, na[2] = {-6, 0}, ahead[16][24]{}; };
struct Layer {
    int il = 1, n_exp = 384, k_exp = 6;
    std::array<int, 384> slot{}, ram{};
};

static void check(bool ok) {
    if (!ok) throw std::runtime_error("next184 test");
}

int main() {
    check(setenv("DS4_TEST_NEXT184_AUDIT", "1", 1) == 0);
    for (auto v : {"", "0", "1a", "01", " 1", "yes"}) {
        check(setenv("DS4_TEST_NEXT184", v, 1) == 0);
        Probe p;
        check(!p.enabled);
        p.predict(Layer{}, Request{}, 1);
        check(!p.samples);
    }
    check(setenv("DS4_TEST_NEXT184", "1", 1) == 0);
    Probe p;
    check(p.enabled && !Probe::sample(0, 0, 1) && !Probe::sample(1, -1, 1) &&
          !Probe::sample(1, 39, 1) && !Probe::sample(1, 0, 17) && !Probe::sample(~0u, 0, 1));
    std::mt19937 rng(184);
    unsigned seq = 1;
    int ids[16][8]{}, taken[16]{};
    for (int i = 1; i < 40; ++i) {
        Layer l;
        l.il = i;
        for (int width = 1; width <= 16; ++width) {
            for (int trial = 0; trial < 16; ++trial, seq += 7) {
                Request r;
                r.T = width;
                std::vector<int> pool(384);
                std::iota(pool.begin(), pool.end(), 0);
                for (int e : pool) l.slot[e] = trial == 0 || rng() % 16 == 0 ? e : -1;
                std::array<int, 384> counts{}, best;
                best.fill(6);
                std::vector<int> picks;
                for (int t = 0; t < width; ++t) {
                    std::shuffle(pool.begin(), pool.end(), rng);
                    for (int j = 0; j < 6; ++j) {
                        const int e = pool[j];
                        r.ahead[t][j] = e;
                        counts[e]++;
                        best[e] = std::min(best[e], j);
                    }
                }
                std::vector<std::tuple<int, int, int>> order;
                for (int e : pool)
                    if (counts[e] && l.slot[e] < 0) order.emplace_back(-counts[e], best[e], e);
                std::sort(order.begin(), order.end());
                const int guess = order.empty() ? -1 : std::get<2>(order.front());
                check(Probe::sample(seq, i-1, width));
                p.predict(l, r, seq);
                check(p.pick == guess && p.expected == seq+1);
                // Only now form the target, with hits, partial matches and unrelated routing.
                bool seen[384]{};
                for (int t = 0; t < width; ++t) {
                    std::shuffle(pool.begin(), pool.end(), rng);
                    for (int j = 0; j < 6; ++j) {
                        const int e = trial % 3 == 0 || (trial % 3 == 1 && t % 2) ? r.ahead[t][j] : pool[j];
                        ids[t][j] = e;
                        if (!seen[e] && l.slot[e] < 0) picks.push_back(e);
                        seen[e] = true;
                    }
                }
                std::shuffle(picks.begin(), picks.end(), rng);
                const int n = std::min(int(picks.size()), trial + 1);
                int hits = 0;
                for (int q = 0; q < n; ++q) hits += counts[taken[q] = picks[q]] > 0;
                const int b = guess < 0 ? 0 : counts[guess] > 1 ? 1 : best[guess] == 0 ? 2 : 3;
                auto& cell = p.cells[i][width-1][b];
                const auto old = cell;
                p.score(seq+1, i, width, ids, n, taken);
                check(!p.expected && !p.dropped && cell.visits == old.visits + 1 && cell.raw == old.raw + hits &&
                      cell.pulls == old.pulls + n && cell.used == old.used + (guess >= 0 && seen[guess]) &&
                      cell.paid == old.paid + (std::find(taken, taken+n, guess) != taken+n));
            }
        }
    }
    check(p.samples == 9984);
    p.report();

    Probe bad;
    Layer l;
    Request r;
    for (int i = 0; i < 6; ++i) r.ahead[0][i] = ids[0][i] = i;
    for (int i = 0; i < 12; ++i) {
        Layer layer = l;
        Request req = r;
        if (i == 0) req.na[0] = 6;
        if (i == 1) req.ahead[0][0] = -1;
        if (i == 2) req.ahead[0][1] = 0;
        if (i == 3) layer.ram[0] = layer.slot[0] = -1;
        if (i == 4) req.T = 17;
        bad.predict(layer, req, 1);
        taken[0] = i == 10 ? 6 : 1;
        taken[1] = 1;
        bad.score(i == 5 ? 3 : 2, i == 6 ? 2 : 1, i == 7 ? 2 : 1,
                  ids, i == 8 ? 17 : i == 9 ? -1 : 2, taken);
        check(!bad.expected && bad.dropped == bad.samples);
    }
    return 0;
}
