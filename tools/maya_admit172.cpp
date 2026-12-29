// Test only, no HIP or service changes. Replay Maya's actual vote138 choices
// with an optional veto after a pull and victim have both been selected.
#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <tuple>
#include "maya_policy_cpu.hpp"

namespace admit172 {
constexpr int N = 18, horizon = 4, history = 128;
using Vector = std::array<double, N>;
using Matrix = std::array<std::array<double, N+1>, N>;
struct Pair {
    int layer, incoming, old;
    Vector x;
    bool keep;
};
struct Cell {
    int rows = 0, host = 0, pulls = 0, cpu = 0, landed = 0, bypass = 0, contested = 0;
    long long cost = 0;
};

struct Admission {
    const gfx906_vote::Policy *votes = nullptr;
    bool active = false;
    int window = 0;
    // The full counters apply to this fold, not to an independent layer.
    int decisive = 0, correct = 0, admit_correct = 0, neither = 0, tied = 0;
    int bypass_decisive = 0, bypass_correct = 0;
    Cell totals[4][2][2]{}, *cell = nullptr;
    int last[40][384]{};
    bool reused[40][384]{};
    Matrix normal{}, ring[history]{};
    Vector w{};
    std::array<std::vector<Pair>, horizon+1> pending;

    explicit Admission(bool learn) : active(learn) {
        if (learn) for (auto& queue : pending) queue.reserve(16 * 40);
    }

    template<class Picks>
    void account(int layer, bool mixed, int width, const Picks& ex, int planned, int cost) {
        cell = &totals[window / 605][width > 6][mixed];
        // Layers 0 and 2 start the IQ1 and mixed sets respectively.
        if (layer == (mixed ? 2 : 0)) cell->rows += width;
        cell->host += int(ex.size());
        cell->pulls += planned;
        cell->cost += cost;
        for (int q = planned; q < int(ex.size()); ++q) cell->cpu -= ex[q].first;
    }

    void hit(int layer, int e) {
        if (!active) return;
        last[layer][e] = window;
        reused[layer][e] = true;
    }

    bool decide(int layer, int incoming, int old, const Vector& x) {
        double prediction = 0;
        for (int j = 0; j < N; ++j) prediction += w[j]*x[j];
        const bool keep = prediction > 0.10;
        auto& queue = pending[window % pending.size()];
        assert(queue.size() < 16 * 40);
        queue.push_back({layer, incoming, old, x, keep});
        return keep;
    }

    template<class Layer, class Row>
    bool bypass(int layer, const Layer& l, int slot, int incoming, int count, const Row* ids, int width) {
        const int old = l.rc_exp[slot];
        if (old >= 0) ++cell->contested;
        if (active && old >= 0) {
            assert(votes && votes->unit && l.votes138.size() == 384 && l.seen123.size() == 384);
            const int age = window - last[layer][old];
            assert(age >= 1 && count >= 1 && count <= width);
            auto present = [&](int row) {
                return std::find(ids[row], ids[row]+6, incoming) != ids[row]+6;
            };
            Vector x{1., double(width == 1), double(width > 6), double(layer < 20),
                     double(count >= 2), double(present(0)), double(present(width-1)),
                     double(reused[layer][old]), std::min(age,16)/16., double(age == 1)};
            int i = 10;
            for (int e : {incoming, old}) {
                const auto bits = l.seen123[e];
                x[i++] = std::log2(1 + double(l.votes138[e]) / votes->unit)/8;
                x[i++] = std::log2(1 + __builtin_popcount(bits))/5;
                x[i++] = __builtin_popcount(bits & 15u)/4.;
                x[i++] = bits & 1u;
            }
            if (decide(layer, incoming, old, x)) {
                ++cell->bypass;
                return true;
            }
        }
        if (active) {
            last[layer][incoming] = window;
            reused[layer][incoming] = false;
        }
        ++cell->landed;
        return false;
    }

    void fit(const Matrix& block) {
        auto& prev = ring[(window-horizon) % history];
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j <= i; ++j) {
                normal[i][j] += block[i][j] - prev[i][j];
                normal[j][i] = normal[i][j];
            }
            normal[i][N] += block[i][N] - prev[i][N];
        }
        prev = block;
        auto a = normal;
        for (int i = 0; i < N; ++i) {
            a[i][i] += 32;
            assert(a[i][i] > 0);
            for (int k = i+1; k < N; ++k) {
                const double factor = a[k][i] / a[i][i];
                for (int j = i+1; j <= N; ++j) a[k][j] -= factor * a[i][j];
            }
        }
        for (int i = N-1; i >= 0; --i) {
            double dot = 0;
            for (int j = i+1; j < N; ++j) dot += a[i][j] * w[j];
            w[i] = (a[i][N] - dot) / a[i][i];
        }
    }

    // Only the four completed windows after the decision may label the pair.
    // The highest set bit is the earliest visit. Ignore equal first visits.
    static unsigned first(unsigned bits) {
        bits &= 15;
        return bits ? 32u - __builtin_clz(bits) : 0;
    }
    void close() {
        if (active && window >= horizon) {
            auto& matured = pending[(window-horizon) % pending.size()];
            Matrix block{};
            for (const auto& p : matured) {
                const auto* seen = votes->seen[p.layer];
                const auto a = first(seen[p.incoming]), b = first(seen[p.old]);
                if (a == b) {
                    if (a) ++tied;
                    else ++neither;
                    continue;
                }
                ++decisive;
                correct += p.keep == (b > a);
                admit_correct += a > b;
                bypass_decisive += p.keep;
                bypass_correct += p.keep && b > a;
                for (int i = 0; i < N; ++i) {
                    if (!p.x[i]) continue;
                    block[i][N] += b > a ? p.x[i] : -p.x[i];
                    for (int j = 0; j <= i; ++j) block[i][j] += p.x[i] * p.x[j];
                }
            }
            matured.clear();
            fit(block);
        }
        ++window;
    }
    int censored() const {
        int n = 0;
        for (auto& queue : pending) n += int(queue.size());
        return n;
    }
};
}
using admit172::Admission;
#define ADMIT172
#include "maya_vote138.cpp"

static void test_delay() {
    auto state = std::make_unique<gfx906_vote::Policy>();
    auto m = std::make_unique<Admission>(true);
    m->votes = state.get();
    const admit172::Vector x{1.};
    for (int i = 0; i < 8; ++i) assert(!m->decide(0, 0, 1, x));
    assert(!m->decide(1, 0, 1, x) && !m->decide(2, 0, 1, x));
    for (int i = 0; i < 4; ++i) m->close();
    assert(m->w[0] == 0 && m->censored() == 10);
    state->seen[0][1] = 8;
    state->seen[0][0] = 7;
    state->seen[1][1] = 15;
    state->seen[1][0] = 8;
    state->seen[2][0] = 16;
    m->close();
    assert(m->w[0] == 0.2 && m->tied == 1 && m->neither == 1);
    assert(m->censored() == 0 && m->decisive == 8 && m->decide(0, 0, 1, x));
    state->seen[0][0] = state->seen[0][1] = 0;
    for (int i = 0; i < 128; ++i) m->close();
    assert(m->w[0] == 0. && m->neither == 2 && m->censored() == 0);
    m->w[0] = 0.10;
    assert(!m->decide(0, 0, 1, x));
}

static long long ns(clockid_t clock) {
    timespec t{};
    assert(!clock_gettime(clock, &t));
    return 1000000000LL * t.tv_sec + t.tv_nsec;
}

int main(int argc, char**) {
    assert(argc == 1 || argc == 2);
    test_delay();
    Input input;
    guards(input);
    assert(input.table.empty());
    const bool timing = argc == 2;
    std::puts("round,position,policy,block,widths,blob,rows,host,pulls,cpu_picks,landed,bypass,contested,"
              "split_us,decisive,correct,admit_correct,bypass_decisive,bypass_correct,neither,tied,censored,"
              "wall_ns,cpu_ns");
    for (int rep = timing ? -1 : 0; rep < (timing ? 12 : 1); ++rep) {
        for (int pos = 0; pos < 2; ++pos) {
            const bool learn = pos != (rep > 0 && rep % 2);
            auto m = std::make_unique<Admission>(learn);
            Fixture pass(input);
            pass.admission = m.get();
            const auto t0 = ns(CLOCK_MONOTONIC), c0 = ns(CLOCK_THREAD_CPUTIME_ID);
            pass.replay(true);
            const auto cpu = ns(CLOCK_THREAD_CPUTIME_ID)-c0, wall = ns(CLOCK_MONOTONIC)-t0;
            int challenged = 0;
            std::array<int,4> check{};
            for (const auto& layer : pass.layers) {
                check[0] += layer.host;
                check[1] += layer.pulls;
                check[2] += layer.cpu;
                check[3] += layer.admissions;
            }
            for (int block = 0; block < 4; ++block)
                for (int wide = 0; wide < 2; ++wide)
                    for (int mix = 0; mix < 2; ++mix) {
                        auto& r = m->totals[block][wide][mix];
                        if (!r.rows) continue;
                        check[0] -= r.host;
                        check[1] -= r.pulls;
                        check[2] -= r.cpu;
                        check[3] -= r.landed;
                        assert(r.landed + r.bypass <= r.pulls && r.bypass <= r.contested);
                        challenged += r.contested;
                        if (rep < 0) continue;
                        std::printf("%d,%d,%s,%d,%s,%d,%d,%d,%d,%d,%d,%d,%d,%lld,"
                                    "%d,%d,%d,%d,%d,%d,%d,%d,%lld,%lld\n",
                            rep,pos,learn ? "admit" : "votes",block,wide ? "7-16" : "1-6",
                            mix ? 7649280 : 6912000,r.rows,r.host,r.pulls,r.cpu,r.landed,r.bypass,r.contested,
                            r.cost,m->decisive,m->correct,m->admit_correct,m->bypass_decisive,m->bypass_correct,
                            m->neither,m->tied,m->censored(),wall,cpu);
                    }
            for (int value : check) assert(!value);
            if (learn) assert(challenged == m->decisive + m->neither + m->tied + m->censored());
        }
    }
}
