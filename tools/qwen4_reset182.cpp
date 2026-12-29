// Compare the two real CPU implementations, linked into one process.
#include "reference.hpp"
#include "strata/spec/suffix_drafter.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>

using Old = reference::spec::SuffixDrafter;
using New = strata::spec::SuffixDrafter;
using Ids = std::vector<int32_t>;
static constexpr size_t capacity = 262144 + 4096;
static constexpr auto flag = "STRATA_GFX906_RESET182";
static void check(bool ok) {
    if (!ok) throw std::runtime_error("suffix reset mismatch");
}

namespace strata::spec {
// The test build grants friendship in its temporary copy only.
struct ResetProbe {
    static_assert(sizeof(SuffixDrafter::Slot) == 48);
    static_assert(sizeof(New) == sizeof(Old));
    static uint32_t generation(const New& d) {
#ifdef STRATA_HIP_GFX906
        return d.generation_;
#else
        return 0;
#endif
    }
    static void force_wrap(New& d) {
#ifdef STRATA_HIP_GFX906
        d.generation_ = UINT32_MAX;
#else
        (void)d;
#endif
    }
    static void collisions(New& d, bool v2) {
        for (auto* tab : {&d.table_, &d.table6_}) {
            if (tab->empty()) { check(!v2); continue; }
            // Same initial position, probing across the end of the array.
            auto a = d.mask_, b = a + tab->size(), c = b + tab->size();
            check(!d.find_slot(*tab, a, false));
            d.find_slot(*tab, a, true)->n = 2;
            d.find_slot(*tab, b, true)->n = 3;
            check(d.find_slot(*tab, a, false)->n == 2 && d.find_slot(*tab, b, false)->n == 3);
            d.reset();
            check(!d.find_slot(*tab, b, false));
            check(d.find_slot(*tab, c, true)->n == 0);
            check(!d.find_slot(*tab, a, false) && !d.find_slot(*tab, b, false));
            check(d.find_slot(*tab, b, true)->n == 0);
            d.reset();
        }
    }
    static void wrap(New& d, bool v2) {
        check(generation(d) == 1);
        for (auto* tab : {&d.table_, &d.table6_})
            if (!tab->empty()) d.find_slot(*tab, 1, true)->n = 3;
        force_wrap(d);
        d.reset();
        check(generation(d) == 1);
        for (auto* tab : {&d.table_, &d.table6_})
            if (!tab->empty()) check(!d.find_slot(*tab, 1, false));
        collisions(d, v2);
    }
    static size_t bytes(const New& d) {
        return (d.table_.size() + d.table6_.size()) * sizeof(New::Slot);
    }
};
}
using Probe = strata::spec::ResetProbe;

static size_t compare(bool v2, size_t cap, bool enabled) {
    Old::set_v2_default(v2);
    New::set_v2_default(v2);
    Old a(3, 64, cap);
    New b(3, 64, cap);
    check(Probe::generation(b) == unsigned(enabled));
    if (enabled) Probe::wrap(b, v2);
    else Probe::collisions(b, v2);
    std::mt19937 rng(182 + v2);
    size_t calls = 0;
    for (int trial = 0; trial < 64; ++trial) {
        a.reset(); b.reset();
        check(a.size() == 0 && b.size() == 0 && b.last_match() == 0 && b.last_source() == 0);
        const int cons = trial % 4 == 0 ? 6 : 0;
        a.set_consensus(cons); b.set_consensus(cons);
        const int digit = trial % 3 == 0 ? 0 : -1;
        a.set_numeric(digit); b.set_numeric(digit);
        Ids prefix(trial % 8 == 0 ? 0 : rng() % 192);
        for (auto& i : prefix) i = int32_t(rng() % 11);
        a.append(prefix.data(), prefix.size()); b.append(prefix.data(), prefix.size());
        a.set_prompt_len(prefix.size()); b.set_prompt_len(prefix.size());
        for (int j = 0; j < 96; ++j) {
            const int k = int(rng() % 64), ne = int(rng() % 5);
            int32_t extra[4] = {1, 2, 3, 4};
            for (int z : {ne, 0}) {
                int32_t x[64]{}, y[64]{};
                int nx = a.propose_after(extra, z, k, x);
                int ny = b.propose_after(extra, z, k, y);
                check(nx >= 0 && nx <= k && ny == nx && std::equal(x, x + nx, y) &&
                      a.last_match() == b.last_match() && a.last_source() == b.last_source() &&
                      a.history() == b.history());
                const int accept = int(rng() % (nx + 1));
                a.observe(nx, accept); b.observe(ny, accept);
                ++calls;
            }
            int32_t token = prefix.empty() || j % 13 == 0 ? int32_t(rng() % 9) : prefix[j % prefix.size()];
            a.append(token); b.append(token);
        }
    }
    return calls;
}

static void switches() {
    for (auto value : {"", "0", "1a", "yes", "01", " 1", "1"}) {
        check(setenv(flag, value, 1) == 0);
        New d(3, 64, 32);
        bool enabled = false;
#ifdef STRATA_HIP_GFX906
        enabled = std::string(value) == "1";
#endif
        check(Probe::generation(d) == unsigned(enabled));
        check(unsetenv(flag) == 0);
        d.reset();
        check(Probe::generation(d) == (enabled ? 2u : 0u));
    }
}

using Clock = std::chrono::steady_clock;
template<class Drafter> static auto timed(Drafter& d, const Ids& prompt) {
    const auto t0 = Clock::now();
    d.reset();
    const auto t1 = Clock::now();
    for (auto id : prompt) d.append(id);
    d.set_prompt_len(prompt.size());
    const auto t2 = Clock::now();
    check(d.size() == prompt.size());
    using Ns = std::chrono::nanoseconds;
    return std::array<int64_t, 2>{std::chrono::duration_cast<Ns>(t1 - t0).count(),
                                  std::chrono::duration_cast<Ns>(t2 - t0).count()};
}

static void bench(bool v2, const Ids& source) {
    Old::set_v2_default(v2); New::set_v2_default(v2);
    Old a(3, 64, capacity);
    check(setenv(flag, "1", 1) == 0);
    New b(3, 64, capacity);
    check(Probe::generation(b) && Probe::bytes(b) == (v2 ? 96 : 48) * 1024 * 1024);
    for (int n : {16, 512, 4096, 32768, 131072, 262144}) {
        std::mt19937 rng(182 + n);
        Ids prompt(n);
        for (int i = -4; i < 16; ++i) {
            if (source.empty()) {
                for (auto& token : prompt) token = int32_t(rng() % 248044);
            } else {
                const size_t start = rng() % source.size();
                for (int j = 0; j < n; ++j) prompt[j] = source[(start + j) % source.size()];
            }
            auto first = (i % 2) ? timed(b, prompt) : timed(a, prompt);
            auto second = (i % 2) ? timed(a, prompt) : timed(b, prompt);
            if (i % 2) first.swap(second);
            check(a.history() == b.history());
            int32_t x[64], y[64];
            int nx = a.propose(63, x), ny = b.propose(63, y);
            check(nx == ny && std::equal(x, x + nx, y));
            if (i >= 0)
                std::cout << (source.empty() ? "random," : "code,") << (v2 + 1) << ',' << n << ',' << i << ',' << first[0] << ',' << second[0]
                          << ',' << first[1] << ',' << second[1] << '\n';
        }
    }
}

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--bench") {
        Ids source;
        int32_t id;
        while (std::cin >> id) { check(id >= 0 && id < 248044); source.push_back(id); }
        check(std::cin.eof() && (source.empty() || source.size() == 253272));
        bench(false, {}); bench(true, {});
        if (!source.empty()) { bench(false, source); bench(true, source); }
        return 0;
    }
    switches();
    size_t calls = 0;
    for (bool on : {false, true}) {
        check(setenv(flag, on ? "1" : "0", 1) == 0);
#ifndef STRATA_HIP_GFX906
        on = false;
#endif
        for (bool v2 : {false, true})
            for (size_t cap : {8, 1024}) calls += compare(v2, cap, on);
    }
    std::cout << calls << " proposals checked\n";
}
