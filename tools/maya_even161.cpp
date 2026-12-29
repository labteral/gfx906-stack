// Feed the extracted rank131 planner physical slots and independent Python expectations.
// No device, engine startup, model weights, profile or routing data.
#include "ds4_place.hpp"
#include <array>
#include <cstring>
#include <iostream>
#include <type_traits>

namespace maya::ds4 {
#include "even161.inc"
}
using maya::ds4::Even161;

template<class T>
static auto snapshot(const T& value) {
    static_assert(std::is_trivially_copyable_v<T>);
    std::array<unsigned char, sizeof(T)> data;
    std::memcpy(data.data(), &value, sizeof(T));
    return data;
}

static bool check(size_t need, int k) {
    Even161::Rows rows{};
    int after[40];
    for (int i = 0; i < 40; ++i) {
        auto& r = rows[i];
        if (!(std::cin >> r.slots >> r.unit >> r.iq2 >> after[i])) return false;
    }
    const auto input = snapshot(rows);
    Even161 plan{};
    std::memset(&plan, 0x5a, sizeof(plan));
    const auto untouched = snapshot(plan);
    const char* error = Even161::plan(rows, need, plan);
    if (snapshot(rows) != input) return false;
    if (k < 0) return error && *error && snapshot(plan) == untouched;
    if (error || plan.k0 != k || plan.k1 != k) return false;

    uint64_t step = 0, old_main = 0, new_main = 0;
    int moved = 0;
    for (int i = 0; i < 40; ++i) {
        const auto& r = rows[i];
        if (plan.before[i] != r.slots - 2 || plan.after[i] != after[i]) return false;
        const int slots = after[i] + 2;
        if (k >= std::min(r.slots, slots)) return false;
        moved += std::max(0, slots - r.slots);
        step += r.unit;
        old_main += uint64_t(r.slots - k) * r.unit;
        new_main += uint64_t(slots - k) * r.unit;
    }
    return plan.moved == moved && plan.step == step && step == 285327360 &&
           plan.bytes0 == 5453383680ull && plan.bytes1 == plan.bytes0 &&
           old_main == new_main && new_main + k * step == 6024038400ull;
}

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    if (!Even161::requested("1") || Even161::requested(nullptr)) return 1;
    for (const char* v : {"", "0", "01", "10", "11", "2", " 1", "1 ", "1\n", "true"})
        if (Even161::requested(v)) return 1;

    int count, k;
    size_t need;
    if (!(std::cin >> count) || count < 1) return 1;
    for (int i = 0; i < count; ++i)
        if (!(std::cin >> need >> k) || !check(need, k)) {
            std::cerr << "even161 planner case " << i << " failed\n";
            return 1;
        }
    return (std::cin >> std::ws).eof() ? 0 : 1;
}
