// Deterministic host clocks for the paired-delay calculation.
#include "maya_workers317.hpp"
#include <cassert>
#include <string>

int main(int argc, char** argv) {
    using namespace workers317;
    assert(argc == 2);
    const std::string mode(argv[1]);
    Probe p;
    const auto visit = [&](int id, Time end, Time late) {
        Visit& v = p.visits[id];
        v.begin = p.begin;
        v.end = end - (id == 1 ? 0 : 1000 * (id + 1));
        v.c0 = 0;
        v.c1 = v.end - v.begin - late;
        v.jobs = 1;
        v.ok = true;
    };
    if (mode == "cutoffs") {
        p.start(20000);
        const Time gaps[] = {249999, 250000, 999999, 1000000, 3999999, 4000000};
        for (int i = 0; i < 6; ++i) visit(i + 1, p.begin + 5000000, gaps[i]);
        p.finish(6, p.begin + 5000000);
        return 0;
    }
    for (int batch = 0; batch < 2; ++batch) {
        p.start(20000);
        p.begin = 1 + batch * (horizon + (mode == "far"));
        const Time end = p.begin + 5000000;
        visit(0, end, 4000000);
        int n = 1;
        for (int id = 1; id <= 4; ++id) {
            if (mode == "absent" && batch && (id == 2 || id == 3)) continue;
            const bool slow = mode == "all" || ((id <= 2) != (mode == "swap" && batch));
            visit(id, end, slow ? 4000000 : 0);
            ++n;
        }
        if (mode == "invalid") p.visits[1].ok = false;
        if (mode == "partial") return 0;
        p.finish(n + (mode == "tickets"), end);
    }
}
