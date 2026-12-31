// Feed synthetic counters and two stamp layouts through the actual observer.
#include "qwen4_wait316.hpp"
#ifdef WAIT316_STRATA
#include "profile.inc"
#endif

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    const auto test = [&](const char* name) { return !std::strcmp(argv[1], name); };
    auto* c = wait316::active();
    if (!c) return test("off") ? 0 : 3;
    using wait316::Tick;
    const bool hits = test("hits") || test("stale-slot") || test("hit-pull");
    const int rate = std::atoi(argv[2]);
    int32_t cpu_jobs = 99;
    Tick t0 = 1, stamps[40 * 34 + 4]{};
#ifdef WAIT316_STRATA
    Verifier ver;
#else
    Tick sums[2][3]{};
#endif
    for (int w = 0; w < 4; ++w) {
        const int width = w < 2 ? 1 : 4;
        c->begin(c, width, rate);
        if (test("nested")) c->begin(c, width, rate);
        if (test("unsupported")) c->reject();
        if (c->failed) return 0;
        for (int l = 0; l < 40; ++l) {
            {
                wait316::Capture::Pool p(c, l, cpu_jobs, hits);
                if (cpu_jobs != -1) return 4;
                if (!test("missing")) cpu_jobs = test("overflow") ? 9 : l % 7;
                if (!test("abandoned")) p.finish(test("no-plan") ? -1 : (hits && !test("hit-pull") ? 0 : l % 2));
            }
            if (test("missing") && cpu_jobs != 99) return 5;
            if (c->failed) return 0;
            Tick* t = stamps + 34 * l;
            Tick plan = 100, stage = hits ? 0 : 200;
            Tick response = l == 0 ? rate - 1 : l == 1 ? rate : l == 2 ? 4 * rate - 1 :
                            (l == 3 || l == 7) ? 4 * rate : 1;
            t[0] = 40 * t0;
            t[18] = t[0] + 800;
            t[19] = t[18] + 40 * plan;
            t[20] = t[19] + 400;
            if (!hits) {
                t[21] = t[20] + 40 * stage;
                t[22] = t[21] + 400;
            }
            t[23] = t[hits ? 20 : 22] + 40 * response;
            t[24] = t[23] + 800;
            t0 = t[24] / 40 + 1;
#ifndef WAIT316_STRATA
            auto& s = sums[l % 4 == 3];
            s[0] += plan;
            s[1] += stage;
            s[2] += response;
#endif
        }
        if (test("stale-slot")) stamps[21] = stamps[20];
        if (test("backward")) stamps[23] = stamps[22] - 40;
        if (test("bad-unit")) ++stamps[24];
        if (test("no-stamp")) stamps[22] = 0;
        if (test("stale-window") && w) stamps[0] = 40;
        if (test("truncated")) return 0;
        c->collect(c, !test("copy"), stamps, test("short") ? 1359 : 1360, 34);
        if (c->failed) return 0;
#ifdef WAIT316_STRATA
        ver.last_t_ = width;
        ver.accumulate_profile(stamps);
#endif
    }
    std::puts("GPU stages per window width (ms):");
#ifdef WAIT316_STRATA
    std::fputs(ver.profile_by_t_report().c_str(), stdout);
#else
    for (int width = 1; width <= 4; width += 3) {
        std::printf("T%d (n=2):", width);
        for (int kind = 0; kind < 2; ++kind) {
            const auto& s = sums[kind];
            std::printf("%s waitA %.3f", kind ? " | QSA[" : " GDN[", s[0] * 0.00001);
            if (!hits) std::printf(" waitB %.3f", s[1] * 0.00001);
            std::printf(" waitCPU %.3f ]", s[2] * 0.00001);
        }
        std::puts(" | total 20.00 ms");
    }
#endif
}
