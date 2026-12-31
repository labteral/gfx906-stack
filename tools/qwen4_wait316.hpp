// Optional host observer for one unbatched gfx906 verifier. No device launches.
#pragma once
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace wait316 {
using Tick = unsigned long long;
using Clock = std::chrono::steady_clock;

struct Capture {
    struct Layer {
        int jobs, pulls;
        Tick pool_ns;
    };
    Layer layers[40]{};
    const void* owner = nullptr;
    int khz = 0, width = 0, next = 0;
    Tick windows = 0, last = 0;
    bool failed = false, pending = false, device_hits = false;

    void reject() {
        if (!failed) std::fputs("wait316_invalid\n", stderr);
        failed = true;
    }

    void begin(const void* verifier, int t, int rate) {
        if (failed || pending || !verifier || t < 1 || t > 64 || rate <= 0 ||
            (owner && (owner != verifier || rate != khz))) return reject();
        if (!owner) {
            owner = verifier;
            khz = rate;
            std::fprintf(stderr, "wait316_begin %d\n", khz);
        }
        next = 0;
        width = t;
        pending = true;
    }

    // One callback per layer. cpu_jobs is a host-only counter, read by Strata's
    // PCIe balancer only. That mode is excluded before this scope can be entered.
    struct Pool {
        Capture* cap;
        int32_t& jobs;
        int32_t saved = 0;
        Clock::time_point start;

        Pool(Capture* c, int64_t layer, int32_t& count, bool hits) : cap(c), jobs(count) {
            if (!cap || cap->failed) { cap = nullptr; return; }
            if (!cap->pending || layer != cap->next || layer >= 40 || (layer && hits != cap->device_hits)) {
                cap->reject();
                cap = nullptr;
                return;
            }
            cap->device_hits = hits;
            saved = jobs;
            jobs = -1;  // A callback that skipped publication must not inherit the previous count.
            start = Clock::now();
        }

        void finish(int pulls) {
            if (!cap) return;
            const auto dt = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
            if (jobs < 0 || pulls < 0 || pulls > 8 * cap->width || jobs > 8 * cap->width - pulls ||
                (cap->device_hits && pulls) || dt < 0) return cap->reject();
            cap->layers[cap->next++] = {jobs, pulls, static_cast<Tick>(dt)};
            cap = nullptr;
        }

        ~Pool() {
            if (!cap) return;
            if (jobs == -1) jobs = saved;
            cap->reject();
        }
    };

    // The pinned gfx906 stamp kernel multiplies each tick by 40. Recover
    // ticks first and use the queried device rate for conversion in the reader.
    void collect(const void* verifier, bool ok, const Tick* data, size_t count, size_t stride) {
        if (failed || !pending || owner != verifier || !ok || !data || next != 40 ||
            stride < 25 || stride > count / 40) return reject();
        char buffer[40 * 256];
        size_t used = 0;
        for (int l = 0; l < 40; ++l) {
            const auto* t = data + l * stride;
            if (!t[0] || t[0] <= last || t[24] <= t[0]) return reject();
            Tick prev = t[0];
            for (int i = 18; i <= 24; ++i) {
                if (device_hits && (i == 21 || i == 22)) {
                    if (t[i]) return reject();
                    continue;
                }
                if (t[i] < prev || t[i] % 40) return reject();
                prev = t[i];
            }
            if (t[0] % 40) return reject();
            last = t[24];
            const auto& a = layers[l];
            const int n = std::snprintf(buffer + used, sizeof buffer - used,
                "wait316 %llu %d %d %d %d %d %llu %llu %llu %llu %llu\n",
                windows + 1, l, width, int(device_hits), a.jobs, a.pulls, a.pool_ns,
                (t[24] - t[0]) / 40, (t[19] - t[18]) / 40,
                device_hits ? 0ull : (t[21] - t[20]) / 40,
                (t[23] - t[device_hits ? 20 : 22]) / 40);
            if (n <= 0 || size_t(n) >= sizeof buffer - used) return reject();
            used += size_t(n);
        }
        if (std::fwrite(buffer, 1, used, stderr) != used) return reject();
        ++windows;
        pending = false;
    }

    ~Capture() {
        if (!failed && !pending && windows) std::fprintf(stderr, "wait316_end %llu\n", windows);
        else reject();
    }
};

inline Capture* active() {
    static const bool enabled = [] {
        const char* v = std::getenv("STRATA_TEST_WAIT316");
        return v && std::strcmp(v, "1") == 0;
    }();
    if (!enabled) return nullptr;
    static thread_local Capture stream;
    return &stream;
}
}  // namespace wait316
