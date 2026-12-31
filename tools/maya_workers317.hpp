// Optional observer for the 15-way IQ pool. No thread IDs or timestamps leave the process.
#pragma once
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <time.h>
#include <vector>

namespace workers317 {
using Time = unsigned long long;
constexpr int width = 15;
constexpr Time horizon = 8000000;

inline Time now() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

inline bool cpu(Time& t) {
    timespec v{};
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &v)) return false;
    t = Time(v.tv_sec) * 1000000000 + v.tv_nsec;
    return true;
}

struct alignas(64) Visit {
    Time begin = 0, end = 0, c0 = 0, c1 = 0;
    int jobs = 0;
    bool ok = false;

    void start() { begin = now(); ok = cpu(c0); }
    void finish(int n) { ok = ok && cpu(c1); end = now(); jobs = n; }
    Time gap() const {
        const Time wall = end - begin, used = c1 - c0;
        return wall > used ? wall - used : 0;
    }
};

struct Totals {
    Time cutoff, slow = 0, service = 0, last = 0, tail = 0;
    Time exposed = 0, absent = 0, peers = 0, peer_absent = 0;
    Time matched = 0, pairs = 0, repeats = 0, background = 0;
    unsigned previous = 0, prior_delay = 0;

    void add(unsigned active, unsigned delayed, bool adjacent, int final, Time margin) {
        if (delayed & 1u) ++service;
        if (final > 0 && margin && (delayed & (1u << final))) {
            ++last;
            tail += margin;
        }
        // Bit zero is the service thread. Only match pool workers that
        // actually claimed tickets in both consecutive eligible batches.
        unsigned d = 0, p = 0, repeat = 0, other = 0;
        for (int i = 1; i < width; ++i) {
            const unsigned bit = 1u << i;
            const bool late = delayed & bit;
            if (late) ++slow;
            if (!adjacent || !(previous & bit)) continue;
            const bool was_late = prior_delay & bit;
            ++(was_late ? exposed : peers);
            if (!(active & bit)) {
                ++(was_late ? absent : peer_absent);
                continue;
            }
            ++(was_late ? d : p);
            if (late) ++(was_late ? repeat : other);
        }
        if (d && p) {
            ++matched;
            pairs += d * p;
            repeats += repeat * p;
            background += other * d;
        }
        previous = active;
        prior_delay = delayed;
    }

    void print() const {
        std::fprintf(stderr, "workers317 %llu %llu %llu %llu %llu %llu %llu %llu %llu %llu %llu %llu %llu\n",
                     cutoff / 1000, slow, service, last, tail, exposed, absent, peers, peer_absent,
                     matched, pairs, repeats, background);
    }
};

struct Probe {
    Visit visits[width];
    Totals counts[3] = {{250000}, {1000000}, {4000000}};
    Time batches = 0, tickets = 0, workers = 0, callers = 0, elapsed = 0, wall = 0, used = 0, near = 0;
    Time begin = 0, previous_end = 0;
    int spin = 0;
    bool active = false, failed = false;

    void start(int spin_us) {
        for (auto& v : visits) v.jobs = 0;
        spin = spin_us;
        active = true;
        begin = now();
    }

    // Only after a successful ticket claim. The worker list is stable for
    // the pool lifetime and the sole helping caller occupies slot zero.
    Visit* claim(const std::vector<std::thread>& threads) {
        if (!active || threads.size() != width - 1) return nullptr;
        const auto id = std::this_thread::get_id();
        int slot = 0;
        for (int i = 1; i < width; ++i)
            if (id == threads[i - 1].get_id()) { slot = i; break; }
        visits[slot].start();
        return &visits[slot];
    }

    // Called after the existing acquire on done_. No worker touches its
    // slot after publishing the number of tickets it completed.
    void finish(int expected, Time end) {
        active = false;
        int n = 0, final = -1;
        unsigned present = 0, delayed[3]{};
        Time latest = 0, second = 0;
        for (int i = 0; i < width; ++i) {
            const Visit& v = visits[i];
            if (!v.jobs) continue;
            if (!v.ok || v.jobs < 0 || v.jobs > expected - n || v.begin < begin || v.end < v.begin ||
                v.end > end || v.c1 < v.c0) { failed = true; return; }
            n += v.jobs;
            present |= 1u << i;
            for (int k = 0; k < 3; ++k)
                if (v.gap() >= counts[k].cutoff) delayed[k] |= 1u << i;
            if (v.end > latest) { second = latest; latest = v.end; final = i; }
            else if (v.end > second) second = v.end;
            if (i) {
                ++workers;
                wall += v.end - v.begin;
                used += v.c1 - v.c0;
            } else ++callers;
        }
        if (n != expected || !n || end < begin || begin < previous_end) { failed = true; return; }
        const bool adjacent = batches && end - previous_end <= horizon;
        if (adjacent) ++near;
        for (int k = 0; k < 3; ++k)
            counts[k].add(present, delayed[k], adjacent, final, second ? latest - second : 0);
        ++batches;
        tickets += n;
        elapsed += end - begin;
        previous_end = end;
    }

    ~Probe() {
        if (active || failed) { std::fputs("workers317_invalid\n", stderr); return; }
        if (!batches) return;
        std::fprintf(stderr, "workers317_begin %d %llu %llu %llu %llu %llu %llu %llu %llu\n",
                     spin, batches, tickets, workers, callers, elapsed, wall, used, near);
        for (const auto& t : counts) t.print();
        std::fprintf(stderr, "workers317_end %llu\n", batches);
    }
};

inline bool enabled() {
    static const bool on = [] {
        const auto* v = std::getenv("DS4_TEST_WORKERS317");
        return v && !std::strcmp(v, "1");
    }();
    return on;
}
}  // namespace workers317
