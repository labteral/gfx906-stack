// CPU fixture only. This file is never included by the engine build.
#pragma once
#include "maya_workers317.hpp"
#include <atomic>
#include <condition_variable>
#include <mutex>

namespace park320 {
using workers317::Time;
using workers317::Visit;
using workers317::width;
constexpr int reduced = 12;  // 11 pool workers and the caller
constexpr Time threshold = 1000000, horizon = workers317::horizon;
constexpr unsigned required = 3, trial = 4;
static_assert(width == 15 && horizon == 8000000);

// A delayed last finisher with at least one peer. A positive result cannot
// distinguish useful extra work from time lost to scheduling.
inline bool late(const Visit (&visits)[width]) {
    int last = -1;
    Time latest = 0, second = 0;
    for (int i = 0; i < width; ++i) {
        const auto& v = visits[i];
        if (!v.jobs) continue;
        if (!v.ok || v.jobs < 0 || !v.begin || v.begin > v.end || v.c0 > v.c1) return false;
        if (v.end > latest) {
            second = latest;
            latest = v.end;
            last = i;
        } else if (v.end > second) second = v.end;
    }
    return last > 0 && second && latest - second >= threshold && visits[last].gap() >= threshold;
}

// One owner, at batch boundaries. A long idle interval expires the evidence
// BEFORE the next allocation. Short probes always return to full capacity.
class Policy {
    Time previous = 0;
    unsigned streak = 0, left = 0;
    bool limited = false;

public:
    void reset() { previous = streak = left = 0; limited = false; }

    int before(Time start) {
        if (!previous || start < previous || start - previous > horizon) reset();
        limited = left != 0;
        if (limited) --left;
        return limited ? reduced : width;
    }

    void after(Time end, const Visit (&visits)[width]) {
        if (limited || !late(visits)) streak = 0;
        else if (++streak == required) {
            left = trial;
            streak = 0;
        }
        previous = end;
    }
};

// Only the test driver changes the limit, after all tickets have completed.
// Parked workers have a separate CV so a new batch does not wake them.
class Gate {
    std::atomic<bool> limited{false};
    std::mutex mutex;
    std::condition_variable resume, changed;
    int waiting = 0;

public:
    void set(bool value) {
        if (limited.load(std::memory_order_relaxed) == value) return;
        {
            std::lock_guard<std::mutex> lock(mutex);
            limited.store(value, std::memory_order_release);
        }
        if (!value) resume.notify_all();
    }

    bool enter(int index) {
        if (index < reduced - 1 || !limited.load(std::memory_order_acquire)) return true;
        std::unique_lock<std::mutex> lock(mutex);
        ++waiting;
        changed.notify_one();
        resume.wait(lock, [&] { return !limited.load(std::memory_order_acquire); });
        --waiting;
        changed.notify_one();
        return false;  // Re-read the generation instead of claiming a stale ticket.
    }

    // Test assertion only. The dispatcher never needs a worker acknowledgement.
    bool settled() {
        std::unique_lock<std::mutex> lock(mutex);
        return changed.wait_for(lock, std::chrono::seconds(10), [&] {
            return waiting == (limited.load() ? width - reduced : 0);
        });
    }
};
}  // namespace park320
