// CPU-only experiment. Drive the policy with a deterministic clock and
// apply it to a persistent instance of the pinned Maya worker pool.
#define DS4_TEST_WORKERS317 1
#include "maya_park320.hpp"
#include "fixture320.inc"
#include <cassert>

namespace {
using namespace park320;
using maya::ds4::Pool;
constexpr Time duration = 3 * threshold;

void record(Policy& p, Time start, bool delayed) {
    Visit v[width]{};
    v[1] = {start, start + duration, 0, duration - (delayed ? threshold : 0), 1, true};
    v[2] = {start, start + duration - threshold, 0, duration - threshold, 1, true};
    p.after(start + duration, v);
}

void boundaries() {
    Visit v[width]{};
    assert(!late(v));
    v[1] = {7, 7+duration, 0, duration-threshold, 1, true};
    assert(!late(v));  // Only one participant.
    v[2] = {7, 7+duration-threshold, 0, duration-threshold, 1, true};
    assert(late(v));
    ++v[2].end;
    assert(!late(v));  // One ns too little margin.
    --v[2].end;
    ++v[1].c1;
    assert(!late(v));  // One ns too little time off CPU.
    --v[1].c1;
    v[2].ok = false;
    assert(!late(v));
    v[2].ok = true;
    std::swap(v[0], v[1]);
    assert(!late(v));  // Service thread finished last.
    std::swap(v[0], v[1]);
    v[2].end = v[1].end;
    assert(!late(v));  // A tie cannot contribute a tail.
}

// All 10-bit delay sequences, each without interruption and with an
// interruption before every possible batch. Use a simple reference timeline.
void replay() {
    int paths = 0, drops = 0;
    for (unsigned bits = 0; bits < 1024; ++bits) {
        for (int stop = -1; stop < 10; ++stop) {
            Policy p;
            Time t = 1;
            int first = 0, resume = 0;
            for (int step = 0; step < 10; ++step) {
                if (step == stop) {
                    ++t;  // horizon + 1 ns
                    if (step < resume) ++drops;
                    resume = first = step;
                }
                const int n = p.before(t);
                assert(n == (step < resume ? reduced : width));
                record(p, t, (bits >> step) & 1);
                if (step >= first+2 && ((bits >> (step-2)) & 7) == 7) {
                    resume = first = step+5;
                }
                t += duration + horizon;
            }
            ++paths;
        }
    }
    assert(paths == 11264 && drops > 0);
    for (bool reset : {true, false}) {
        Policy p;
        Time t = 1;
        for (int i = 0; i < 3; ++i) {
            assert(p.before(t) == width);
            record(p, t, true);
            t += duration;
        }
        if (reset) p.reset();
        else --t;  // Clock regression.
        assert(p.before(t) == width);
    }
    std::printf("park320 replay paths=%d expired=%d\n", paths, drops);
}

// Require every eligible thread to take a ticket. Each waits for the others
// at its first ticket. A lost wakeup or a worker spinning instead of parking
// fails the bounded checks even if the remaining workers can drain a batch.
void rendezvous(Pool& pool, int n) {
    std::mutex m;
    std::condition_variable cv;
    int arrived = 0;
    pool.run(n, [&](int) {
        std::unique_lock<std::mutex> lock(m);
        if (++arrived == n) cv.notify_all();
        assert(cv.wait_for(lock, std::chrono::seconds(10), [&]{return arrived == n;}));
    });
    assert(arrived == n && pool.gate320.settled());
}

void stress() {
    Pool pool(width-1, {}, 0);
    for (int i = 0; i < 256; ++i) {
        const bool quiet = (i % 5 == 1 || i % 5 == 2);
        pool.gate320.set(quiet);
        if (i < 20) rendezvous(pool, quiet ? reduced : width);
        std::array<std::atomic<int>, 513> calls{};
        const int n = 1 + (i*97) % 513;
        auto work = [&](int j) {
            assert(j >= 0 && j < n);
            assert(calls[j].fetch_add(1, std::memory_order_relaxed) == 0);
        };
        if (i & 1) pool.run(n, work);
        else {
            const std::function<void(int)> f = work;
            pool.start(n, f);
            pool.help();
            pool.wait();
        }
        for (int j = 0; j < 513; ++j) assert(calls[j] == (j < n));
    }
    pool.gate320.set(true);
    rendezvous(pool, reduced);
    // Exercise destruction with all three waiting on their own CV.
}

void native_cases() {
    using namespace maya::ds4;
#ifdef MAYA_REAL_IQ
    gg::iq_cpu_iq1s_rows(true);
#endif
    Pool control(width-1), candidate(width-1);
    assert(control.size() == width && candidate.size() == width);
    int limited = 0, outputs = 0;
    for (int td : {19, 16}) {
        Test313 test(td);
        Policy p;
        Time start = 1;
        for (int i = 0; i < 16; ++i) {
            if (i == 5) start += horizon+1;  // Expire remaining budget before this call.
            const bool quiet = p.before(start) == reduced;
            assert(quiet == ((i == 3 || i == 4) || (i >= 8 && i < 12) || i == 15));
            candidate.gate320.set(quiet);
            const char* shapes[] = {"", "many", "multi", "last"};
            test.compare(control, candidate, false, i % 7 + 1, shapes[i%4]);
            assert(candidate.gate320.settled());
            assert(candidate.observed320((td == 19 ? 0 : 16) + i + 1, quiet));
            limited += quiet;
            record(p, start, true);
            start += duration + 1000;
        }
        assert(!test.saved && test.cases == 16);
        outputs += test.outputs;
        candidate.gate320.set(false);
        assert(candidate.gate320.settled());
    }
    assert(limited == 14 && outputs == 245760);
    std::printf("park320 matched=32 reduced=%d outputs=%d\n", limited, outputs);
}
}

int main() {
    boundaries();
    replay();
    stress();
    native_cases();
}
