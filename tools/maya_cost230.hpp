// Host-only observer. Only the service thread writes the per-model recorder.
// Reader completion times are read after the existing worker-pool wait.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <new>

namespace maya::ds4::cost230 {
using U = unsigned long long;
struct Row {
    U count{}, picks{}, cpu{}, transfer{}, overlap{}, span{}, cpu_last{}, transfer_last{};
};

struct Pending {
    unsigned seq{};
    int fmt{}, width{}, entries{}, slots{}, pulls{};
    bool warm{};
    double start{}, duration{};
};

struct Recorder {
    static constexpr int bins = 2*16*97*17*2;
    std::unique_ptr<Row[]> table;
    Pending pending{};
    U visits{}, empty{}, excluded{}, invalid{};
    bool enabled{};

    void start() {
        const char* setting = std::getenv("DS4_TEST_COST230");
        enabled = setting && setting[0]=='1' && !setting[1];
        if (!enabled) return;
        table.reset(new (std::nothrow) Row[bins]{});
        if (!table) ++invalid;
        std::fprintf(stderr,"cost230_begin 1\n");
    }

    static int index(int fmt, int width, int entries, int pulls, int reuse) {
        return ((((fmt-1)*16+width-1)*97+entries)*17+pulls)*2+reuse;
    }

    void commit(const Pending& q, bool mapped, double begin, double end) {
        if (!q.warm || !mapped) { ++excluded; return; }
        if (!q.entries && !q.pulls) { ++empty; return; }
        if ((q.entries && (!std::isfinite(q.start) || q.start<=0 || !std::isfinite(q.duration) ||
                           q.duration<=0 || q.duration>60000)) ||
            (q.pulls && (!std::isfinite(begin) || begin<=0 || !std::isfinite(end) ||
                         end<=begin || end-begin>60000))) {
            ++invalid;
            return;
        }
        // Both existing timers use the host steady clock, in milliseconds.
        const double origin = !q.entries ? begin : !q.pulls ? q.start : std::min(q.start,begin);
        if ((q.entries && q.start-origin>60000) || (q.pulls && begin-origin>60000)) {
            ++invalid;
            return;
        }
        auto ns = [](double ms) { return (U) std::llround(ms*1e6); };
        const U c0 = q.entries ? ns(q.start-origin) : 0;
        const U c1 = q.entries ? c0+ns(q.duration) : 0;
        const U t0 = q.pulls ? ns(begin-origin) : 0;
        const U t1 = q.pulls ? t0+ns(end-begin) : 0;
        if ((q.entries && c0==c1) || (q.pulls && t0==t1)) { ++invalid; return; }
        Row& r = table[index(q.fmt,q.width,q.entries,q.pulls,q.slots>q.entries)];
        ++r.count;
        r.picks += q.slots;
        r.cpu += c1-c0;
        r.transfer += t1-t0;
        r.span += std::max(c1,t1);
        U first_end = std::min(c1,t1), last_start = std::max(c0,t0);
        if (first_end>last_start) r.overlap += first_end-last_start;
        r.cpu_last += q.pulls && c1>t1;
        r.transfer_last += q.entries && t1>c1;
    }

    void record(const Pending& q) {
        if (!table) return;
        ++visits;
        if (pending.seq || !q.seq || q.fmt<1 || q.fmt>2 || q.width<1 || q.width>16 ||
            q.entries<0 || q.entries>96 || q.pulls<0 || q.pulls>16 || q.slots<q.entries ||
            q.slots>q.entries*std::min(q.width,8) || q.slots>6*q.width-q.pulls) {
            ++invalid;
            return;
        }
        if (q.pulls) pending = q;
        else commit(q,true,0,0);
    }

    void complete(unsigned seq, int n, int fmt, bool warm, bool failed, double begin, double end) {
        if (!pending.seq) return;  // calibration or a non-trunk layer
        const Pending q = pending;
        pending = {};
        if (seq!=q.seq || n!=q.pulls || fmt!=q.fmt || failed || !(end>begin)) {
            ++invalid;
            return;
        }
        commit(q,warm,begin,end);
    }

    void finish() const {
        if (!enabled) return;
        U rows = 0;
        if (table) for (int f=1; f<=2; ++f) for (int w=1; w<=16; ++w)
            for (int n=0; n<=96; ++n) for (int s=0; s<=16; ++s) for (int reuse=0; reuse<=1; ++reuse) {
                const auto& r = table[index(f,w,n,s,reuse)];
                if (!r.count) continue;
                ++rows;
                std::fprintf(stderr,"cost230_row %d %d %d %d %d %llu %llu %llu %llu %llu %llu %llu %llu\n",
                             f,w,n,s,reuse,r.count,r.picks,r.cpu,r.transfer,r.overlap,r.span,r.cpu_last,r.transfer_last);
            }
        // The last transfer may never reach the next normal wait. Do not drain it for diagnostics.
        std::fprintf(stderr,"cost230_end %llu %llu %llu %d %llu %llu\n",
                     visits,empty,excluded,int(pending.seq!=0),invalid,rows);
    }
};
}  // namespace maya::ds4::cost230
