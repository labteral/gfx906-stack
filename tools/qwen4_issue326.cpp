// Native replay of the pinned host stager, issuer, waits and release logic.
// The device calls below inject return codes. No accelerator is involved.
#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#include "strata/prefill/copy_events.hpp"
#include "strata/prefill/routed_stream.hpp"
#ifdef NDEBUG
#error Keep the fault injection assertions enabled.
#endif

namespace strata::platform { void name_this_thread(const char*) {} }
namespace strata::aux_cpus { void pin_current_thread() {} void note_owned_thread() {} }
namespace strata::prefill {
namespace i8grp { constexpr size_t kGroupMax=16; }
namespace core {
struct OnDevice { explicit OnDevice(int) {} };
struct ExpertSource {
    bool copy_blobs(int32_t*, int32_t*, uint8_t**, size_t) { std::abort(); }
};
}

constexpr int slots = 4, count = 13, bytes = 16, MMQ_GROUP = 2;
enum class Fault { none, upload, buffer, sync, copied, release, reuse, wait, query };
enum class Kind { buffer, copied, used };
struct Event {
    Kind kind = Kind::buffer;
    std::atomic<int> records{0};
    int observed=0;
    Event* dependency=nullptr;
};
using cudaEvent_t = Event*;
using cudaError_t = int;
using cudaStream_t = int;
constexpr int cudaSuccess=0, cudaErrorNotReady=1, rejected=2, cudaMemcpyHostToDevice=3,
              cudaHostAllocDefault=0, cudaEventDisableTiming=2, cudaEventBlockingSync=4;
using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point) { return 0; }
bool force_pageable() { return false; }
bool stager_sleep() { return true; }
void cudaGetDevice(int* d) { *d=0; }
void cudaSetDevice(int) {}
void cudaGetLastError() {}
int cudaHostAlloc(void** p, size_t n, int) { *p = std::calloc(1,n); assert(*p); return 0; }
void cudaFreeHost(void* p) { std::free(p); }
int cudaEventCreateWithFlags(Event** e, int) { *e = new Event; return 0; }
void cudaEventDestroy(Event* e) { delete e; }
const char* cudaGetErrorString(int e) { assert(e==rejected); return "injected"; }

struct Calls {
    Fault fault;
    int at;
    std::atomic<int> visits{0};
    int uploads=0, drained=0, failed_waits=0, mismatches=0;
    int waits=0;
    bool drain_error=false;
    const uint8_t* source=nullptr;
    uint8_t held=0;
    bool hit(Fault f) { return fault==f && ++visits==at; }
};
Calls* calls;
int cudaMemcpyAsync(uint8_t* dst, const uint8_t* src, size_t n, int type, int) {
    assert(type==cudaMemcpyHostToDevice && n==bytes);
    ++calls->uploads;
    if (calls->hit(Fault::upload)) return rejected;
    calls->source=src;
    calls->held=*src;
    std::memcpy(dst,src,n);
    return cudaSuccess;
}
int cudaEventRecord(Event* e, int) {
    const Fault f=e->kind==Kind::used ? Fault::release : e->kind==Kind::copied ? Fault::copied : Fault::buffer;
    if (calls->hit(f)) return rejected;
    // A compute-stream release must cover the latest upload even when
    // the consumer skips the bytes and the next writer changes streams.
    if (e->dependency) assert(e->dependency->observed==e->dependency->records);
    ++e->records;
    return cudaSuccess;
}
int cudaEventSynchronize(Event* e) {
    assert(e->kind==Kind::buffer);
    return e->records && calls->hit(Fault::sync) ? rejected : cudaSuccess;
}
int cudaEventQuery(Event* e) {
    assert(e->kind==Kind::copied && e->records);
    if (calls->hit(Fault::query)) return rejected;
    if (!calls->failed_waits++) return cudaErrorNotReady;
    return cudaSuccess;
}
int cudaStreamWaitEvent(int stream, Event* e, int) {
    assert(e->records);
    if (calls->hit(e->kind==Kind::used ? Fault::reuse : Fault::wait)) return rejected;
    if (e->kind==Kind::copied) {
        assert(stream==5);
        ++calls->waits;
        e->observed=e->records.load();
    }
    return cudaSuccess;
}
int cudaStreamSynchronize(int stream) {
    assert(stream==5 && calls->drained==1);
    ++calls->drained;
    return cudaSuccess;
}

#include "stager.inc"

struct Geometry { int n_layers=1, n_expert=count; };
struct Model {
    Geometry* g;
    int device=0, n_copy=3, copy=1, copies[3]{1,2,3}, cs=5, ring=slots;
    bool expert_copy_failed=false;
    uint8_t copy_of[slots]{}, stage_dev[slots][bytes]{};
    bool stage_live[slots]{};
    int used_of[slots]{};
    Event events[2*slots];
    Event* copied[slots];
    Event* used[slots];
    void* pp=nullptr;
    std::unique_ptr<Stager> stager=std::make_unique<Stager>();
    explicit Model(Geometry* geom) : g(geom) {
        for (int i=0;i<slots;++i) {
            copied[i]=events+i;
            used[i]=events+i+slots;
            copied[i]->kind=Kind::copied;
            used[i]->kind=Kind::used;
            if (!std::getenv("STRATA_PREFILL_COPY_EVENT_EVERY")) used[i]->dependency=copied[i];
            used_of[i]=i;
        }
        assert(stager->init(bytes,2) && stager->kRing==2);
    }
    int sync_copy_streams() {
        assert(!calls->drained);
        // A missing host fence must not let finish() recycle the source
        // of a transfer that has already been accepted.
        if (calls->fault==Fault::buffer) assert(*calls->source==calls->held);
        ++calls->drained;
        return calls->drain_error ? rejected : cudaSuccess;
    }
};

bool replay(bool staged, bool skip, std::string& err, bool dropped=false) {
    Geometry g;
    std::array<std::array<uint8_t,bytes>,count> blobs;
    Model m(&g);
    struct Layout { size_t blob_bytes(int, int) const { return bytes; } } lay0;
    struct Stats { int experts_dma=0, experts_streamed=0; double ms_experts_host=0; } stats_;
    constexpr bool stream_all=true;
    struct StreamEntry { int32_t l,e; const uint8_t* blob; int job; };
    std::vector<StreamEntry> seq;
    std::vector<Stager::Job> jobs;
    std::array<int32_t,count> route{};
    for (int k=0;k<count;++k) {
        blobs[k].fill((uint8_t)(k+1));
        seq.push_back({0,k,blobs[k].data(),staged ? k : -1});
        if (staged) jobs.push_back({blobs[k].data(),bytes});
    }
    size_t issued=0;
    m.stager->start(std::move(jobs));
#if TRIAL
    try {
#else
    (void)err;
#endif
#include "issuer.inc"
        if (skip) {
            size_t k=0, consumed=0, kend=seq.size();
            const bool i8_defer=false, i8_l=false;
            int gg_nslots=0;
            auto flush=[](int) { std::abort(); };
#include "release.inc"
            release_to(count);
            assert(k==kend);
            assert(calls->waits==((ncs>1 && !dropped) ? count : 0));
        } else {
            for (size_t k=0;k<seq.size();++k) {
                const int sl=(int)(k%slots);
                wait_issued(k);
                wait_group_copied(&k,&sl,1);
                if (std::memcmp(m.stage_dev[sl],blobs[k].data(),bytes)) ++calls->mismatches;
#if TRIAL
                check_expert_copy(cudaEventRecord(m.used[sl],m.cs), "release event");
#else
                cudaEventRecord(m.used[sl],m.cs);
#endif
                give_back(k+1);
            }
        }
#include "join.inc"
        assert(given_upto==seq.size() && rs_dropped==(dropped ? count : 0));
        assert((threaded_issue ? a_issued.load() : issued)==seq.size());
        assert((threaded_issue ? iss_streamed : stats_.experts_streamed)==(dropped ? 0 : count));
        assert((threaded_issue ? iss_dma : stats_.experts_dma)==(staged || dropped ? 0 : count));
        return true;
#if TRIAL
    } catch (const ExpertCopyFailure& failure) {
        const bool ok=failure.report(m,err);
        assert(!ok && m.expert_copy_failed);
        std::string retry;
        auto restart=[&](std::string& err) {
#include "healthy.inc"
            return true;
        };
        assert(!restart(retry) && !retry.empty());
        return ok;
    }
#endif
}

#if TRIAL
// The last worker may see a fence error after all routed jobs were submitted.
// No wait() on the skipped job can surface it.
void late_failure() {
    Calls run{Fault::sync,1};
    calls=&run;
    Geometry g;
    std::array<uint8_t,bytes> data{};
    Model m(&g);
    std::string err;
    m.stager->start({{data.data(),bytes}});
    m.stager->wait(0);
    m.stager->issued_one(0,m.copy);
    m.stager->finish();
    auto lm_experts=[&](int,int) {
        m.stager->start({{data.data(),bytes}});
        m.stager->skip(0);
        while (!m.stager->ready[0].load(std::memory_order_acquire)) std::this_thread::yield();
        m.stager->finish();
        return true;
    };
    auto layer=[&](int l,int Sn) {
        {
#include "finish.inc"
        }
        return true;
    };
    try { layer(0,0); std::abort(); }
    catch (const ExpertCopyFailure& failure) {
        run.drain_error=true;
        assert(!failure.report(m,err) && run.drained==2 && m.expert_copy_failed);
        assert(err=="prefill: expert ring host buffer finish: injected (drain failed: injected)");
    }
}
#endif

int exercise(bool staged, bool skip, Fault fault, int at, const char* message) {
    Calls run{fault,at};
    calls=&run;
    std::string err;
    const bool ok=replay(staged,skip,err);
    if (fault!=Fault::none) assert(run.visits>=at);
    if (TRIAL && fault!=Fault::none) {
        assert(!ok && !run.mismatches && run.drained==2);
        assert(err==std::string("prefill: expert ring ")+message+": injected");
        if (fault==Fault::upload) assert(run.uploads==at);
        return 1;
    }
    assert(ok && err.empty() && run.drained==0 && run.uploads==count);
    assert(run.mismatches==(fault==Fault::upload ? 1 : 0));
    return fault!=Fault::none;
}
}  // namespace strata::prefill

int main(int argc, char** argv) {
    using namespace strata::prefill;
    assert(argc==2);
    const int rounds=std::atoi(argv[1]);
    assert(rounds>0);
    const bool routed=std::getenv("STRATA_PREFILL_ROUTED_STREAM")!=nullptr;
    const bool threaded=std::getenv("STRATA_PREFILL_ISSUER")==nullptr;
    int faults=0;
#if TRIAL
    late_failure();
    if (routed) {
        Calls run{Fault::none,0};
        calls=&run;
        std::string err;
        assert(replay(false,true,err,true) && !run.uploads && !run.waits);
    }
#endif
    for (int round=0;round<rounds;++round) for (bool staged : {false,true}) {
        exercise(staged,false,Fault::none,0,"");
        for (int at : {1,slots+1,count})
            faults+=exercise(staged,false,Fault::upload,at,"upload");
        if (!TRIAL) continue;
        exercise(staged,true,Fault::none,0,"");
        if (!std::getenv("STRATA_PREFILL_COPY_EVENT_EVERY"))
            faults+=exercise(staged,true,Fault::wait,1,"copy wait");
        for (int at : {1,2}) {
            faults+=exercise(staged,false,Fault::copied,at,"copy event");
            faults+=exercise(staged,false,Fault::wait,at,"copy wait");
            faults+=exercise(staged,false,Fault::reuse,at,"reuse wait");
            faults+=exercise(staged,false,Fault::release,at,"release event");
            if (staged) faults+=exercise(true,false,Fault::buffer,at,"host buffer fence");
        }
        if (staged) faults+=exercise(true,false,Fault::sync,1,"host buffer wait");
        if (threaded) faults+=exercise(staged,true,Fault::upload,1,"upload");
        if (routed) faults+=exercise(staged,false,Fault::query,2,"routed copy query");
    }
    std::printf("PASS  %s %d faults, %d clean walks%s\n",TRIAL ? "rejected" : "reproduced",faults,
                rounds*(TRIAL ? 4 : 2), TRIAL ? ", late fence and failed drain" : "");
}
