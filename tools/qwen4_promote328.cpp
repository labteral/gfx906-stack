// CPU replay of the actual adaptive planners, staging pool and completion handlers.
// Copy timing is explicit. No sleeping, worker threads, HIP headers or hardware.
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

using Clock = std::chrono::steady_clock;
constexpr int L = 40, E = 256, K = 8, N = L * E;
using Blob = std::array<uint32_t, 6>; // small, distinct payloads stand in for the three GGUF roles
constexpr size_t B = sizeof(Blob);
static Blob bytes(uint32_t key) { return {key, ~key, key+1, key+2, key+3, key+4}; }
#define REQUIRE(x) do { if (!(x)) throw std::runtime_error(std::string(#x) + " at " + std::to_string(__LINE__)); } while (0)
using cudaError_t = int;
using cudaStream_t = void*;
using cudaEvent_t = void*;
constexpr int cudaSuccess=0, cudaErrorNotReady=1, cudaHostAllocDefault=0, cudaEventDisableTiming=0;
constexpr int cudaMemcpyHostToDevice=1, cudaMemcpyDeviceToHost=2;
bool pinned;
enum Fault { ok, create, record, wait_event, query_event };
struct Fatal {};
struct Queue {
    Fault fault = ok;
    bool recorded = false;
    bool fail_drain = false;
    struct Read { void* dst; const void* src; };
    std::vector<Read> live;
    std::set<const void*> sources;
    std::set<void*> destinations;
    int overwritten = 0;
    void finish() {
        for (auto r : live) std::memcpy(r.dst, r.src, B);
        live.clear();
    }
} queue;
const char* cudaGetErrorString(int) { return "injected"; }
int cudaGetLastError() { return 0; }
int cudaHostAlloc(void** p, size_t n, int) { *p = new uint8_t[n]; return 0; }
int cudaEventCreateWithFlags(void** e, int) {
    if (queue.fault == create) return 2;
    *e = &queue;
    return 0;
}
int cudaEventRecord(void* e, void*) {
    if (!e || queue.fault == record) return 2;
    queue.recorded = true;
    return 0;
}
int cudaEventQuery(void* e) {
    if (queue.fault == query_event) return 2;
    return e && queue.recorded && !queue.live.empty() ? cudaErrorNotReady : 0;
}
int cudaEventSynchronize(void* e) {
    if (!e || queue.fault == wait_event) return 2;
    if (queue.recorded) queue.finish();
    return 0;
}
int cudaEventDestroy(void*) { return 0; }
int cudaStreamSynchronize(void*) {
    if (queue.fail_drain) return 2;
    queue.finish();
    return 0;
}
int cudaStreamQuery(void*) { return 0; }
int cudaLaunchHostFunc(void*, void(*)(void*), void*) { throw std::logic_error("unexpected overlap"); }
int cudaMemcpyAsync(void* dst, const void* src, size_t n, int kind, void*) {
    REQUIRE(n == B && kind == cudaMemcpyHostToDevice && dst && src);
    REQUIRE(queue.destinations.insert(dst).second); // independent check of actual VRAM addresses
    queue.sources.insert(src);
    if (pinned) queue.live.push_back({dst, src});
    else std::memcpy(dst, src, n); // even an immediate snapshot is too late after a batched alias
    return 0;
}
bool available_memory_bytes(uint64_t&) { return false; }
namespace strata::core {
[[noreturn]] void exit_device_error(const char*, const char*) { throw Fatal{}; }
constexpr int32_t kNotResident = -1;
#include "dma.inc"
struct BlobPart {};
struct ExpertCache {
    std::vector<Blob> v = std::vector<Blob>(L*K);
    void* device_slot(int slot) { return v.at(slot).data(); }
    uint64_t slot_capacity(int) { return B; }
    template<class... T> bool fill_slot_parts(T...) { throw std::logic_error("not a Q4S pack"); }
};
struct OnDevice { explicit OnDevice(int) {} };
struct AdaptGate {
    struct Tick { std::atomic<int32_t>* counter; int32_t layer; };
    std::atomic<bool> active{false};
    std::atomic<int32_t> landed{-1}, peer_landed{-1};
    std::vector<int> has, peer_has;
    int last=-1, peer_last=-1;
    int32_t *hland=nullptr, *dvals=nullptr;
    Tick ticks[L]{};
};
}
namespace strata::kernels::cpu {
struct Layout {
    bool sk = false;
    size_t blob_bytes(int, int=0) const { return B; }
};
Layout expert_layout() { return {}; }
}
namespace nib { void guard_raw(int, const char*) {} }
#include "copy.inc"

struct Source {
    std::vector<int> role_ptr_{1}, direct_;
    uint8_t opened = 1;
    uint8_t* base_ = &opened;
    std::vector<const uint8_t*> override_;
    std::vector<uint64_t> layer_blob_bytes_ = std::vector<uint64_t>(L, B);
    int64_t n_layers_=L, n_expert_=E, blobs_=N, last_layer_=-1;
    bool stage_pin_said_=false, stage_pin_failed_said_=false, stage_grew_=false;
    bool io_pf_=false, io_sched_=false, gate_on_=false, tl_decode=false, complement_ready_=false, io_stats_=false;
    uint64_t stage_blob_=B, stage_seq_=0, epoch_=0;
    std::vector<void*> stage_ev_;
    std::vector<char> stage_ev_live_, stage_pf_;
    std::unordered_map<int64_t, size_t> stage_of_;
    std::unordered_map<const uint8_t*, size_t> stage_idx_;
    std::atomic<uint64_t> io_epoch_{0}, io_pf_used_{0}, io_pf_used_bytes_{0}, io_pf_unused_{0}, stage_fence_waits_{0};
    std::atomic<uint64_t> file_blob_bytes_{0}, file_us_{0}, file_read_bytes_{0}, io_crit_us_{0}, io_crit_n_{0};
    std::atomic<uint64_t> reads_{0}, file_reads_{0}, ram_reads_{0}, io_cached_{0}, io_uncached_{0};
    std::vector<Blob> stable;
    uint64_t cached_bytes(int,int,uint64_t&) { return 0; }
    void gate_capacity() {}
    void gate_tick() {}
    void io_window_tick() {}
    const uint8_t* io_blob(int,int) { return nullptr; }
    const uint8_t* resident_blob(size_t) { return nullptr; }
    const uint8_t* mapped_blob(int l,int e) { return reinterpret_cast<const uint8_t*>(&stable.at(l*E+e)); }
    bool copy_from_files(int l,int e,uint8_t* dst) {
        for (const auto& r : queue.live) if (r.src == dst) ++queue.overwritten;
        auto raw = bytes(l*E+e);
        std::memcpy(dst, raw.data(), B);
        return true;
    }
    void prefetch(int,int) {}
    void release(int,int) {}
    bool pinned(int,int) { return false; }
    int blob_parts(int,int,strata::core::BlobPart*) { return 0; }
#include "source.inc"
    ~Source() { stage_free_events(); }
};
void Source::StageBufFree::operator()(uint8_t* p) const noexcept { delete[] p; }

struct GpuStage {
    strata::core::ExpertCache cache;
    cudaStream_t adapt_stream=nullptr;
    cudaEvent_t adapt_ev=nullptr;
    int dev=0;
    bool adapt_live=false;
};
struct SwapHome { strata::core::ExpertCache* cache; void* stream; int dev; };
template<class... T> bool resident_stage_swaps(Source& src, T&&...) { REQUIRE(!src.complement_ready_); return true; }
bool pin_blobs_on() { return false; }
template<class... T> void pin_blobs(T&&...) {}
void unpin_blobs(std::vector<void*>&) {}
bool helper_holds(int,int) { return false; }
int stage_of(int) { return 0; }
struct Peer {
    bool valid() const { return false; }
    bool has(int,int) const { return false; }
    bool has_pending() const { return false; }
    bool owns(int,int) const { return false; }
    void apply_pending(bool) {}
    template<class... T> bool adapt(T&&...) { throw std::logic_error("unexpected remote"); }
};
struct Dispatch {
    std::vector<float> usage = std::vector<float>(N);
    int fetch_admit=0;
    bool evict_sync=false, res_dirty=false;
    std::vector<int> res_dirty_idx, in_flight, fetch_avail;
};
struct Options { int adapt_swaps=96, peer_adapt_swaps=-1; float adapt_min_gain=1.5f; };

struct Counts {
    int cases=0, aliases=0, overwrites=0, wrong=0, early=0, ignored=0, stopped=0;
    int lost_reads=0, stopped_reads=0, safe_reads=0;
    size_t peak=0, aged=0;
} counts;

// Ordinary reads already record a fence. Keep the original queued pointer live
// until a successful event, explicit stream drain or the end of the fixture.
void check_read(Fault fault, bool fail_drain=false, bool completed=false) {
    queue = Queue{};
    queue.fault=fault;
    queue.fail_drain=fail_drain;
    Source src;
    Blob target{};
    const uint8_t* first=src.blob(0,0);
    REQUIRE(first && pinned);
    REQUIRE(cudaMemcpyAsync(target.data(),first,B,cudaMemcpyHostToDevice,&queue)==0);
    const bool lost=fail_drain || fault==query_event || fault==wait_event;
    try {
        src.note_async_read(first,&queue);
        if (completed) queue.finish();
        for (int l=0; l<3; ++l) src.begin_layer(l,nullptr,0);
        REQUIRE(src.blob(2,200)==first);
        queue.finish();
        if (lost) {
            REQUIRE(!TRIAL && queue.overwritten==1 && target==bytes(2*E+200));
            ++counts.lost_reads;
        } else {
            REQUIRE(queue.overwritten==0 && target==bytes(0));
            REQUIRE(src.stage_fence_waits_.load()==(fault==ok && !completed ? 1u : 0u));
            ++counts.safe_reads;
        }
    } catch (Fatal&) {
        REQUIRE(lost && TRIAL && !queue.live.empty() && queue.overwritten==0);
        queue.finish();
        REQUIRE(target==bytes(0));
        ++counts.stopped_reads;
    }
}

// Probe the first and last bits in each word, including the final key of the model.
void check_keys() {
#if TRIAL
    Source src;
    struct Key { int layer, in; };
    std::vector<Key> keys;
    for (int i=0; i<N; ++i) if (i%64==0 || i%64==63) keys.push_back({i/E, i%E});
    src.reserve_adapt_sources(keys);
    REQUIRE(src.stage_adapt_.size()*sizeof(uint64_t)==1280);
    for (int i=0; i<N; ++i) REQUIRE(src.held_for_adapt(i)==(i%64==0 || i%64==63));
    REQUIRE(!src.held_for_adapt(size_t(-1)));
    src.commit_exchanges();
    REQUIRE(src.stage_adapt_.empty());
    src.role_ptr_.clear();
    src.reserve_adapt_sources(keys);
    REQUIRE(src.stage_adapt_.empty());
    src.direct_.push_back(1);
    src.reserve_adapt_sources(keys);
    REQUIRE(src.held_for_adapt(0) && src.held_for_adapt(N-1));
    src.stage_free_events();
    REQUIRE(src.stage_adapt_.empty());
#endif
}

// Each layer can offer up to eight cold resident victims and eight repeatedly routed misses.
// The host queue deliberately delays pinned reads until the completion event.
void run(bool serve, int count, bool age=false, bool mapped=false, Fault fault=ok) {
    ++counts.cases;
    queue = Queue{};
    queue.fault = fault;
    Source src;
    auto* srcp = &src;
    if (mapped) {
        src.role_ptr_.clear();
        for (int i=0; i<N; ++i) src.stable.push_back(bytes(i));
    }
    const struct { int64_t n_layers=L, n_expert=E; } g;
    struct { Dispatch d; } drive;
    Options o;
    o.adapt_swaps=count;
    std::vector<int32_t> host_res(N,-1);
    for (int i=0; i<count; ++i) {
        const int base = (i / K) * E + i % K;
        host_res[base] = i;
        drive.d.usage[base+K] = 4;
        // Include both hits on the incoming key and reads that need a new buffer.
        if (!mapped) REQUIRE(src.blob(base/E, base%E + (i%2 ? K : 0)));
    }
    for (int l=37; l<40; ++l) src.begin_layer(l,nullptr,0);
    strata::core::ExpertCache xcache;
    cudaStream_t adapt_stream=&queue;
    bool aov=false, aflipped=false, multi_gpu=false;
    Peer peer, *remote_opt=nullptr;
    std::vector<uint8_t> pinned_pair;
    std::vector<std::unique_ptr<GpuStage>> stages;
    std::function<void()> adapt_fence;
    strata::core::AdaptGate agate;
    int64_t adapt_nswaps=0, swaps_total=0;
    double ms_adapt=0;
    int32_t* d_res=nullptr;
    auto res_put=[](void*) { return 0; };
    auto res_upload=[]() { return 0; };
    auto exercise = [&](auto& adapt, auto& apply, auto& pending) {
        REQUIRE(adapt(drive.d.usage));
        REQUIRE(int(pending.size())==count && int(queue.destinations.size())==count);
        const auto first = pending;
        for (auto [key,slot] : first) {
            REQUIRE(host_res.at(key)<0);
            REQUIRE(slot>=0 && slot<count);
        }
        REQUIRE(std::count(host_res.begin(),host_res.end(),-1)==N);
        REQUIRE(adapt(drive.d.usage) && pending==first); // blocked while pending
        if (fault == query_event) {
            apply(false);
            REQUIRE(!TRIAL && pending==first && !queue.live.empty() && host_res[K]<0);
            ++counts.ignored;
            queue.finish();
            return;
        }
        if (fault != ok) {
            apply(true);
            REQUIRE(!TRIAL && !queue.live.empty() && pending.empty() && host_res.at(K)==0);
            // The one live victim is immediately eligible in the next adaptive round.
            drive.d.usage[K]=2.8f;
            drive.d.usage[K+1]=8;
            queue.destinations.clear();
            REQUIRE(adapt(drive.d.usage));
            REQUIRE(queue.live.size()==2 && queue.live[0].dst==queue.live[1].dst);
            ++counts.early;
            queue.finish();
            return;
        }
        if (pinned) {
            apply(false);
            REQUIRE(pending==first && !queue.live.empty());
        }
        if (age) {
            REQUIRE(pinned && !mapped);
            for (int l=0; l<3; ++l) src.begin_layer(l,nullptr,0);
            REQUIRE(src.blob(2, 200)); // new disk miss after three layer changes
            counts.aged=src.stage_buf_.size();
        }
        counts.peak=std::max(counts.peak,src.stage_buf_.size());
        const int expected_buffers = mapped ? 0 : (TRIAL ? count + int(age) : std::min(count,256));
        REQUIRE(src.stage_buf_.size()==size_t(expected_buffers));
#if TRIAL
        for (auto entry : pending) REQUIRE(src.held_for_adapt(entry.first)==!mapped);
#endif
        const int aliases=count-int(queue.sources.size());
        const int overlap=queue.overwritten;
        apply(true);
        REQUIRE(pending.empty() && queue.live.empty());
#if TRIAL
        REQUIRE(src.stage_adapt_.empty());
#endif
        int wrong=0;
        for (auto [key,slot] : first) {
            REQUIRE(host_res.at(key)==slot);
            wrong += xcache.v.at(slot)!=bytes(key);
        }
        const int recycled=(!TRIAL && !mapped) ? std::max(0,count-256) : 0;
        const int aged=(!TRIAL && age) ? 1 : 0;
        REQUIRE(aliases==recycled);
        REQUIRE(overlap==(pinned && !strata::core::dma_batch_mode() ? recycled : 0)+aged);
        REQUIRE(wrong==((pinned || strata::core::dma_batch_mode()) ? recycled : 0)+aged);
        counts.aliases+=aliases;
        counts.overwrites+=overlap;
        counts.wrong+=wrong;
        if (!mapped) {
            const auto used=src.stage_buf_.size();
            for (int l=4; l<7; ++l) src.begin_layer(l,nullptr,0);
            // Every reservation must become reusable, even the held first slot.
            for (size_t j=0; j<used; ++j) REQUIRE(src.blob(39-j/128, 64+j%128));
            REQUIRE(src.stage_buf_.size()==used);
        }
    };
    try {
#include "driver.inc"
    } catch (Fatal&) {
        REQUIRE(TRIAL && fault!=ok && host_res[K]<0);
        ++counts.stopped;
        queue.finish();
    }
}

int main() {
    try {
        pinned=std::atoi(std::getenv("STRATA_STAGE_PIN"))!=0;
        check_keys();
        if (pinned) {
            check_read(ok);
            check_read(ok,false,true);
            for (Fault f : {create,record}) {
                check_read(f);
                check_read(f,true);
            }
            check_read(query_event);
            check_read(wait_event);
            REQUIRE(counts.safe_reads==4);
            REQUIRE(counts.lost_reads==(TRIAL ? 0 : 4));
            REQUIRE(counts.stopped_reads==(TRIAL ? 4 : 0));
        }
        for (bool serve : {false,true}) {
            for (int n : {96, 192, 256, 257, 320}) run(serve,n);
            run(serve,320,false,true); // stable mapping control
            if (pinned) {
                run(serve,96,true);
                for (Fault f : {create,record,wait_event,query_event}) run(serve,1,false,false,f);
            }
        }
        REQUIRE(counts.early==(!TRIAL && pinned ? 6 : 0));
        REQUIRE(counts.ignored==(!TRIAL && pinned ? 2 : 0));
        REQUIRE(counts.stopped==(TRIAL && pinned ? 8 : 0));
        REQUIRE(counts.peak==(TRIAL ? 320 : 256));
        REQUIRE(counts.aged==(pinned ? (TRIAL ? 97 : 96) : 0));
#ifdef STRATA_HAVE_Q4S
        constexpr int q4s=1;
#else
        constexpr int q4s=0;
#endif
        std::printf("PASS  %s q4s_build=%d pin=%d batch=%d rounds=%d reused_addresses=%d writes_during_dma=%d "
                    "wrong_slots=%d duplicate_vram_on_fault=%d ignored_queries=%d rejected_faults=%d "
                    "peak=%zu aged=%zu lost_reads=%d stopped_reads=%d safe_reads=%d\n",
                    TRIAL ? "trial" : "base ", q4s, int(pinned), strata::core::dma_batch_mode(), counts.cases,
                    counts.aliases, counts.overwrites, counts.wrong, counts.early, counts.ignored, counts.stopped,
                    counts.peak, counts.aged, counts.lost_reads, counts.stopped_reads, counts.safe_reads);
    } catch (const std::exception& e) {
        std::fprintf(stderr,"FAIL %s\n", e.what());
        return 1;
    }
}
