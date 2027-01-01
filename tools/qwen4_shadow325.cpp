// Queued copies become visible only at the simulated stream synchronization.
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>
#ifdef NDEBUG
#error Keep the fault injection assertions enabled.
#endif

using Loan = std::vector<std::pair<int32_t,int32_t>>;
using cudaStream_t = int;
using cudaError_t = int;
constexpr int cudaSuccess=0, cudaMemcpyDeviceToDevice=3;

struct Host {
    struct ShadowSeg { int32_t lo, hi; uint8_t* mem; };
    struct Copy { uint8_t* to; const uint8_t* from; size_t bytes; };
    std::vector<ShadowSeg> sh_;
    std::vector<char> sh_done_;
    std::vector<int32_t> sh_id_, observed;
    std::vector<Copy> pending;
    uint8_t storage[64]{};
    uint8_t* base_=storage;
    const uint8_t* sh_base_=nullptr;
    bool sealed_=false, no_memory=false;
    int64_t slots_=5, sh_left_=-1;
    int issue=0, reject=0, syncs=0, partial=0;
    int64_t slot_end(int i) const {
        constexpr int offsets[]{0,4,12,16,24,36};
        return offsets[i];
    }
    void put(const Loan& loan) {
        for (auto [id,k] : loan)
            std::memset(base_+slot_end(k),id,slot_end(k+1)-slot_end(k));
    }
    bool matches(const Loan& loan) const {
        for (auto [id,k] : loan)
            for (int j=slot_end(k);j<slot_end(k+1);++j) if (base_[j]!=id) return false;
        return true;
    }
    static int cudaFree(void* p) { std::free(p); return 0; }
    int cudaMalloc(void** p, size_t n) {
        if (no_memory) return 1;
        *p=std::malloc(n);
        assert(*p);
        std::memset(*p,0xa5,n);
        return 0;
    }
    static int cudaMemGetInfo(size_t* free, size_t* total) {
        *free=*total=size_t(1)<<30;
        return 0;
    }
    static int cudaGetLastError() { return 0; }
    static const char* cudaGetErrorString(int e) { return e==1 ? "submission" : "completion"; }
    int cudaMemcpyAsync(uint8_t* dst,const uint8_t* src,size_t n,int kind,cudaStream_t stream) {
        assert(kind==3 && !stream && n);
        if (++issue==reject) return 1;
        pending.push_back({dst,src,n});
        return 0;
    }
    int cudaStreamSynchronize(cudaStream_t stream) {
        assert(!stream && !pending.empty());
        observed=sh_id_;
        ++syncs;
        int index=0;
        for (auto c : pending) {
            if (++index==partial) {
                std::memcpy(c.to,c.from,c.bytes/2);
                pending.clear();
                return 2;
            }
            std::memcpy(c.to,c.from,c.bytes);
        }
        pending.clear();
        return 0;
    }
};

struct Base : Host {
#include "base.inc"
    ~Base() { shadow_drop(); }
};
struct Trial : Host {
#include "trial.inc"
    ~Trial() { shadow_drop(); }
};

int main() {
    const Loan old{{10,2},{11,3},{12,4}}, fresh{{30,2},{31,3},{32,4}};
    std::string err;
#if defined(STRATA_HIP_GFX906)
    for (int at=1;at<=3;++at) {
        Base b;
        b.put(old);
        b.shadow_capture(old,2);
        b.put(fresh);
        b.partial=at;
        b.shadow_capture(fresh,2);
        assert(b.observed[at+1]==fresh[at-1].first);
        b.partial=0;
        std::memset(b.storage,0,sizeof b.storage);
        b.shadow_restore(fresh,2);
        assert(b.sh_done_[at+1] && !b.cudaStreamSynchronize(0) && !b.matches(fresh));
    }
    for (int at=1;at<=3;++at) for (bool rejected : {true,false}) {
        Trial t;
        t.put(old);
        assert(t.shadow_capture(old,2,err));
        auto prior=t.sh_id_;
        t.put(fresh);
        if (rejected) t.reject=t.issue+at;
        else t.partial=at;
        assert(!t.shadow_capture(fresh,2,err));
        assert(err==std::string("ExpertCache::shadow_capture: ")+(rejected ? "submission" : "completion"));
        assert(t.pending.empty() && t.syncs==(rejected && at==1 ? 1 : 2));
        if (t.syncs==2) assert(t.observed==prior);
        assert(t.sh_done_.empty() && t.sh_id_==std::vector<int32_t>(5,-1));
        t.partial=t.reject=0;
        for (const auto* loan : {&old,&fresh}) {
            t.shadow_restore(*loan,2);
            assert(t.pending.empty() && t.sh_done_==std::vector<char>(5,0));
        }
        t.put(fresh);
        assert(t.shadow_capture(fresh,2,err));
        std::memset(t.storage,0,sizeof t.storage);
        t.shadow_restore(fresh,2);
        assert(!t.cudaStreamSynchronize(0) && t.matches(fresh));
    }
    // The first allocation can fail after reserving a whole segment.
    // Retry must populate every slot before that segment can be restored.
    for (bool rejected : {true,false}) {
        Trial t;
        t.put(old);
        if (rejected) t.reject=1;
        else t.partial=1;
        assert(!t.shadow_capture(old,2,err));
        assert(t.sh_.size()==1 && t.sh_id_==std::vector<int32_t>(5,-1) && t.pending.empty());
        t.shadow_restore(old,2);
        assert(t.pending.empty());
        t.reject=t.partial=0;
        assert(t.shadow_capture(old,2,err));
        std::memset(t.storage,0,sizeof t.storage);
        t.shadow_restore(old,2);
        assert(!t.cudaStreamSynchronize(0) && t.matches(old));
    }
    // Two segments and an unborrowed hole. A later unchanged loan needs
    // neither a copy nor a stream wait.
    Trial t;
    t.put(old);
    assert(t.shadow_capture(old,2,err));
    const Loan extended{{22,0},{35,2},{12,4}};
    t.put(extended);
    assert(t.shadow_capture(extended,0,err) && t.sh_.size()==2);
    assert(t.sh_id_==std::vector<int32_t>({22,-1,35,11,12}));
    assert(t.shadow_capture(extended,0,err) && t.issue==3 && t.syncs==2);
    std::memset(t.storage,0,sizeof t.storage);
    t.shadow_restore(extended,0);
    assert(!t.cudaStreamSynchronize(0) && t.matches(extended));
    Trial empty;
    empty.no_memory=true;
    assert(empty.shadow_capture(old,2,err) && empty.sh_.empty() && !empty.syncs);
    std::puts("PASS  shadow325 reproduced 3 stale restores, rejected 8 errors, checked retry and two segments");
#else
    Trial t;
    t.put(fresh);
    assert(t.shadow_capture(old,2,err) && !t.issue && !t.syncs && t.matches(fresh));
    std::puts("PASS  shadow325 disabled path");
#endif
}
