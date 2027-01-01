// CPU-only replay of one rank131 layer. An accepted pull has already
// overwritten the victim by the time the host checks the new expert.
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#ifdef NDEBUG
#error Keep the landing checks enabled.
#endif

namespace pcie {
struct Pull { unsigned done = 0, bad[16]{}; };
}
using Word = unsigned long long;
struct Layer {
    int il = 5, nm = 1, dev = 0, rc_base = 20, rc_n = 1;
    int slot[4]{20,-1,21,-1}, rc_exp[2]{0,2}, rc_land[2]{1,3}, rc_lq[2]{15,0};
    unsigned rc_stamp[2]{2,3}, rc_lseq[2]{9,10};
    Word rc_pin[2]{}, vram_tab[4]{}, rh_tab[4]{};
    bool checked123 = false;
    static constexpr size_t blob = 64;
    struct { size_t trellis[3]{0,16,40}; } lay;
};

struct Host {
    static constexpr unsigned kRing = 8, now = 77;
    static constexpr int cudaSuccess = 0, cudaMemcpyDeviceToHost = 1;
    bool lent = false, check_swaps = false, cache123 = true, rc_prefill_warm = false;
    int recent_n = 384, rc_lands = 0, reads = 0, copies = 0, flushes = 0;
    bool read_error = false, copy_error = false, device_error = false, early = false;
    Layer layer;
    struct { int id = 4; } devs[1];
    pcie::Pull ln_pull[kRing];
    uint8_t bytes[2][Layer::blob]{};
    std::vector<std::vector<Word>> tick_upd{1};
    std::vector<int> vm;
    Host() {
        for (int i=0;i<2;++i) {
            std::memset(bytes[i],0x64+i,Layer::blob);
            layer.rc_pin[i]=reinterpret_cast<Word>(bytes[i]);
            layer.vram_tab[i*2]=layer.rh_tab[i*2]=layer.rc_pin[i];
            ln_pull[i+1].done=9+i;
        }
    }
    Layer& member(Layer& l, int m) { assert(m==0); return l; }
    bool rh_follows(Layer&, int) { return true; }
    void set_vm(Layer&, int e, int i) { assert(i==layer.rc_base+e/2); vm.push_back(e); }
    size_t mx_part_bytes(Layer&, int r) { return size_t(7+3*r); }
    bool read_mx_file(Layer& l, int e, uint8_t* dst) {
        ++reads;
        early |= l.slot[e]>=0 || l.rc_exp[e/2]>=0 || !vm.empty();
        std::memset(dst,0x64+e/2,l.blob);
        return !read_error;
    }
    int cudaSetDevice(int id) { assert(id==4); return int(device_error); }
    int cudaMemcpy(void* dst,const void* src,size_t size,int kind) {
        assert(size==Layer::blob && kind==cudaMemcpyDeviceToHost);
        ++copies;
        std::memcpy(dst,src,copy_error ? size/2 : size);
        return int(copy_error);
    }
    void tick_begin() { tick_upd[0].clear(); }
    void hr_tick(int) {}
    void swap_tick(int) {}
    void tick_flush() {
        ++flushes;
        const auto& u=tick_upd[0];
        assert(u.size()%2==0);
        for (size_t j=0;j<u.size();j+=2) *reinterpret_cast<Word*>(u[j])=u[j+1];
    }
    void outcome(bool accepted) {
        assert(flushes==1 && layer.rc_land[0]==-1 && layer.slot[0]==-1);
        assert(!layer.vram_tab[0] && !layer.rh_tab[0]);
        assert(layer.slot[1]==(accepted ? 20 : -1) && layer.rc_exp[0]==(accepted ? 1 : -1));
        assert(layer.rc_stamp[0]==(accepted ? now : 2));
        assert(layer.vram_tab[1]==(accepted ? layer.rc_pin[0] : 0));
        assert(layer.rh_tab[1]==layer.vram_tab[1]);
        assert(rc_lands==int(accepted) && vm==(accepted ? std::vector<int>{1} : std::vector<int>{}));
    }
};

struct Before : Host {
#include "base.inc"
};
struct After : Host {
#include "trial.inc"
};

static void inject(Host& h, int error) {
    if (error<3) h.bytes[0][h.layer.lay.trellis[error]+h.mx_part_bytes(h.layer,error)-1]^=1;
    h.read_error=error==3;
    h.copy_error=error==4;
    h.device_error=error==5;
}

int main() {
    for (bool audit : {false,true}) for (int error=0;error<6;++error) {
        Before base;
        After trial;
        for (Host* h : {static_cast<Host*>(&base),static_cast<Host*>(&trial)}) {
            h->check_swaps=audit;
            h->layer.checked123=audit;
            inject(*h,error);
        }
        base.cache_tick(1);
        assert(base.early);
        base.outcome(true);
        assert(!trial.cache_tick(1));
        assert(!trial.early && !trial.layer.checked123 && trial.reads==1);
        assert(trial.copies==int(error!=3 && error!=5));
        trial.outcome(false);
    }
    for (int mode=0;mode<5;++mode) {
        After h;
        h.check_swaps=mode==1;
        h.layer.checked123=mode==1 || mode==2;
        h.cache123=mode!=3;
        if (mode==4) h.bytes[0][15]^=1; // padding between matrices
        assert(h.cache_tick(1) && !h.early);
        assert(h.reads==int(mode!=2 && mode!=3) && h.reads==h.copies);
        h.outcome(true);
    }
    for (bool bad : {false,true}) {
        After h;
        if (bad) h.ln_pull[1].bad[15]=1;
        else --h.ln_pull[1].done;
        assert(h.cache_tick(1) && !h.reads && !h.layer.checked123);
        h.outcome(false);
    }
    Before mixed;
    mixed.layer.rc_n=2;
    inject(mixed,0);
    mixed.cache_tick(1);
    assert(mixed.reads==1 && mixed.rc_lands==2 && mixed.layer.checked123);
    assert(mixed.layer.vram_tab[1]==mixed.layer.rc_pin[0] && mixed.layer.vram_tab[3]==mixed.layer.rc_pin[1]);
    After two;
    two.layer.rc_n=2;
    inject(two,0);
    assert(!two.cache_tick(1) && two.reads==2 && !two.early);
    assert(two.layer.checked123 && two.layer.rc_exp[0]==-1 && two.layer.rc_exp[1]==3);
    assert(two.vm==std::vector<int>{3} && two.rc_lands==1 && two.flushes==1);
    assert(!two.layer.vram_tab[0] && !two.layer.vram_tab[1] && !two.layer.vram_tab[2]);
    assert(two.layer.vram_tab[3]==two.layer.rc_pin[1]);
    std::puts("PASS  landing324 12 failed checks withheld, 5 valid paths, 2 rejected pulls, mixed tick");
}
