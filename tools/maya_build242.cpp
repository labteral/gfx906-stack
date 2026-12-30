// Portable test of the actual encoder bodies. No CPU emulation or GPU access.
#include <array>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"
#ifndef MAYA_TRIT281
#define DS4_TEST_BUILD242 1
#endif
#include "encoder.inc"

using namespace planes232;
constexpr int blocks=46080;
struct Result {
    std::vector<Codes> codes;
#ifdef MAYA_TRIT281
    static constexpr size_t bytes=sizeof(Codes);
    explicit Result(int n): codes(n) {}
    void poison() { std::memset(codes.data(),0xa5,codes.size()*sizeof(Codes)); }
    void check(const Result& other) const {
        if (std::memcmp(codes.data(),other.codes.data(),codes.size()*sizeof(Codes))) std::abort();
    }
#else
    static constexpr size_t bytes=sizeof(Codes)+sizeof(Meta);
    std::vector<Meta> meta;
    explicit Result(int n): codes(n),meta(n) {}
    void poison() {
        std::memset(codes.data(),0xa5,codes.size()*sizeof(Codes));
        std::memset(meta.data(),0xa5,meta.size()*sizeof(Meta));
    }
    void check(const Result& other) const {
        if (std::memcmp(codes.data(),other.codes.data(),codes.size()*sizeof(Codes)) ||
            std::memcmp(meta.data(),other.meta.data(),meta.size()*sizeof(Meta))) std::abort();
    }
#endif
};

static void fill(std::vector<block_iq1_s>& data) {
    uint32_t s=137;
    auto random=[&](){s^=s<<13; s^=s>>17; s^=s<<5; return s;};
    for (size_t i=0;i<data.size();++i) {
        auto& x=data[i];
        x.d=uint16_t(random());
        for (int k=0;k<8;++k) {
            // Every table entry in every position, followed by mixed inputs.
            x.qh[k]=uint16_t((i<2048 ? (i+k) : random())<<12);
            for (int j=0;j<4;++j) {
                unsigned v=(i<2048 ? (i+37*(4*k+j)) : random())&2047;
                x.qs[k*4+j]=uint8_t(v);
                x.qh[k]|=uint16_t((v>>8)<<(3*j));
            }
        }
    }
}

template<bool fast>
[[gnu::noinline]] static void build(const block_iq1_s* data,int count,Result& dst) {
#ifdef MAYA_TRIT281
    const Grid282* table=fast ? &grid282() : nullptr;
#else
    const Grid242* table=fast ? &grid242() : nullptr;
#endif
    for (int r=0;r<count;++r) for (int i=0;i<blocks;++i) {
        const size_t j=r==2 ? 2*blocks+i : size_t(2*(i/20)+r)*20+i%20;
        const auto& x=data[r*blocks+i];
#ifdef MAYA_TRIT281
        if constexpr(fast) encode282(*table,x,dst.codes[j]);
        else {
            Meta scales;
            encode(x,dst.codes[j],scales);
        }
#else
        if constexpr(fast) encode242(*table,x,dst.codes[j],dst.meta[j]);
        else encode(x,dst.codes[j],dst.meta[j]);
#endif
    }
}

#ifdef MAYA_TRIT281
// Every ordered pair of 11-bit grid indices, 16 pairs per block. The
// two indices contribute both low and high quartets to the same columns.
static void check_pairs() {
    const auto& table=grid282();
    for (unsigned base=0;base<2048*2048;base+=16) {
        block_iq1_s x{};
        x.d=uint16_t(base>>4);
        for (int k=0;k<8;++k)
            x.qh[k]=uint16_t((((base>>4)+k)&15)<<12);
        for (int i=0;i<32;++i) {
            const unsigned v=((base+(i&15))>>(i<16 ? 0 : 11))&2047;
            x.qs[i]=uint8_t(v);
            x.qh[i/4]|=uint16_t((v>>8)<<(3*(i%4)));
        }
        Codes expected,actual;
        Meta scales;
        std::memset(&actual,0xa5,sizeof(actual));
        encode(x,expected,scales);
        encode282(table,x,actual);
        if (std::memcmp(&actual,&expected,sizeof(actual))) std::abort();
    }
}
#endif

int main(int argc,char** argv) {
    const bool timed=argc==2 && !std::strcmp(argv[1],"time");
    if (argc>1 && !timed) return 2;
#ifdef MAYA_TRIT281
    if (!timed) check_pairs();
#endif
    std::vector<block_iq1_s> data(3*blocks);
    fill(data);
    for (int count : {3,2}) {
        Result ref(count*blocks),tested(count*blocks);
        build<false>(data.data(),count,ref);
        tested.poison();
        build<true>(data.data(),count,tested);
        tested.check(ref);
        if (!timed) continue;
        // A shared destination keeps store alignment fixed. Untimed checks
        // read the complete result and make every conversion observable.
        for (int round=1;round<=9;++round) {
            for (int arm=0;arm<3;++arm) {
                tested.poison();
                const auto start=std::chrono::steady_clock::now();
                if (arm==1) build<true>(data.data(),count,tested);
                else build<false>(data.data(),count,tested);
                const auto stop=std::chrono::steady_clock::now();
                tested.check(ref);
                const auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(stop-start).count();
                std::printf("%zu,%d,%d,%d,%lld\n",Result::bytes,count,round,arm,(long long)ns);
            }
        }
    }
    return 0;
}
