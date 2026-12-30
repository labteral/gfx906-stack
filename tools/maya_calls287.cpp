// Compare the real resident-copy path with the original rows. Synthetic banks only.
#include <array>
#include <memory>
#include <string_view>
#ifdef NDEBUG
#error "CPU call checks require assertions."
#endif
#define MAYA_REAL_IQ
#include "host254.inc"
} // namespace maya::ds4

#ifdef MAYA_EMULATE
// Only the IQ1_S path needs emulation. The linked ggml kernels handle Q8_K
// conversions and IQ2_XXS down, as in the original-weight fixture.
#define DS4_TEST_PLANES233 1
#include "emulated287.inc"
#endif

namespace maya::ds4::copied {
#ifdef MAYA_EMULATE
namespace gg {
using gguf::expert_type;
using gguf::iq_cpu_fmt;
using gguf::iq_cpu_quant;
using gguf::kMxCpuMaxN;
using ::gg::IqCpu;
using ::gg::Packed233;
using ::gg::iq_cpu_iq1s_rows;
using ::gg::ready233;
using ::gg::pack233;
using ::gg::iq_cpu_gate_up;
void iq_cpu_down(const IqCpu& f,const uint8_t* d,const void* const* hq,int nt,
                 float* const* out,int r0,int r1,const Packed233* copy) {
    if (f.td==16) gguf::iq_cpu_down(f,d,hq,nt,out,r0,r1);
    else ::gg::iq_cpu_down(f,d,hq,nt,out,r0,r1,copy);
}
}
#endif
constexpr int kPicks=8;
#include "weights254.inc"

struct Reader : Host {
    bool ln_one=false,one_auto=false;
    struct { bool gguf=false; } pk;
#define MAYA_USE_HIP 1
#include "path.inc"
#undef MAYA_USE_HIP
    bool cache123=true,store=false,copy_mode=true,ln_win=true,ln_zc=true,ln_land=true;
    std::vector<int> rank131{1},ln_dev{0};
    std::vector<Layer> L=std::vector<Layer>(40);
    static uint64_t ram_avail() { return 16ull<<30; }
    const uint8_t* weights[4][8][3]{};
    const uint8_t* mx_part_ptr(const Layer& l,int e,int r,int x) const {
        assert(l.il>=0 && l.il<4 && e>=0 && e<8 && l.ram[e]==e && !x);
        return weights[l.il][e][r];
    }
    int mx_n(int r) const { return r==2 ? g.dim : g.ff; }
    size_t mx_row_b(const Layer&,int r) const { return r==2 ? 9*down_size : 20*50; }
#include "entry287.inc"
#include "setup.inc"
#include "call.inc"

    void bind(auto& bank,int td,std::string_view arm) {
        for (size_t i=0;i<bank.size();++i) {
            Layer& layer=L[i];
            layer.il=int(i);
            layer.lay[2]=td;
            layer.ram.assign(384,-1);
            for (auto& en : bank[i]->ents) {
                layer.ram[en.e]=en.e;
                for (int r=0;r<3;++r) {
                    weights[i][en.e][r]=en.src[r];
                    // A non-null store pointer deliberately bypasses static copies.
                    if (arm!="store") en.src[r]=nullptr;
                }
            }
        }
        setup233();
        assert(bool(active233.load())==(arm!="stock"));
        int hits=0;
        for (size_t i=0;i<bank.size();++i) {
            const Layer& l=L[i];
#include "pick.inc"
            for (const auto& en : bank[i]->ents) {
                bool expected=arm=="all" || (arm=="first" && en.e==0);
                expected=expected && en.n==1;
                const auto* chosen=pick233(en,0);
                assert(bool(chosen)==expected);
                if (chosen) {
                    ++hits;
                    assert(chosen==(*owner233)[i*384+en.e].get());
                }
                for (int r=0;r<3;++r)
                    assert(ent_part(l,en,r,0)==bank[i]->data.matrices[en.e][r].data());
            }
        }
#if DS4_TEST_READ286 == 1
        constexpr int earlier=1;
#else
        constexpr int earlier=0;
#endif
#ifdef DS4_TEST_DUO290
        static_assert(earlier==1);
        std::fprintf(stderr,"copies287 policy=%s early=1 pair=%d picked=%d\n",arm.data(),DS4_TEST_DUO290,hits);
#else
        std::fprintf(stderr,"copies287 policy=%s early=%d picked=%d\n",arm.data(),earlier,hits);
#endif
    }
};

void emit(const float* p,size_t bytes) {
    assert(std::fwrite(p,1,bytes,stdout)==bytes);
}

#define MAYA_CALLS287 1
#include "maya_calls256.hpp"
} // namespace maya::ds4::copied

int main(int argc,char** argv) {
    assert(argc==8);
    return maya::ds4::copied::calls256(argv);
}
