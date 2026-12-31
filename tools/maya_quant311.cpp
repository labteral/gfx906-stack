// Compare Maya's Q8_K entry points on synthetic data. No model or HIP dependency.
#include "ds4_iq_cpu.cpp"
#include <cassert>
#include <chrono>
#include <array>
#include <limits>

#ifdef NDEBUG
#error "quant311 requires assertions"
#endif
#if defined(IQ_X86) || (defined(__aarch64__) && defined(__ARM_NEON))
namespace {
using namespace maya::ds4::gguf;
using Quant = void(*)(int, const float*, int, void*);
constexpr int act = GGML_TYPE_Q8_K;
uint32_t state = 0x311421u;
uint32_t word() {
    state ^= state<<13;
    state ^= state>>17;
    state ^= state<<5;
    return state;
}
float sample() { return (int(word()>>8)-8388608)/8388608.f; }

void original(int type, const float* x, int k, void* dst) {
    kc::NativeFmt n;
    n.gu_act = type;
    n.n_embd = k;
    kc::native_quant_act(n,x,dst);
}

struct Coverage {
    int blocks=0, fast=0, ties=0, boundaries=0, fallback=0;
    void compare(const float* x, bool expected, int offset=0) {
        std::array<block_q8_K,3> left, right;
        std::memset(left.data(), 91, sizeof(left));
        right = left;
        auto& dst = right[1];
        const bool ok = quant311::block(x,dst);
        assert(ok==expected);
        if (!ok) {
            assert(!std::memcmp(left.data(),right.data(),sizeof(left)));
            ++fallback;
            return;
        }
        original(act,x,256,&left[1]);
        if (std::memcmp(left.data(),right.data(),sizeof(left))) {
            for (size_t j=0;j<sizeof(dst);++j) {
                if (reinterpret_cast<uint8_t*>(&dst)[j]!=reinterpret_cast<uint8_t*>(&left[1])[j]) {
                    std::fprintf(stderr,"first difference at block %d offset %d byte %zu\n",fast,offset,j);
                    break;
                }
            }
            std::abort();
        }
        for (int i=0;i<16;++i) {
            int sum=0;
            for (int j=0;j<16;++j) sum+=dst.qs[16*i+j];
            assert(sum==dst.bsums[i]);
        }
        ++fast;
    }

    void run() {
        alignas(32) float storage[256+8]{};
        for (int i=0;i<8192;++i) {
            const int bias = i%8;
            auto* x = storage+bias;
            for (int j=0;j<256;++j)
                x[j] = std::ldexp(sample(), i%229-114);
            compare(x,true,bias);
        }
        // Every possible first maximum and every opposite-sign tie order.
        for (int sign : {-1,1}) {
            for (int i=0;i<256;++i) {
                auto* x = storage+(i%8);
                std::fill_n(x,256,0.25f);
                x[i] = float(sign);
                compare(x,true,i);
                for (int j=i+1;j<256;++j) {
                    x[j] = float(-sign);
                    compare(x,true,i);
                    ++ties;
                    x[j] = 0.25f;
                }
            }
        }
        // Both sides of every rounding midpoint, at unit and non-unit scale.
        for (int j=0;j<512;++j) {
            const float peak = j<2 ? 127.f : 1.f+std::fabs(sample());
            const float scale = (j%2 ? -127.f : 127.f)/peak;
            for (int offset=-1;offset<=1;++offset) {
                storage[0] = j%2 ? peak : -peak;
                for (int i=1;i<=254;++i) {
                    float q = (float(i)-127.5f)/scale;
                    storage[i] = offset ? std::nextafter(q,offset>0 ? INFINITY : -INFINITY) : q;
                }
                storage[255] = -0.f;
                compare(storage,true,offset);
                boundaries+=254;
            }
        }
        for (float v : {0.f,-0.f,0x1p-120f,-0x1p-120f,0x1p120f,-0x1p120f,INFINITY,-INFINITY,NAN,-NAN}) {
            for (int pos=0;pos<256;++pos) {
                std::fill_n(storage,256,0.f);
                storage[pos]=v;
                compare(storage,false);
            }
        }
        for (float v : {0x1p-119f,-0x1p-119f,0x1p119f,-0x1p119f}) {
            std::fill_n(storage,256,v);
            compare(storage,true);
        }
        rows();
        assert(!std::fesetround(FE_DOWNWARD));
        assert(!quant311::enabled());
        Coverage{}.rows();
        assert(!std::fesetround(FE_TONEAREST) && quant311::enabled());
#if defined(IQ_X86)
        const unsigned saved = _mm_getcsr();
        _MM_SET_ROUNDING_MODE(_MM_ROUND_TOWARD_ZERO);
        assert(!quant311::enabled());
        _mm_setcsr(saved);
        assert(quant311::enabled());
#endif
        std::fprintf(stderr,"PASS  fast=%d ties=%d boundaries=%d fallbacks=%d row_blocks=%d\n",
                     fast,ties,boundaries,fallback,blocks);
    }

    void rows() {
        for (int nb=1;nb<=21;++nb) {
            std::vector<float> x(nb*256);
            std::vector<block_q8_K> left(nb+2),right(nb+2);
            for (int i=0;i<nb*256;++i) x[i]=(i/256)%3==1 ? 0.f : sample();
            if (nb>3) x[512]=0x1p120f;
            if (nb>4) std::fill_n(x.data()+768,256,0x1p-120f);
            const auto prior=x;
            std::memset(left.data(),123,left.size()*sizeof(block_q8_K));
            right=left;
            original(act,x.data(),nb*256,left.data()+1);
            iq_cpu_quant(act,x.data(),nb*256,right.data()+1);
            assert(prior==x);
            assert(!std::memcmp(left.data(),right.data(),left.size()*sizeof(block_q8_K)));
            // Q8_0 occupies less space per 256 inputs. Check the untouched tail as well.
            std::fill_n(x.data(),nb*256,0.125f);
            original(GGML_TYPE_Q8_0,x.data(),nb*256,left.data()+1);
            iq_cpu_quant(GGML_TYPE_Q8_0,x.data(),nb*256,right.data()+1);
            assert(!std::memcmp(left.data(),right.data(),left.size()*sizeof(block_q8_K)));
            blocks+=nb;
        }
    }
};

using Clock = std::chrono::steady_clock;
void measure(int nb) {
    constexpr int rows=64;
    const int passes=960/nb;
    std::vector<float> data(rows*nb*256);
    for (auto& f:data) f=sample();
    auto input=data;
    std::vector<block_q8_K> a(rows*nb),b(rows*nb);
    auto run = [&](bool trial) {
        Quant volatile use=trial ? iq_cpu_quant : original;
        auto* out=(trial ? b : a).data();
        const auto start=Clock::now();
        for (int pass=0;pass<passes;++pass)
            for (int j=0;j<rows;++j)
                use(act,data.data()+j*nb*256,nb*256,out+j*nb);
        return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
    };
    for (int round=-2;round<16;++round) {
        for (int i=0;i<2;++i) {
            const int arm=i^(round&1);
            const auto elapsed=run(arm);
            if (round>=0)
                std::printf("%d,%d,%d,%s,%d,%lld\n",nb,round,i,arm?"quant311":"base",
                            rows*passes,static_cast<long long>(elapsed));
        }
        assert(data==input && !std::memcmp(a.data(),b.data(),a.size()*sizeof(block_q8_K)));
    }
}
}
#endif

int main(int argc,char** argv) {
#if defined(IQ_X86) || (defined(__aarch64__) && defined(__ARM_NEON))
    using namespace maya::ds4::gguf;
    if (argc!=2) return 2;
    if (!std::strcmp(argv[1],"off")) {
        if (quant311::enabled()) return 3;
        Coverage{}.rows();
        return 0;
    }
    if (!quant311::enabled()) return 77;
    Coverage{}.run();
    if (!std::strcmp(argv[1],"time")) {
        std::puts("blocks,round,order,arm,rows,elapsed_ns");
        for (int nb : {1,2,3,4,9,20}) measure(nb);
    } else if (std::strcmp(argv[1],"check")) return 2;
    return 0;
#else
    return 77;
#endif
}
