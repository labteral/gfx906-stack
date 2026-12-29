// Simulate the end of mat_bf16 on the CPU. Use the original #140 conversion
// on a full synthetic staging buffer. Device allocation and copy are spies.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>
#include "types.inc"

static void check(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "fixture failed at %s\n", message);
        std::exit(1);
    }
}
constexpr size_t bytes = 34406400;
static std::vector<uint8_t> w(bytes);
static int checks;
using cudaError_t = int;
constexpr int cudaSuccess = 0, cudaMemcpyHostToDevice = 1;
static const char* cudaGetErrorString(int) { return "simulated copy failure"; }
static void cudaSetDevice(int) {}

struct Layer {
    int il = 0, nm = 1, k_exp = 6;
    bool mtp = false;
    x3::Mat wo_b, wq_b;
};

struct Probe {
    static constexpr int lbv = 256;  // Q6_K and the Q5_K negative control
    Geo g{};
    Pack pk;
    std::vector<Layer> L{40};
    std::vector<int> devs{0};
    struct { int id = 0; } d;
    int part = 0, np = 1, r0 = -1, rn = 0, lb = gg::iq::kQ6_K, rq = 13;
    bool req = false, is_q8 = false, fail_alloc = false, fail_copy = false;
    int k, n, offset, copies = 0;
    bool cols, detached = false, wrong_dtype = false;
    int wrong_axis = -1;
    std::string pre, err;
    size_t* acct = nullptr;
    x3::Mat* dest;
    alignas(64) uint8_t address[64]{};

    Probe(int il, bool query) : k(query ? 1280 : 8192), n(query ? 32768 : 5120),
                                offset(il & 1 ? 2 : 0), cols(query) {
#ifdef TEST_ROW162
        offset = 0;
#endif
        pk.gguf = true;
        g.nl = 40; g.dim = 5120; g.heads = 64; g.hd = 512;
        g.q_lora = 1280; g.o_groups = 8; g.o_lora = 1024;
        g.ff = 2304; g.n_exp = 384; g.k_exp = 6;
        for (int i = 0; i < 40; ++i) L[i].il = i;
        pre = "layers." + std::to_string(il) + ".attn." + (query ? "wq_b" : "wo_b");
        dest = query ? &L[il].wq_b : &L[il].wo_b;
    }
    bool dalloc(auto&, uint8_t*& dp, size_t count, std::string&, size_t*) {
        check(count == w.size(), "allocation size");
        dp = address + offset;
        return !fail_alloc;
    }
    int cudaMemcpy(uint8_t* dp, const uint8_t* src, size_t count, int kind) {
        check(dp == address + offset && src == w.data() && count == w.size() &&
              kind == cudaMemcpyHostToDevice && ++copies == 1, "upload");
        return fail_copy;
    }
#include "upload.inc"
    using Upload = bool (Probe::*)(x3::Mat&, const Tensor&);
    void run(bool want, Upload upload = &Probe::trial) {
        ++checks;
        Tensor& tensor = pk.t[pre + ".weight"];
        tensor.dtype = wrong_dtype ? "Q5_K" : "Q6_K";
        tensor.shape = {n, k};
        if (wrong_axis >= 0) ++tensor.shape[wrong_axis];
        tensor.bytes = w.size();
        const Tensor other = tensor;
        // Check the first block and the start of the final unit.
        // 0x31 and 0x42 supply the low nibbles of the same packed byte.
#ifdef TEST_ROW162
        constexpr size_t step = 6720;
#else
        constexpr size_t step = 210;
#endif
        for (size_t p : {size_t(0), w.size() - step}) {
            w[p] = 0x31; w[p+16] = 0x42; w[p+208] = 0xa5;
        }
        bool ok = (this->*upload)(*dest, detached ? other : tensor);
        check(ok == !(fail_alloc || fail_copy) && copies == !fail_alloc, "failure path");
        for (size_t p : {size_t(0), w.size() - step})
            check(w[p] == (want && !fail_alloc ? ((offset+p)&2 ? 0xa5 : 0x21) : 0x31), "packed bytes");
        if (!ok) {
            check(!dest->raw && !dest->gg_type, "failed copy published");
            return;
        }
        check(dest->raw == address + offset && dest->k == k && dest->n == n, "matrix");
        check(dest->gg_type == (want ? gg::iq::kQ6Packed140 : req ? rq : lb), "layout tag");
        if (want) check(dest->fmt == gg::kFmtGG && dest->ld == (k/256)*210, "packed stride");
    }
};

static void negatives(bool q) {
    auto reject = [q](auto change) {
        Probe p(3, q);
        change(p);
        p.run(false);
    };
    for (const char* name : {"head", "embed", "blk.3", "layers.03", "layers.-1", "layers.40",
                             "layers.2", "mtp.3", "layers.3.attn.indexer"})
        reject([&](Probe& p) { p.pre = name + p.pre.substr(8); });
    reject([](Probe& p) { p.pre += ".weight"; });
    reject([](Probe& p) { p.pre += ".slice.0"; });
    reject([&](Probe& p) { p.pre = q ? "layers.3.attn.wo_b" : "layers.3.attn.wq_b"; });
    reject([&](Probe& p) { p.dest = q ? &p.L[3].wo_b : &p.L[3].wq_b; });
    reject([](Probe& p) { p.detached = true; });
    reject([](Probe& p) { p.wrong_dtype = true; });
    for (int axis : {0, 1}) reject([&](Probe& p) { p.wrong_axis = axis; });
    reject([](Probe& p) { p.L[3].il = 2; });
    reject([](Probe& p) { p.L[3].mtp = true; });
    reject([](Probe& p) { p.L[3].nm = 2; });
    reject([](Probe& p) { p.L[3].k_exp = 5; });
    reject([](Probe& p) { p.L.resize(39); });
    reject([](Probe& p) { p.pk.gguf = false; });
    reject([](Probe& p) { p.devs.push_back(1); });
    for (auto field : {&Geo::nl, &Geo::dim, &Geo::heads, &Geo::hd, &Geo::q_lora, &Geo::o_groups,
                       &Geo::o_lora, &Geo::ff, &Geo::n_exp, &Geo::k_exp})
        reject([&](Probe& p) { --(p.g.*field); });
    reject([](Probe& p) { p.np = 2; });
    reject([](Probe& p) { p.part = 1; });
    reject([](Probe& p) { p.r0 = 0; });
    reject([](Probe& p) { p.rn = 1; });
    reject([](Probe& p) { p.cols = !p.cols; });
    reject([](Probe& p) { p.req = true; });
    reject([](Probe& p) { p.is_q8 = true; });
    reject([](Probe& p) { p.lb = 13; });
    reject([](Probe& p) { p.lb = 13; p.wrong_dtype = true; });
    reject([](Probe& p) { p.offset = 1; });
#ifdef TEST_ROW162
    for (int i = 2; i < 64; ++i) reject([&](Probe& p) { p.offset = i; });
#endif
    // Keep byte counts consistent while varying each dimension in isolation.
    for (auto field : {&Probe::k, &Probe::n}) {
        Probe p(3, q);
        (p.*field) -= 256;
        w.resize(size_t(p.k / 256) * p.n * 210);
        p.run(false);
    }
    w.resize(bytes - 210);
    Probe(3,q).run(false);
    w.resize(bytes);
    for (auto f : {&Probe::off, &Probe::other, &Probe::mixed, &Probe::nonhip, &Probe::wave32})
        Probe(3,q).run(false, f);
    Probe alloc(3,q), copy(3,q);
    alloc.fail_alloc = copy.fail_copy = true;
    alloc.run(true);
    copy.run(true);
}

int main(int argc, char** argv) {
    check(argc == 2, "expected scope");
    std::string mode(argv[1]);
    for (bool q : {false,true}) {
        bool selected = mode == (q ? "wq_b" : "wo_b");
        for (int i = 0; i < 40; ++i) Probe(i,q).run(selected);
        if (selected) negatives(q);
    }
    std::printf("%d\n", checks);
}
