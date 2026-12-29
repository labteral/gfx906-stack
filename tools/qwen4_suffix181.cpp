// CPU-only. Link the pinned Strata sources. The target stays outside the drafter.
#include "strata/spec/pack_bpe_codec.hpp"
#include "strata/spec/suffix_drafter.hpp"
#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace strata::spec;
using Ids = std::vector<int32_t>;

static void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

static Ids read_ids(PackBpeCodec& codec) {
    size_t n;
    check(bool(std::cin >> n) && n > 0 && n < 1000000, "input length");
    Ids ref(n), actual;
    for (auto& i : ref)
        check(bool(std::cin >> i) && i >= 0 && size_t(i) < codec.vocab_size(), "ordinary token");
    size_t bytes;
    check(bool(std::cin >> bytes) && bytes > 0 && bytes < 4000000 && std::cin.get() == '\n', "text length");
    std::string text, raw(bytes, '\0');
    check(bool(std::cin.read(raw.data(), bytes)), "raw text");
    check(codec.decode(ref.data(), n, text) && text == raw, "codec decode");
    check(codec.encode(text.data(), text.size(), actual) && actual == ref, "codec encode disagreement");
    return ref;
}

static void replay(PackBpeCodec& codec, const Ids& prompt, const Ids& ref, int width, bool v2, bool shadow) {
    SuffixDrafter::set_v2_default(v2);
    check(SuffixDrafter::v2_default() == v2, "unexpected STRATA_SUFFIX_V2");
#ifdef REUSE_182
    // Keep an independent index alive for every combination across requests.
    static std::unique_ptr<SuffixDrafter> instances[65][2][2];
    auto& owner = instances[width][v2][shadow];
    check(prompt.size() + ref.size() <= 32768, "reuse capacity");
    if (!owner) {
        owner = std::make_unique<SuffixDrafter>(3, 64, 32768);
        if (shadow) owner->set_shadow_codec(codec.shadow_codec());
    }
    auto& d = *owner;
#else
    SuffixDrafter d(3, 64, prompt.size() + ref.size() + 16);
    if (shadow) d.set_shadow_codec(codec.shadow_codec());
#endif
    d.reset();
    d.append(prompt.data(), prompt.size());
    d.set_prompt_len(prompt.size());
    int32_t buf[64];
    int rounds = 0, offered = 0, kept = 0, json = 0, diff = 0;
    for (size_t i = 0; i < ref.size();) {
        const int cap = std::min(width - 1, int(ref.size() - i - 1));
        const int n = d.propose(cap, buf);
        check(n >= 0 && n <= cap && d.size() == prompt.size() + i, "draft bounds");
        int a = 0;
        while (a < n && buf[a] == ref[i + a]) ++a;
        ++rounds;
        offered += n;
        kept += a;
        if (d.last_source() == 3) ++json;
        if (d.last_source() == 4) ++diff;
        d.observe(n, a);
        d.append(ref.data() + i, a + 1);
        i += a + 1;
    }
    check(size_t(kept + rounds) == ref.size() &&
          std::equal(ref.begin(), ref.end(), d.history().begin() + prompt.size(), d.history().end()), "commit");
    std::cout << ' ' << width << ' ' << v2 << ' ' << shadow << ' ' << ref.size() << ' '
              << rounds << ' ' << offered << ' ' << kept << ' ' << json << ' ' << diff << '\n';
}

int main(int argc, char** argv) try {
    check(argc == 3, "expected original and expanded tokenizer directories");
    PackBpeCodec original, codec;
    std::string err;
    check(!original.load(argv[1], err) && !original.ready() &&
          err.find("vocab.json not found") != std::string::npos, "expected missing standalone vocab");
    check(codec.load(argv[2], err) && codec.ready() && codec.preload_merges() &&
          codec.vocab_size() == 248044 && codec.ignore_merges(), "invalid derived codec");
    std::string label;
    while (std::cin >> label) {
        const Ids prompt = read_ids(codec), ref = read_ids(codec);
        for (int width : {4, 8, 16, 32, 64})
            for (bool v2 : {false, true})
                for (bool shadow : {false, true}) {
                    std::cout << label;
                    replay(codec, prompt, ref, width, v2, shadow);
                }
    }
    check(std::cin.eof(), "incomplete input");
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
