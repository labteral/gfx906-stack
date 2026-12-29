// Included from the CPU replay only, after importing the actual Maya Lookup.
#include <cstring>

static int test_lookup186() {
    using RuleBook = maya::spec::Rewrite186;
    Ids prompt{0, 1, 128000, 900};
    for (int j = 0; j < 5; ++j) {
        for (int i = 0; i < 32; ++i) prompt.push_back(1000+j*32+i);
        prompt.push_back(7);
    }
    prompt.push_back(128001);
    Lookup d(3, 16, 1024);
    d.start(prompt);
    assert(!d.use186);
    d.arm186(129279, 1);
    assert(!d.use186);
    d.arm186(129280, 2);
    assert(!d.use186);
    d.arm186(129280, 1);
    const bool active = !std::strcmp(std::getenv("DS4_TEST_ANCHOR135"), "1")
                        && !std::strcmp(std::getenv("DS4_TEST_REWRITE186"), "1");
    assert(active == d.use186);
    // Inspect the next token without disclosing any later decisions.
    int changes = 0;
    for (size_t j = 4; j < prompt.size(); ++j) {
        int n = d.propose(1);
        assert(n == 0 || n == 1);
        if (d.edit186.at >= 0) {
            assert(active && d.edit186.at == 0 && n && d.buf[0] == 11 && prompt[j] == 7);
            ++changes;
        }
        d.sfx.append(prompt[j] == 7 ? 11 : prompt[j]);
    }
    assert(changes == (active ? 3 : 0));
    d.propose(1);
    assert(d.edit186.pos == -1 && d.edit186.rule_count == 0);
    d.start(prompt);
    assert(!d.use186 && !d.edit186.aligned && !d.edit186.changed && !d.edit186.learned);
    assert(RuleBook::ordinary(3) && RuleBook::ordinary(127999));
    for (int special : {-1, 0, 1, 2, 128000, 129279}) assert(!RuleBook::ordinary(special));

    RuleBook rules;
    rules.reset((1u<<27)+1);
    assert(rules.start == 0);
    rules.reset(prompt.size());
    rules.at = 2;
    rules.note(2, 2, false);
    rules.note(5, 3, true);
    rules.note(5, 6, false);
    rules.note(5, -1, false);
    assert(!rules.used);
    for (int k : {1, 2, 3}) rules.note(5, k, false);
    assert(rules.used == 3 && rules.hit == 1 && rules.miss == 1);
    for (int i = 0; i < 20; ++i) {
        rules.pos = 4+i;
        rules.learn(prompt, 1, 2, 0);
    }
    assert(rules.rule_count == RuleBook::limit);
    rules.reset(prompt.size());
    // An ordinary token differs after two identical substitutions. Do not retain it.
    rules.pos = 4;
    rules.learn(prompt, 1, 5, 1);
    rules.learn(prompt, 1, 5, 1);
    assert(rules.rules[0].hits == 2);
    rules.learn(prompt, 1, 6, 1);
    assert(rules.rules[0].hits == 1);
    rules.matched(prompt);
    assert(!rules.rules[0].hits);

    // Probe the end of short histories and every possible cap, including no draft.
    uint32_t state = 123;
    auto random = [&] { return state = 1664525u*state + 1013904223u; };
    for (int trial = 0; trial < 1024; ++trial) {
        Ids h(prompt.begin(), prompt.begin() + random()%prompt.size());
        rules.reset(h.size());
        const int stop = int(h.size());
        for (int i = 0; i < 72; ++i) {
            int32_t buf[16]{};
            const int cap = random()%17;
            int k = i < stop ? std::min(cap, stop-i) : 0;
            if (k) std::copy_n(h.begin()+i, k, buf);
            rules.propose(h, stop, i, buf, k);
            assert(rules.at < k);
            if (rules.at >= 0) assert(std::all_of(buf, buf+k, RuleBook::ordinary));
            h.push_back(i < stop && random()%13 ? h[i] : int32_t(random()%48));
        }
        h.clear();
        rules.propose(h, 0, 0, nullptr, 0);
        assert(!rules.start && !rules.rule_count);
    }
    return 0;
}
