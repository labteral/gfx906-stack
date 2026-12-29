// Compare proposals at the original session's positions. Feed one token at a time.
// The verifier sees a reference token only after all three proposals are frozen.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <vector>
#include "maya/spec/draft_policy.hpp"
#include "maya/spec/suffix_drafter.hpp"
#include "maya_rewrite186.hpp"
#include "lookup.inc"

struct Frozen {
    std::array<int32_t, 15> ids{};
    int made = 0, matched = 0, changed = -1;
    void copy(const Lookup& d, int n) {
        assert(0 <= n && n <= 15);
        made = n;
        std::copy_n(d.buf.begin(), n, ids.begin());
        changed = d.edit186.at;
    }
    void verify(int offset, int32_t token) {
        if (offset == matched && offset < made && token == ids[offset]) ++matched;
    }
};

struct Window {
    int pos;
    bool recovered;
    Frozen base, anchor, edit;
};

int main() {
    std::ios::sync_with_stdio(false);
    int m, n;
    while (std::cin >> m >> n) {
        assert(0 < m && m <= (1<<20) && 0 < n && n <= (1<<20));
        std::vector<int32_t> prompt(m);
        for (auto& i : prompt) std::cin >> i;
        Lookup base(3, 16, m+n+4096), anchor(3, 16, m+n+4096), edit(3, 16, m+n+4096);
        for (auto d : {&base, &anchor, &edit}) d->start(prompt);
        edit.arm186(129280, 1);
        assert(edit.use186 && !base.use186 && !anchor.use186 && anchor.anchor135());
        std::vector<Window> windows;
        for (int j = 0; j < n; ++j) {
            int32_t token;
            int record;
            std::cin >> token >> record;
            assert(std::cin && token >= 0 && token < 129280 && (record == 0 || record == 1));
            for (auto it = windows.rbegin(); it != windows.rend() && j-it->pos <= 15; ++it) {
                for (auto p : {&it->base, &it->anchor, &it->edit}) p->verify(j-it->pos-1, token);
            }
            for (auto d : {&base, &anchor, &edit}) d->sfx.append(token);
            if (!record) continue;
            Window win{j, false, {}, {}, {}};
            const size_t before = anchor.anchor.recovered;
            win.base.copy(base, base.sfx.propose(15, base.buf.data()));
            win.anchor.copy(anchor, anchor.propose(15));
            win.edit.copy(edit, edit.propose(15));
            win.recovered = anchor.anchor.recovered != before;
            assert(anchor.anchor.recovered == edit.anchor.recovered);
            assert(win.anchor.made == win.edit.made);
            int i = 0;
            while (i < win.edit.made && win.anchor.ids[i] == win.edit.ids[i]) ++i;
            assert(win.edit.changed == (i == win.edit.made ? -1 : i));
            windows.push_back(win);
        }
        for (const auto& w : windows) {
            // No IDs, prompt lengths or generated text in the report.
            for (auto p : {&w.base, &w.anchor, &w.edit}) std::cout << p->made << ' ' << p->matched << ' ';
            std::cout << w.edit.changed << ' ' << w.recovered << '\n';
        }
    }
}
