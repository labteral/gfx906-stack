// Optional addition to the packed voting fixture, inside gfx906_vote.
// The current draft arrives once, before the first trunk layer. Physical
// indices still come from Policy. Never overwrite the oldest key before
// computing its score, even when the 1,024-entry ring has wrapped.
struct Draft306 {
    Bits keys[history]{};
    uint8_t widths[history]{};
    uint16_t similarity[history]{};
    static constexpr int absent = 1025;

    void start(const Bits &key, int used, int cursor) {
        const int n = count(key);
        for (int j = 0; j < used - 3; ++j) {
            const int index = (cursor + history - used + j) % history;
            int value = absent;
            if (n && widths[index]) {
                Bits common;
                for (size_t w = 0; w < common.size(); ++w)
                    common[w] = key[w] & keys[index][w];
                value = 2048 * count(common) / (n + widths[index]);
            }
            similarity[j] = static_cast<uint16_t>(value);
        }
        keys[cursor] = key;
        widths[cursor] = static_cast<uint8_t>(n);
    }

    int mix(int j, int raw) const {
        return similarity[j] == absent ? raw : (3 * raw + similarity[j]) / 4;
    }
};
