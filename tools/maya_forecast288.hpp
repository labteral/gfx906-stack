#pragma once
// CPU-only candidate selection for Maya XS. Input rows hold six distinct expert IDs.
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>

namespace maya::ds4::forecast288 {
constexpr unsigned experts=384, capacity=2048, neighbors=8, unit=4096, blocked=128;
using Row=std::array<uint16_t,6>;
using State=std::array<uint8_t,experts>; // preceding 32 visit counts plus the resident bit

struct Winner {
    uint32_t id=experts, votes=0, rank=0;
    bool operator==(const Winner&) const = default;
};

class History {
    using Word=uint64_t;
    static constexpr int words=capacity/64;
    using Bits=std::array<Word,words>;
    std::array<Bits,experts> index{};
    std::array<Row,capacity> from{},to{};
    unsigned head=0, count=0;

    // Count overlap with six source experts in parallel across 64 history rows.
    // The four planes select exact overlaps 6, 5, 4 and 3, in that order.
    static void matches(Word a,Word b,Word c,Word d,Word e,Word f,Word& m6,Word& m5,Word& m4,Word& m3) {
        const Word u=a^b,v=d^e,x=u^c,y=v^f;
        const Word h=(a&b)|(u&c),k=(d&e)|(v&f),carry=x&y;
        const Word one=x^y,two=h^k^carry,four=(h&k)|(carry&(h^k));
        m6=four&two;
        m5=four&one;
        m4=four&~(one|two);
        m3=two&one;
    }

    struct Near { unsigned row, weight; };
    template<bool Fast>
    unsigned nearest(const Row& q,Near* out) const {
        Bits mask[4];
        Word any[4]{};
        for (int i=0;i<words;++i) {
            matches(index[q[0]][i],index[q[1]][i],index[q[2]][i],index[q[3]][i],index[q[4]][i],
                    index[q[5]][i],mask[0][i],mask[1][i],mask[2][i],mask[3][i]);
            if constexpr (Fast) for (int j=0;j<4;++j) any[j]|=mask[j][i];
        }
        unsigned n=0;
        const int word=int(head/64);
        const Word low=(Word(1)<<(head%64))-1;
        for (int j=0;j<4;++j) {
            if constexpr (Fast) if (!any[j]) continue;
            const auto& group=mask[j];
            auto take=[&](unsigned i,Word bits) {
                while (bits) {
                    const unsigned bit=63-std::countl_zero(bits);
                    out[n++]={64*i+bit,64u>>(2*j)};
                    if (n==neighbors) return true;
                    bits^=Word(1)<<bit;
                }
                return false;
            };
            // Visit the split word twice, newest half first. Never shift by 64.
            if constexpr (Fast) {
                if (take(word,group[word]&low)) return n;
                for (int i=word-1;i>=0;--i) if (take(i,group[i])) return n;
                for (int i=words-1;i>word;--i) if (take(i,group[i])) return n;
                if (take(word,group[word]&~low)) return n;
            } else {
                for (int step=0;step<=words;++step) {
                    const int i=(word+words-step)%words;
                    Word bits=group[i];
                    if (!step) bits&=low;
                    if (step==words) bits&=~low;
                    if (take(i,bits)) return n;
                }
            }
        }
        return n;
    }

public:
    // The caller checks all IDs and enforces six distinct experts per row.
    // Only call after the corresponding target route has completed.
    void append(const Row& source,const Row& target) {
        const Word bit=Word(1)<<(head%64);
        if (count==capacity) {
            for (auto e : from[head]) index[e][head/64]&=~bit;
        } else ++count;
        from[head]=source;
        to[head]=target;
        for (auto e : source) index[e][head/64]|=bit;
        head=(head+1)%capacity;
    }

    template<bool Fast>
    Winner predict(std::span<const Row> source,const State& state) const {
        if (source.empty() || source.size()>6 || !count) return {};
        struct Sum { unsigned votes, rank; };
        std::array<Sum,experts> scores{};
        // At most six queries, each contributing eight rows of six experts.
        uint16_t touched[6*neighbors*6];
        unsigned used=0;
        for (const auto& row : source) {
            Near best[neighbors];
            const unsigned n=nearest<Fast>(row,best);
            unsigned total=0;
            for (unsigned j=0;j<n;++j) total+=best[j].weight;
            for (unsigned j=0;j<n;++j) {
                const unsigned add=(unit*best[j].weight+total/2)/total;
                const Row& dest=to[best[j].row];
                for (unsigned k=0;k<6;++k) {
                    const auto e=dest[k];
                    auto& s=scores[e];
                    if constexpr (Fast) {
                        if (!s.votes) touched[used++]=e;
                    }
                    s.votes+=add;
                    s.rank+=add*(6-k);
                }
            }
        }
        Winner winner;
        unsigned maximum=0;
        for (unsigned i=0;i<(Fast?used:experts);++i) {
            unsigned e=Fast?touched[i]:i;
            const auto v=scores[e];
            if (!v.votes || (state[e]&blocked)) continue;
            const unsigned score=100*v.votes+5*v.rank+6*unit*state[e];
            if (score>maximum || (score==maximum && (v.rank>winner.rank || (v.rank==winner.rank && e<winner.id)))) {
                maximum=score;
                winner={e,v.votes,v.rank};
            }
        }
        return winner;
    }
};
} // namespace maya::ds4::forecast288
