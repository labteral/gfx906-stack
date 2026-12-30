// Feed prevalidated synthetic or locally reconstructed events on stdin. No route dump.
#include "maya_forecast288.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string_view>
#include <vector>

using namespace maya::ds4::forecast288;
using Clock=std::chrono::steady_clock;
constexpr unsigned transitions=39;

static void check(bool valid) {
    if (!valid) {
        std::fputs("forecast288 input or parity check failed\n",stderr);
        std::exit(2);
    }
}

template<typename T> static void read(T* dst,size_t count=1) {
    check(std::fread(dst,sizeof(T),count,stdin)==count);
}

struct Event {
    uint8_t width, ask;
    Winner expected;
    State state;
    Row src[16], dst[16];
};

static void validate(const Row& r) {
    for (size_t j=0;j<r.size();++j)
        check(r[j]<experts && std::find(r.begin(),r.begin()+j,r[j])==r.begin()+j);
}

static std::vector<Event> load() {
    static_assert(std::endian::native==std::endian::little && sizeof(Row)==12);
    uint32_t version,n;
    read(&version);
    read(&n);
    check(version==288 && n && n<=2048*transitions && n%transitions==0);
    std::vector<Event> events(n);
    for (size_t i=0;i<n;++i) {
        auto& e=events[i];
        uint16_t winner;
        read(&e.width);
        read(&e.ask);
        read(&winner);
        read(&e.expected.votes);
        read(&e.expected.rank);
        e.expected.id=winner;
        check(e.width && e.width<=16 && e.ask<=1 && (!e.ask || e.width<=6) && winner<=experts);
        if (i%transitions) check(e.width==events[i-1].width);
        read(e.state.data(),experts);
        for (auto v : e.state) check((v&127)<=32);
        if (winner<experts) check(e.ask && !(e.state[winner]&blocked));
        read(e.src,e.width);
        read(e.dst,e.width);
        for (unsigned j=0;j<e.width;++j) {
            validate(e.src[j]);
            validate(e.dst[j]);
        }
    }
    check(std::fgetc(stdin)==EOF && !std::ferror(stdin));
    return events;
}

template<bool Fast> static long long run(const std::vector<Event>& events) {
    std::vector<History> table(transitions);
    std::vector<Winner> got(events.size());
    const auto start=Clock::now();
    for (size_t i=0;i<events.size();++i) {
        const auto& e=events[i];
        auto& h=table[i%transitions];
        if (e.ask) got[i]=h.predict<Fast>({e.src,e.width},e.state);
        for (unsigned j=0;j<e.width;++j) h.append(e.src[j],e.dst[j]);
    }
    auto elapsed=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
    for (size_t i=0;i<events.size();++i) check(got[i]==events[i].expected);
    return elapsed;
}

// Amortize short bursts and CPU scheduling noise. Each pass gets 39 fresh
// histories. Keep allocation, zeroing and the parity check outside the timer.
constexpr int passes=8;
template<bool Fast> static long long sample(const std::vector<Event>& events) {
    long long total=0;
    for (int i=0;i<passes;++i) total+=run<Fast>(events);
    return total;
}

int main(int argc,char** argv) {
    check(argc==2);
    const bool time=std::string_view(argv[1])=="--time";
    check(time || std::string_view(argv[1])=="--check");
    const auto events=load();
    unsigned asked=0, issued=0, rows=0;
    for (const auto& e : events) {
        asked+=e.ask;
        issued+=e.expected.id!=experts;
        rows+=e.width;
    }
    run<false>(events);
    run<true>(events);
    std::printf("%zu,%u,%u,%u,%zu,%d\n",events.size(),rows,asked,issued,sizeof(History),passes);
    if (time) {
        for (int round=0;round<9;++round) {
            const auto before=sample<false>(events);
            const auto candidate=sample<true>(events);
            const auto after=sample<false>(events);
            std::printf("%lld,%lld,%lld\n",before,candidate,after);
        }
    }
}
