// Host-only, one block at a time. Test collective operands and participation.
// This is not a GPU memory model or an execution-time estimate.
#pragma once
#include <algorithm>
#include <array>
#include <cassert>
#include <cfloat>
#include <cmath>
#include <coroutine>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

struct Dimension { int x = 1, y = 1, z = 1; };
static Dimension threadIdx{0}, blockIdx{0}, gridDim{1}, blockDim;
struct LaneOp {
    enum Kind { Run, Block, Warp, Butterfly, Down, Up, Read } kind = Run;
    int line = 0, width = 0, delta = 0;
    uint64_t data = 0, result = 0;
};
struct Lane {
    struct promise_type {
        LaneOp op;
        auto get_return_object() { return Lane{std::coroutine_handle<promise_type>::from_promise(*this)}; }
        std::suspend_always initial_suspend() noexcept { return {}; }
        std::suspend_always final_suspend() noexcept { return {}; }
        void return_void() {}
        void unhandled_exception() { std::abort(); }
    };
    using Handle = std::coroutine_handle<promise_type>;
    Handle h;
    explicit Lane(Handle v) : h(v) {}
    Lane(const Lane&) = delete;
    Lane(Lane&& src) noexcept : h(src.h) { src.h = nullptr; }
    ~Lane() { if (h) h.destroy(); }
    LaneOp& slot() { return h.promise().op; }
};

template<class T>
struct Exchange {
    LaneOp op;
    LaneOp* target = nullptr;
    Exchange(LaneOp::Kind kind, int line, int width, T value, int delta)
        : op{kind, line, width, delta} {
        static_assert(sizeof(T) <= sizeof(op.data));
        std::memcpy(&op.data, &value, sizeof(T));
    }
    bool await_ready() const noexcept { return false; }
    void await_suspend(Lane::Handle h) {
        target = &h.promise().op;
        *target = op;
    }
    T await_resume() const {
        T result;
        std::memcpy(&result, &target->result, sizeof(T));
        return result;
    }
};

template <class Factory>
static int run_block(int n, Factory make) {
    assert(n > 0 && n <= 1024 && n%32 == 0);
    blockDim.x = n;
    std::vector<Lane> lanes;
    lanes.reserve(n);
    for (int i = 0; i < n; ++i) {
        threadIdx.x = i;
        lanes.push_back(make());
    }
    int barriers = 0;
    for (int step = 0; step < 4096; ++step) {
        int done = 0, blocked = 0;
        for (int i = 0; i < n; ++i) {
            auto& lane = lanes[i];
            if (!lane.h.done() && lane.slot().kind == LaneOp::Run) {
                threadIdx.x = i;
                lane.h.resume();
            }
            if (lane.h.done()) ++done;
            else if (lane.slot().kind == LaneOp::Block) ++blocked;
        }
        if (done == n) return barriers;
        if (blocked == n) {
            ++barriers;
            for (auto& lane : lanes) {
                assert(lane.slot().line == lanes.front().slot().line);
                lane.slot().kind = LaneOp::Run;
            }
            continue;
        }
        int released = 0;
        for (int i = 0; i < n;) {
            auto& first = lanes[i];
            if (first.h.done() || first.slot().kind == LaneOp::Block) { ++i; continue; }
            const auto group = first.slot();
            int w = group.width;
            assert((w == 32 || w == 64) && i%w == 0 && i+w <= n);
            for (int j = 0; j < w; ++j) {
                auto& op = lanes[i+j].slot();
                assert(!lanes[i+j].h.done() && op.width == w && op.kind == group.kind && op.line == group.line);
                int from = j;
                switch (op.kind) {
                    case LaneOp::Warp: break;
                    case LaneOp::Butterfly: from ^= op.delta; break;
                    case LaneOp::Up: if (j >= op.delta) from -= op.delta; break;
                    case LaneOp::Down: if (j+op.delta < w) from += op.delta; break;
                    case LaneOp::Read: from = op.delta; break;
                    default: std::abort();
                }
                assert(0 <= from && from < w);
                op.result = lanes[i+from].slot().data;
            }
            for (int j = 0; j < w; ++j) lanes[i+j].slot().kind = LaneOp::Run;
            i += w;
            released += w;
        }
        assert(released && "divergent block barrier");
    }
    std::abort();
}

static void __threadfence() {}
static void __threadfence_system() {}
static int atomicOr(int* p, int mask) { int old = *p; *p |= mask; return old; }
static unsigned atomicAdd(unsigned* p, unsigned n) { unsigned old = *p; *p += n; return old; }
static unsigned atomicExch(unsigned* p, unsigned n) { unsigned old = *p; *p = n; return old; }
#define __syncthreads() (co_await Exchange<int>(LaneOp::Block, __LINE__, 0, 0, 0))
#define __syncwarp() (co_await Exchange<int>(LaneOp::Warp, __LINE__, 32, 0, 0))
#define __shfl_xor_sync(mask,x,i) (co_await Exchange(LaneOp::Butterfly, __LINE__, 32, x, i))
#define __shfl_down_sync(mask,x,i) (co_await Exchange(LaneOp::Down, __LINE__, 32, x, i))
#define __shfl_up_sync(mask,x,i) (co_await Exchange(LaneOp::Up, __LINE__, 32, x, i))
#define __shfl_sync(mask,x,i) (co_await Exchange(LaneOp::Read, __LINE__, 32, x, i))
#define __shfl_xor(x,i,w) (co_await Exchange(LaneOp::Butterfly, __LINE__, w, x, i))
#define __shfl(x,i,w) (co_await Exchange(LaneOp::Read, __LINE__, w, x, i))
