// doorbell_repro.hip - minimal standalone reproducer of the Strata "doorbell"
// pattern that deadlocks under `rocprofv3 --kernel-trace` on gfx906.
//
// Pattern (same as Strata's decode/verify graph, engine/include/strata/core/layer.hpp):
//   stream / captured graph:  [pre x N] -> ring(seq := it) -> wait(flag == it) -> [tail x M]
//   host thread:              poll *h_seq (+ hipEventQuery, a non-blocking driver
//                             query) until it == it, do "CPU work", write *h_flag = it,
//                             then hipStreamSynchronize.
//   seq and flag live in mapped, pinned, COHERENT host memory (hipHostMallocMapped|Coherent).
//
// The kernel `wait` spins on host memory; it only finishes after the host has
// seen `seq`.  Any tool that (a) delays the submission of `ring` until something
// later in the queue completes, or (b) blocks the host thread inside a HIP
// launch/graph-launch call until queued work completes, turns this into a
// deadlock.  For safety the wait kernel gives up after --dev-timeout seconds
// (wall_clock64 at 25 MHz on gfx906) and records the bail-out, so a hang never
// wedges the GPU; the host reports HANG with the stage it was stuck in.
//
// Build: hipcc -O2 --offload-arch=gfx906 doorbell_repro.hip -o doorbell_repro
// Run:   ./doorbell_repro [--graph] [--pre N] [--tail M] [--iters K] [--blocks B]
//                          [--host-timeout S] [--dev-timeout S] [--release host|hostfunc|kernel|synckernel|kernel-hostfunc]
//                          [--copy-mb MB] [--waiters W] [--layers N] [--fork]
// --waiters W: W spin kernels queued back to back after `ring` (Strata has one per
//   layer in flight); with W >= ROCPROFILER_ASYNC_SIGNAL_HANDLER_THREADS (default 4
//   in this rocprofiler-sdk) every completion thread of the profiler is parked on a
//   spinning kernel, and a release that needs a *completion* (synckernel,
//   kernel-hostfunc) deadlocks.
// Exit:  0 ok, 3 host watchdog fired (hang), 4 device wait bailed out.
#include <hip/hip_runtime.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <unistd.h>

#define HC(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "HIP error %s at %s:%d\n", hipGetErrorString(e_), __FILE__, __LINE__); _exit(2); } } while (0)

__global__ void k_work(float *buf, int n, int salt) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) buf[i] = buf[i] * 0.999f + (float)salt;
}

// release via kernels on the copy stream (Strata pcie_mode "copy kernel"): copy the
// "experts" from mapped host memory to VRAM, then k_ring raises the flag.
__global__ void k_copy(const float *src, float *dst, int n) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) dst[i] = src[i];
}

struct Raise { volatile unsigned *flag; unsigned v; };
static void host_raise(void *p) { Raise *r = (Raise *)p; *r->flag = r->v; std::atomic_thread_fence(std::memory_order_seq_cst); }

__global__ void k_ring(volatile unsigned *seq, unsigned v) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    __threadfence_system();
    *seq = v;                               // host-visible (coherent mapped memory)
    __threadfence_system();
  }
}

__global__ void k_wait(volatile unsigned *flag, unsigned v, unsigned long long timeout_ticks, unsigned *bailouts) {
  if (threadIdx.x != 0) return;
  unsigned long long t0 = wall_clock64();
  while (*flag < v) {
    __builtin_amdgcn_s_sleep(8);
    if (wall_clock64() - t0 > timeout_ticks) { atomicAdd(bailouts, 1u); return; }
  }
}

static std::atomic<int> g_stage{0};  // 0 init 1 launching 2 polling seq 5 releasing 3 syncing 4 done
static std::atomic<int> g_iter{0};
static const char *stage_name(int s) {
  static const char *n[] = {"init", "inside launch (hipLaunchKernel/hipGraphLaunch)", "host polling h_seq",
                            "hipStreamSynchronize after the release", "done", "issuing the release (memcpy/hostfunc/copy kernel)"};
  return n[s];
}

int main(int argc, char **argv) {
  const char *release = "host";  // host | hostfunc (DMA copy + hipLaunchHostFunc) | kernel (copy kernel)
  int copy_mb = 8, waiters = 1, layers = 1; bool fork = false;
  bool graph = false; int pre = 8, tail = 8, iters = 20, blocks = 64; double host_to = 20, dev_to = 30;
  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "--graph")) graph = true;
    else if (!strcmp(argv[i], "--release")) release = argv[++i];
    else if (!strcmp(argv[i], "--layers")) layers = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--fork")) fork = true;
    else if (!strcmp(argv[i], "--waiters")) waiters = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--copy-mb")) copy_mb = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--pre")) pre = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--tail")) tail = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--iters")) iters = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--blocks")) blocks = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--host-timeout")) host_to = atof(argv[++i]);
    else if (!strcmp(argv[i], "--dev-timeout")) dev_to = atof(argv[++i]);
    else { fprintf(stderr, "unknown arg %s\n", argv[i]); return 1; }
  }
  printf("doorbell_repro layers=%d fork=%d mode=%s waiters=%d release=%s pre=%d tail=%d iters=%d blocks=%d\n", layers, (int)fork, graph ? "graph" : "stream", waiters, release, pre, tail, iters, blocks);
  fflush(stdout);

  // watchdog: report where the host is stuck and exit (the device wait bails out on its own)
  std::thread([=] {
    int last_iter = -1; auto last = std::chrono::steady_clock::now();
    for (;;) {
      std::this_thread::sleep_for(std::chrono::milliseconds(200));
      if (g_stage.load() == 4) return;
      int it = g_iter.load();
      if (it != last_iter) { last_iter = it; last = std::chrono::steady_clock::now(); continue; }
      double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - last).count();
      if (s > host_to) {
        printf("HANG iter=%d layer=%d stage=\"%s\" for %.0fs\n", it / 1000, it % 1000, stage_name(g_stage.load()), s);
        fflush(stdout);
        _exit(3);
      }
    }
  }).detach();

  hipStream_t st; HC(hipStreamCreateWithFlags(&st, hipStreamNonBlocking));
  unsigned *h_seq, *h_flag, *d_seq, *d_flag, *d_bail;
  HC(hipHostMalloc((void **)&h_seq, 64, hipHostMallocMapped | hipHostMallocCoherent));
  HC(hipHostMalloc((void **)&h_flag, 64, hipHostMallocMapped | hipHostMallocCoherent));
  HC(hipHostGetDevicePointer((void **)&d_seq, h_seq, 0));
  HC(hipHostGetDevicePointer((void **)&d_flag, h_flag, 0));
  HC(hipMalloc(&d_bail, 4)); HC(hipMemset(d_bail, 0, 4));
  *(volatile unsigned *)h_seq = 0; *(volatile unsigned *)h_flag = 0;
  const int n = blocks * 256;
  float *buf, *buf2; HC(hipMalloc(&buf, n * 4)); HC(hipMemset(buf, 0, n * 4)); HC(hipMalloc(&buf2, n * 4)); HC(hipMemset(buf2, 0, n * 4));
  hipStream_t cs; HC(hipStreamCreateWithFlags(&cs, hipStreamNonBlocking));   // copy stream
  const int cn = copy_mb << 18;  // floats
  float *h_src, *d_src_m, *d_dst;
  HC(hipHostMalloc((void **)&h_src, (size_t)cn * 4, hipHostMallocMapped | hipHostMallocCoherent));
  HC(hipHostGetDevicePointer((void **)&d_src_m, h_src, 0));
  HC(hipMalloc(&d_dst, (size_t)cn * 4));
  memset(h_src, 0, (size_t)cn * 4);
  Raise raise_arg{(volatile unsigned *)h_flag, 0};
  hipEvent_t ev; HC(hipEventCreateWithFlags(&ev, hipEventDisableTiming));
  const unsigned long long dev_ticks = (unsigned long long)(dev_to * 25e6);  // wall_clock64 = 25 MHz on gfx9

  // Per iteration: `layers` x { pre kernels, [fork: side-stream kernel joined back
  // later], ring(seq := L), waiters x wait(flag >= L), [join], tail kernels }.
  // seq/flag are reset to 0 before each iteration, so the values 1..layers baked
  // into a captured graph stay valid.
  hipStream_t side; HC(hipStreamCreateWithFlags(&side, hipStreamNonBlocking));
  hipEvent_t ef, ej;
  HC(hipEventCreateWithFlags(&ef, hipEventDisableTiming)); HC(hipEventCreateWithFlags(&ej, hipEventDisableTiming));
  auto enqueue = [&]() {
    for (int L = 1; L <= layers; L++) {
      for (int i = 0; i < pre; i++) k_work<<<blocks, 256, 0, st>>>(buf, n, i);
      if (fork) {
        HC(hipEventRecord(ef, st)); HC(hipStreamWaitEvent(side, ef, 0));
        for (int i = 0; i < 2; i++) k_work<<<blocks, 256, 0, side>>>(buf2, n, i);
        HC(hipEventRecord(ej, side));
      }
      k_ring<<<1, 64, 0, st>>>(d_seq, (unsigned)L);
      for (int w = 0; w < waiters; w++) k_wait<<<1, 64, 0, st>>>(d_flag, (unsigned)L, dev_ticks, d_bail);
      if (fork) HC(hipStreamWaitEvent(st, ej, 0));
      for (int i = 0; i < tail; i++) k_work<<<blocks, 256, 0, st>>>(buf, n, -i);
    }
  };
  hipGraphExec_t gexec = nullptr;
  if (graph) {
    hipGraph_t g;
    HC(hipStreamBeginCapture(st, hipStreamCaptureModeRelaxed));
    enqueue();
    HC(hipStreamEndCapture(st, &g));
    size_t nn = 0; HC(hipGraphGetNodes(g, nullptr, &nn));
    HC(hipGraphInstantiate(&gexec, g, nullptr, nullptr, 0));
    printf("graph nodes=%zu\n", nn);
  }
  auto t0 = std::chrono::steady_clock::now();
  for (int it = 1; it <= iters; it++) {
    g_iter = it * 1000;
    *(volatile unsigned *)h_seq = 0; *(volatile unsigned *)h_flag = 0;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    g_stage = 1;
    if (graph) HC(hipGraphLaunch(gexec, st)); else enqueue();
    HC(hipEventRecord(ev, st));
    long spins = 0;
    for (int L = 1; L <= layers; L++) {
      const unsigned v = (unsigned)L;
      g_iter = it * 1000 + L;
      g_stage = 2;
      while (*(volatile unsigned *)h_seq < v) {   // Strata: read h_seq AND query the driver
        (void)hipEventQuery(ev);
        spins++;
        std::this_thread::yield();
      }
      usleep(200);                                  // "CPU work" (expert pool on the host)
      g_stage = 5;
      if (!strcmp(release, "host")) {
        *(volatile unsigned *)h_flag = v;
        std::atomic_thread_fence(std::memory_order_seq_cst);
      } else if (!strcmp(release, "hostfunc")) {   // Strata pcie_mode dma: memcpy + host function raises flag B
        HC(hipMemcpyAsync(d_dst, h_src, (size_t)cn * 4, hipMemcpyHostToDevice, cs));
        raise_arg.v = v;
        HC(hipLaunchHostFunc(cs, host_raise, &raise_arg));
      } else if (!strcmp(release, "synckernel")) {  // host needs a kernel on another stream to COMPLETE first
        k_copy<<<60, 256, 0, cs>>>(d_src_m, d_dst, cn);
        HC(hipStreamSynchronize(cs));
        *(volatile unsigned *)h_flag = v;
        std::atomic_thread_fence(std::memory_order_seq_cst);
      } else if (!strcmp(release, "kernel-hostfunc")) {  // copy kernel, then a host function raises the flag
        k_copy<<<60, 256, 0, cs>>>(d_src_m, d_dst, cn);
        raise_arg.v = v;
        HC(hipLaunchHostFunc(cs, host_raise, &raise_arg));
      } else {                                      // Strata pcie_mode copy-kernel
        k_copy<<<60, 256, 0, cs>>>(d_src_m, d_dst, cn);
        k_ring<<<1, 64, 0, cs>>>(d_flag, v);        // flag raised by the device, after the copy (stream order)
      }
      if (!strcmp(release, "hostfunc") || !strcmp(release, "kernel-hostfunc")) {
        // the host function must have run before raise_arg is reused
        while (*(volatile unsigned *)h_flag < v) std::this_thread::yield();
      }
    }
    g_stage = 3;
    HC(hipStreamSynchronize(st));
    HC(hipStreamSynchronize(cs));
    if (it == 1 || it == iters) printf("iter %d ok (host spins=%ld)\n", it, spins);
  }
  g_stage = 4;
  double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  unsigned bail = 0; HC(hipMemcpy(&bail, d_bail, 4, hipMemcpyDeviceToHost));
  printf("RESULT ok iters=%d %.3f ms/iter device_bailouts=%u\n", iters, 1e3 * s / iters, bail);
  return bail ? 4 : 0;
}
