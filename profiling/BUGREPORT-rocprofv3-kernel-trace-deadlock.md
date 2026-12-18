---
title: "rocprofv3 --kernel-trace deadlocks HIP graphs with cross-stream joins when a kernel spins on host-mapped memory (async signal handler thread pool exhausted)"
lang: en
---

<!-- DRAFT - not filed.  Target: ROCm/rocm-systems (projects/rocprofiler-sdk). -->

# Summary

With `rocprofv3 --kernel-trace`, an application whose **HIP graph** contains
(a) a kernel that spins on a flag in host-mapped (coherent, pinned) memory that the
host raises after it observes a value written by an earlier kernel of the same graph,
and (b) a fork/join to a second stream (captured `hipEventRecord` /
`hipStreamWaitEvent`), hangs forever.  Without the profiler, with
`--hip-runtime-trace`, `--hsa-*-trace` or `--memory-copy-trace` it runs fine.

The log shows the rocprofiler-sdk async signal handler threads busy-waiting:

```
W... queue_interposition.cpp:470] Async signal handler still waiting on signal {.handle=...} after 1048576 iterations (value=1, starting_value=1)
```

The real application (Strata LLM engine, decode "verify window" graph with
per-layer host doorbells, 1600-1900 kernel nodes) hangs the same way on its
first decode window; 4 handler threads (= default `GPU_MAX_HW_QUEUES`) are
parked in `async_signal_handler()`.

# Environment

| | |
|---|---|
| GPU | AMD Radeon Pro VII (gfx906:sramecc+:xnack-), 16 GB, PCIe passthrough (Proxmox/VFIO) |
| OS / kernel | Ubuntu 26.04.1, Linux 7.0.0-48-generic (in-tree amdgpu/KFD) |
| ROCm | TheRock-based ROCm 10.1 for gfx906 (`mixa3607/rocm-gfx906:10.1-complete`, `ROCM_BUILD=10.1.0-gfx906+20261018172427`), HIP 7.16.26385 |
| rocprofiler-sdk | 1.4.1, git_revision `7da43026e4f2ef7600433c38c820732f7a205d22` (2026-09-25; does **not** contain #9984) |

# Reproducer

`doorbell_repro.hip` (attached, ~250 lines, no dependencies):

```
hipcc -O2 --offload-arch=gfx906 doorbell_repro.hip -o doorbell_repro
# OK (≈3 ms/iter):
./doorbell_repro --graph --fork --layers 10 --release host --pre 4 --tail 4 --iters 5
# hangs (host watchdog fires after 8 s, exit code 3):
rocprofv3 --kernel-trace -d out -o run --output-format csv -- \
  ./doorbell_repro --graph --fork --layers 10 --release host --pre 4 --tail 4 --iters 5 --host-timeout 8
# HANG iter=1 layer=3 stage="host polling h_seq" for 8s
```

Per layer L the graph does: `pre` kernels; fork to a side stream (2 kernels);
`ring` kernel writes `seq = L` into host-mapped memory; `wait` kernel spins until
host-mapped `flag >= L` (with `s_sleep`, and a device-side bail-out after
`--dev-timeout` s so the GPU never wedges); join the side stream; `tail` kernels.
The host polls `seq` (plus a non-blocking `hipEventQuery`), then writes `flag = L`.

# Results (same binary, same node)

| configuration | result |
|---|---|
| no profiler, stream or graph, with/without fork | OK |
| `--kernel-trace`, stream launches (no graph), any release mode, 1 or 8 spinning kernels in flight | OK |
| `--kernel-trace`, graph without fork/join | OK |
| `--kernel-trace`, **graph + fork/join** (host / copy-kernel / memcpy+hipLaunchHostFunc release) | **HANG** (layer 1-4) |
| idem + `ROCPROFILER_KFD_DISPATCH_LOG_SIGNAL_LESS=1` | HANG |
| idem + `GPU_MAX_HW_QUEUES=1` or `=8` | HANG |
| idem + `DEBUG_CLR_AQL_BARRIER_OPT=0`, `DEBUG_HIP_GRAPH_CLASSIC_PATH=1`, `DEBUG_HIP_GRAPH_SEGMENT_SCHEDULING=0`, `ROC_SYSTEM_SCOPE_SIGNAL=0` | HANG |
| idem + **`ROCPROFILER_ASYNC_SIGNAL_HANDLER_THREADS=64`** | **OK**, 604 dispatches traced (8.1 ms/iter vs 3.0 without profiler) |
| idem + `ROCPROFILER_ASYNC_SIGNAL_HANDLER_THREADS=1024` | OK (15.7 ms/iter) |
| idem + **`DEBUG_HIP_FORCE_GRAPH_QUEUES=1`** (graph on a single HW queue) | **OK**, 604 dispatches traced (3.3 ms/iter) |
| `--hip-runtime-trace`, `--hsa-core-trace --hsa-amd-trace`, `--memory-copy-trace` | OK |
| `rocprof-sys-sample` (default ROCm domains, includes kernel dispatch) | HANG |
| `ROCPROFSYS_ROCM_DOMAINS=hip_runtime_api rocprof-sys-sample` | OK |

# Analysis

In this rocprofiler-sdk revision `queue_interposition.cpp` submits one task per
intercepted dispatch batch to a fixed thread pool of
`ROCPROFILER_ASYNC_SIGNAL_HANDLER_THREADS` (default `GPU_MAX_HW_QUEUES`, i.e. 4)
threads; each task busy-waits (`hsa_signal_wait_relaxed(..., LT, starting_value)`)
for *its* dispatch to complete, and only then completes the record and
decrements the application's original completion signal.  With a HIP graph
that is spread over several HW queues, CLR joins the queues with barrier-AND
packets that depend on those application signals.  So:

1. tasks for dispatches queued behind the spinning `wait` kernel (and behind
   join barriers) occupy all pool threads, each spinning on a dispatch that
   cannot start;
2. the task that would release the application signal the join barrier waits on
   never gets a thread;
3. the barrier never resolves, the `ring` kernel of the next layer never runs,
   the host never sees `seq`, never raises `flag`: deadlock (GPU idle except the
   spinning wave, 4 CPU threads at 100 %).

This is the deadlock described and fixed in ROCm/rocm-systems#9984 ("Fix
ROCPROFILER_ASYNC_SIGNAL_HANDLER_THREADS deadlock", single monitor thread with
`hsa_amd_signal_wait_any`, merged 2026-09-15) and hardened in #15253 (active poll)
and #11550; the rocprofiler-sdk shipped in this ROCm 10.1 build predates it.

# Update: fixed upstream by #9984

Built rocprofiler-sdk and ROCr from rocm-systems at the #9984 merge commit
(`6cdcc6a08813ca7940f0ba5b5fb48ae70116b712`) and preloaded both into the same ROCm
10.1 stack: the reproducer and the real application trace correctly with the default
graph schedule, and the application exits cleanly with all records written (the
teardown abort below is gone too).  The old SDK with the new ROCr still hangs, so the
fix is the SDK change.  This draft therefore reduces to: (1) please add
`doorbell_repro.hip` as a regression test; (2) please make sure release branches that
still ship the thread-pool interposition (e.g. the one of rev `7da43026`) get #9984.

# Asks

1. Please confirm that #9984 (+#15253) covers this pattern (graph fork/join + a
   kernel that spins on host memory) and add `doorbell_repro` as a regression test
   (it needs no special hardware; any GPU works).
2. Until then, document `ROCPROFILER_ASYNC_SIGNAL_HANDLER_THREADS` (>= number of
   dispatches that can be in flight) as the workaround in the rocprofv3 docs, and
   print a hint when a handler thread has waited > N s.
3. `rocprofv3` rejects `--kernel-serialization` (`unrecognized arguments`) although
   older docs mention it - minor doc mismatch.

# Second issue: abort/segfault at process exit, no output written

Once the hang is avoided (`DEBUG_HIP_FORCE_GRAPH_QUEUES=1`), the real application
finishes its work but the traced process dies at exit and rocprofv3 writes **no**
output files:

```
F... profiling_time.cpp:67] hsa_amd_profiling_get_dispatch_time for kernel id=250 on agent-1 returned status=4102 :: HSA_STATUS_ERROR_INVALID_SIGNAL: The signal is invalid.
*** Check failure stack trace: ***            (exit 134, bench mode)
*** SIGSEGV received ... PC: rocr::HSA::hsa_signal_wait_relaxed()   (exit 139, server mode, GPU idle at exit)
```

Completion threads still hold dispatch signals that HIP/HSA destroy during
process teardown.  Sending `SIGINT`/`SIGTERM` while the GPU is idle makes
rocprofv3's `signal_finalization_worker` write everything (445 082 dispatches) -
that is our current workaround.  Ask: finalize/drain before HSA shutdown, and never
make a missing timestamp fatal.

# Workarounds (verified on the real application)

- `ROCPROFILER_ASYNC_SIGNAL_HANDLER_THREADS=64`: fixes the reproducer, **not** the
  real application (1 600-1 900 kernel nodes per graph; hang moves from layer 2 to 7).
- `DEBUG_HIP_FORCE_GRAPH_QUEUES=1 rocprofv3 --kernel-trace ...` + server mode +
  SIGINT once idle: works (graph serialised on one queue: kernel durations valid,
  branch overlap lost; -7.5 % throughput without the profiler).
