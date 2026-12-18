---
title: "Profiling Strata on gfx906 with rocprofv3 (ROCm 10.1)"
lang: en
---

# TL;DR

```bash
# ROCm 10.1 gfx906 image (rocprofiler-sdk 1.4.1), engine in --serve mode:
DEBUG_HIP_FORCE_GRAPH_QUEUES=1 \
rocprofv3 --kernel-trace --stats -d OUT -o run --output-format csv -- strata ... --serve < requests &
# ... wait until every request is answered (DONE lines) and the GPU is idle, then:
kill -INT <pid of strata>     # rocprofv3 finalizes from its signal handler and writes OUT/
```

`strata_serve_prof.sh NAME` (this directory) does exactly this (GPU lock, 2 x 256-token
requests).  Verified: 445 082 kernel dispatches traced over 2 requests (decode
64.0 and 72.2 tok/s under tracing), all four CSVs written, no hang, no crash
(`$CI_ROOT/profiling-strata/serve-kt-int/`).

# Better: a rocprofiler-sdk with the upstream fix

`newer-sdk/` builds rocprofiler-sdk and ROCr from ROCm/rocm-systems at the commit of
the fix (rocm-systems#9984) into a throw-away image.  With both preloaded into the
ROCm 10.1 stack, `--kernel-trace` traces Strata with its **normal** graph schedule
(no `DEBUG_HIP_FORCE_GRAPH_QUEUES`), exits cleanly and writes the output (50 809
dispatches for a 32-token bench run, same output hash as without the profiler):

```bash
profiling/newer-sdk/test_newer_sdk.sh            # builds the image, runs the reproducer and Strata
# invocation inside a ROCm 10.1 container with the SDK mounted at /opt/rocprofiler-sdk-new:
env LD_PRELOAD=/opt/rocprofiler-sdk-new/lib/libhsa-runtime64.so.1 \
    LD_LIBRARY_PATH=/opt/rocprofiler-sdk-new/lib:/opt/rocm/lib \
    /opt/rocprofiler-sdk-new/bin/rocprofv3 --kernel-trace -d OUT -o run --output-format csv -- strata ...
```

The new SDK needs the ROCr of the same commit (alone it crashes), and the old SDK
with the new ROCr still hangs: the fix is in the SDK.  Public TheRock nightlies stop
at 2026-08-22, before the fix.  The recipe below is the zero-build fallback.

# Why each piece is needed

| symptom | cause | fix |
|---|---|---|
| `rocprofv3 --kernel-trace` hangs in the first decode window ("verify: timed out at layer N"; log full of `Async signal handler still waiting on signal`) | rocprofiler-sdk 1.4.1 (rev 7da43026) completes every traced dispatch on a fixed pool of busy-waiting threads; Strata's verify graph spreads over several HW queues joined by barrier packets and contains kernels that spin on host-mapped doorbells -> the pool is exhausted by dispatches that cannot start -> deadlock.  Reproduced standalone: `doorbell_repro.hip` | `DEBUG_HIP_FORCE_GRAPH_QUEUES=1` (HIP runs each graph on one HW queue: no cross-queue barrier). `ROCPROFILER_ASYNC_SIGNAL_HANDLER_THREADS=64` fixes the reproducer but **not** Strata (still hangs at layer 7) |
| run ends with `F... profiling_time.cpp:67] hsa_amd_profiling_get_dispatch_time ... HSA_STATUS_ERROR_INVALID_SIGNAL` (exit 134), or with SIGSEGV in `rocr::HSA::hsa_signal_wait_relaxed` when a `--serve` engine exits normally; **no output files** | SDK completion threads still touch dispatch signals while HIP/HSA tear down at process exit | do not let the process exit with the profiler attached: once idle, send `SIGINT` - rocprofv3's `signal_finalization_worker` writes the output while HSA is alive.  A `-P start:dur:1` window does not help (the crash happens at exit, after the window; one lucky bench-mode run with `-P 12:2:1` did write 18 272 records) |

# Cost of the recipe (Qwen4-35B-A3B UD-IQ4_XS, bench mode, 1024 tokens, same output hash)

| configuration | decode tok/s |
|---|---:|
| image v0.2.31, no profiler | 94.8 |
| `DEBUG_HIP_FORCE_GRAPH_QUEUES=1`, no profiler | 87.7 (-7.5 %: the graph loses branch overlap) |
| `DEBUG_HIP_FORCE_GRAPH_QUEUES=1` + `--kernel-trace` | 52.1 (tracing overhead) |

Kernel durations are therefore valid per kernel, but the timeline is serialised:
do not read overlap/critical-path conclusions from it.  Strata's internal stamps
(`STRATA_VERIFY_PROFILE=1 STRATA_DECODE_TIMING=1`) remain the reference for the real
schedule.

# What did not work

- `ROCPROFILER_KFD_DISPATCH_LOG_SIGNAL_LESS=1`, `GPU_MAX_HW_QUEUES=1|8`,
  `DEBUG_CLR_AQL_BARRIER_OPT=0`, `DEBUG_HIP_GRAPH_CLASSIC_PATH=1`,
  `DEBUG_HIP_GRAPH_SEGMENT_SCHEDULING=0`, `ROC_SYSTEM_SCOPE_SIGNAL=0`: still hang (reproducer).
- `rocprof-sys-sample` with default ROCm domains: hangs (it uses the same
  kernel-dispatch interception).  `ROCPROFSYS_ROCM_DOMAINS=hip_runtime_api` works
  (host sampling + HIP API only).
- `--kernel-serialization`: not an option of this rocprofv3.
- `--pc-sampling-*`: not supported on gfx906 (`pc-sample` case fails at start).

# What works without any workaround

`--hip-runtime-trace`, `--hsa-core-trace --hsa-amd-trace`, `--memory-copy-trace`
(no kernel-dispatch interception).

# Files

| file | what |
|---|---|
| `doorbell_repro.hip` | standalone reproducer of the deadlock (no dependencies) |
| `run_repro.sh` | builds it and runs the profiler/workaround matrix (`summary.tsv`) |
| `strata_serve_prof.sh` | the working recipe on Strata (`--serve`, SIGINT once idle) |
| `strata_rocprof_probe.sh` | runs `bench/ab_run.sh` under any profiler prefix with hang detection (thread wait channels) |
| `BUGREPORT-rocprofv3-kernel-trace-deadlock.md` | upstream report draft (not filed) |
| `newer-sdk/` | throw-away image with rocprofiler-sdk built from rocm-systems at a given commit + `test_newer_sdk.sh` (reproducer and Strata under it) |
