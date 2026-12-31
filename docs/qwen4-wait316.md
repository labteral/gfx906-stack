# Qwen4-35B-A3B · Where the verifier waits

**Diagnostic 316 · 31 December 2026 · Offline.** The [earlier Radeon VII profile](report-qwen4-gfx906.md#where-the-time-goes-internal-profiler) grouped host waits, the PCIe expert kernel, copying and combination into 2.10 ms per four-position window across 40 layers. A mean over those stages cannot tell us whether individual layers stalled or had any CPU experts. The new observer records those counts alongside the GPU intervals. **There are no new device measurements.**

## What to compare

The [historical width-four profile](report-qwen4-gfx906.md#where-the-time-goes-internal-profiler) spent 2.10 ms of 23.6 ms in a group that includes host waits, PCIe work, copies and combination. Even removing that entire group with all other recorded work fixed would shorten the profiled interval by 8.9%. Assigning all of that to the CPU would overstate what scheduling can recover. Use the same profiled denominator for this check. The unprofiled round includes other work and has different timing. As in the [Maya comparison](maya-sample150.md#matching-verification-widths-within-a-request), separate time per evaluated position from time per emitted token.

Use one process, one device and one sequence. Each width is a number of positions in that sequence. Keep the 30 GDN and 10 QSA layers separate. Compare the same width, path, layer, CPU expert count and PCIe expert count. A host plan with zero pulls still runs different code from the device hits path.

| Report field | Strata stamps or counter | Interpretation |
|---|---|---|
| `plan` | 18 → 19, host plan only | Wait for plan A and copy it |
| `stage` | 20 → 21, host plan only | Wait for B and any associated staging work |
| `response` | 22 → 23 on the host plan, 20 → 23 on device hits | Time left until CPU results become visible, including any intervening stream work |
| `mean_pool_ms` | Host counter around the pool callback | Elapsed time including planning, CPU work and scheduling |
| `mean_pool_on_ge1_ms` | Same host counter on visits with this GPU interval ≥1 ms | Blank if there were no such visits |
| `sampled_ms` | 0 → 24 | Sum of instrumented layer durations for the group |

The callback overlaps GPU work. Adding its time to the GPU intervals would count that overlap twice. Even when the host assigns zero experts to the CPU, it can still prepare a plan and signal completion. Check recurring waits there before changing expert placement. The observer has no per-worker identifiers and cannot establish that a specific worker was descheduled.

The [reader](../tools/qwen4_wait316.py) reports nearest-rank percentiles and inclusive 1 ms and 4 ms cutoffs using the [same arithmetic](../tools/wait_intervals.py) as [DeepSeek](maya-sample150.md#long-fetch-and-response-intervals). It includes each qualifying interval in full. Share denominators are total time in the interval, total sampled layer time in the group and total sampled layer time in the process. Do not sum those denominators across interval rows. A small group can have p99 equal to its maximum.

## Reproduce the offline checks

```sh
python3 -B tools/qwen4_wait316_test.py
python3 -B tools/qwen4_wait316_check.py --strata "$strata"
python3 -B tools/qwen4_wait316_check.py --strata "$strata" --inputs "$cache" --clang "$clang"
```

The [source checker](../tools/qwen4_wait316_check.py) restores the pinned [Strata](../engines/strata/README.md) sources through patch 0067 in a temporary directory. The last command uses LLVM 23 and the [cached build inputs](qwen4-head.md). With the two existing compiler diagnostics fixed, the whole Linux x86-64 verifier built with Clang 23.1.8. The original, omitted and zero-switch objects matched byte for byte. The enabled build contained the observer. Removing the overlay restored the sources exactly, both with and without the diagnostic fixes.

The [synthetic test](../tools/qwen4_wait316_test.cpp) covered both stamp layouts, two widths and three clock rates across six captures of 160 layer visits each. Each included long response times with zero CPU experts. The [checks](../tools/qwen4_wait316_test.py) rejected 15 recorder failures, malformed logs and inconsistent profiler means. The tests also passed with `WAIT316_SANITIZE=1` using LLVM 23 AddressSanitizer and UndefinedBehaviorSanitizer on the M1 Max. Apple Clang 15's sanitizer runtime failed during startup on this host even with the observer off.

With a native C++ compiler, the source checker also compiles Strata's original profile accumulation and width-report functions. It feeds the same timestamps to both readers. Window counts and the reported GDN and QSA means agreed across 320 synthetic layer visits, split evenly between the two paths.

## Measure after migration

Before profiling, [check the writer and compare three fixed continuations](qwen4-windows322.md) across the first QSA selection. Verify the return status of every run. Compare free generation separately.

Start long serial controls in fresh processes before testing tools or concurrent clients. Check for [order effects](maya-park320.md#what-would-justify-a-live-trial) in a separate repeat. If two controls differ on the same inputs, exclude that comparison and isolate the state change. Strata's per-worker phases require their own scheduling analysis.

Use a disposable source tree after 0067 and keep the original executable for rollback. The [patch](../tools/qwen4_wait316.patch) and [host recorder](../tools/qwen4_wait316.hpp) sit outside the default series. Build in a separate directory with `-DSTRATA_TEST_WAIT316=1` added to the existing C++ flags for the gfx906 Q4 Lite target.

```sh
patch_file="$PWD/tools/qwen4_wait316.patch"
header="$tree/engine/src/core/qwen4_wait316.hpp"
test ! -e "$header" && git -C "$tree" apply --check "$patch_file" &&
    git -C "$tree" apply "$patch_file" && cp tools/qwen4_wait316.hpp "$header"
```

Run the CLI benchmark with a single prompt. Start with the same model, cache, context and token options as [the baseline](../bench/bench_qwen4.sh). Supply those arguments in the Bash array `args` and use a fresh private output directory. Set `--spec 4` in that array. Keep planned residency, host workers and clock settings fixed between arms. Disable PCIe rebalancing, remote experts, tracing, batch slots, split verification, all-resident mode, cyclic passes and speculative trees. The host-plan path supports PCIe transfers. The device hits path requires `--pcie-frac 0` and `STRATA_VERIFY_DEVICE_HITS=1`. Run each in a separate process.

```sh
umask 077
STRATA_TEST_WAIT316=1 STRATA_VERIFY_PROFILE=1 STRATA_SPEC_T_CYCLE=4 \
  "$trial" "${args[@]}" --adapt-every 0 --window-hashes "$out/windows" \
  >"$out/profile" 2>"$out/observer" &&
python3 -B tools/qwen4_wait316.py --log "$out/observer" --profile "$out/profile" --by-layer
```

Keep the raw files private. The reader checks the original `GPU stages per window width` report on stdout against the counters from stderr. This report includes the first profiled window at each width. The separate `window cost` table omits the first occurrence. The reader verifies the window counts and the six rounded means for `waitA`, `waitB` and `waitCPU` across both layer types, accounting for fields that Strata omits at zero. The built-in gfx906 stamp kernel multiplies ticks by 40. The check reproduces its arithmetic, while the CSV uses the device's queried wall clock frequency. Confirm the reported frequency on the card.

The recorder reuses Strata's profiling copy. It adds host timing and logging without new kernels or synchronization. A temporary sentinel on the host-only CPU count detects skipped publications. An ineligible path, missing stamp, failed copy, changed verifier, repeated session or incomplete footer invalidates the run. A complete log also needs a successful process exit and correct outputs.

Bracket this trial with two controls on identical inputs. Compare window hashes with a forced continuation and then exact free output. Report time to first token, completed task time, decode rate, GPU Wh and whole-system joules per task when metered. Exclude real traffic, interruptions and mismatched outputs. Profiling changes some fused paths. Only uninstrumented runs qualify for speed and energy comparisons.

Record [Linux host load around each arm](host-pressure318.md) with `--task Qwen4 --sessions 1`. Keep concurrent totals separate. A change in the system-wide CPU stall time warrants checking both controls before attributing longer waits to the verifier.

Unset the three environment variables and restore the original executable. To undo the source changes in that disposable tree, first check that the copied header is unchanged.

```sh
cmp tools/qwen4_wait316.hpp "$header" && git -C "$tree" apply -R --check "$patch_file" &&
    git -C "$tree" apply -R "$patch_file" && rm "$header"
```
