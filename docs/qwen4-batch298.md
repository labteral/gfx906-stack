# Qwen4-35B-A3B · Sharing Q4_K weights across positions

**Offline experiment 298 · Radeon VII · 30 December 2026.** A full output block with two to four positions at one expert issues **34.9% to 38.5% fewer wave instructions** than [slots291](qwen4-slots291.md). With one position the difference is four instructions out of 2,563. This is a count from the compiled kernel. Timing, power, energy and model quality still require a device.

![Three Q4_K down implementations compared by wave instructions and waits for one to four positions at the same expert](img/qwen4-batch298.svg)

[HIP patch](../tools/qwen4-batch298.patch) · [Block counts](data/qwen4-batch298-work.csv) · [Kernel resources](data/qwen4-batch298.csv) · [Checker](../tools/qwen4_batch298.py) · [CPU simulator](../tools/qwen4_slots291.cpp)

## Which work changes

In one verification window, different positions can select the same expert. The regular Q4_K down projection for the UD-IQ4_XS model uses a 512-element input per position and 2,048 output rows. Each active expert has 32 full blocks of 64 rows. A block with three positions produces 192 outputs. Group size in this test describes routing within one window. Concurrent clients are a separate measurement.

The previous build specialized one position. This one keeps that path and adds versions for two, three and four positions. Each block stages all its Q8_1 rows once. Each row has 576 bytes, copied by 48 threads in 12-byte pieces. All 256 threads reach the same barrier. The four passes then reuse each pair of decoded weights across the positions and keep the destination pointers. The [reduction order](qwen4-fold278.md) stays fixed. The previous generic loop already shared weight reads across positions. The new path also reuses activation words and sums across row pairs and reads full weight headers.

| Positions | Wave instructions | Wait instructions | Vector loads | Shared reads | Packed dots |
|---:|---:|---:|---:|---:|---:|
| 1 | 2,563 → 2,559 | 85 → 85 | 97 → 97 | 12 → 12 | 144 → 144 |
| 2 | 5,867 → 3,610 | 221 → 130 | 229 → 102 | 96 → 24 | 384 → 288 |
| 3 | 7,393 → 4,681 | 303 → 167 | 247 → 103 | 144 → 36 | 576 → 432 |
| 4 | 8,807 → 5,729 | 385 → 227 | 265 → 103 | 192 → 48 | 768 → 576 |

The [checker](../tools/qwen4_batch298.py) follows signed branches in both pinned device objects. It adds instructions for all four waves, including copy masks, barrier, waits, no-ops, reductions, stores and exit. It counts a wait once regardless of how long it takes. Each position still gets one result per row.

### Costs to check on hardware

* **Registers.** Letting the compiler allocate freely used 75 vector registers in an isolated four-position prototype. The selected launch bound asks for four waves per SIMD. The complete object reports 64 vector registers per thread, up from 61. Both builds reserve the same register allocation, use 68 scalar registers, spill nothing and request the same 2,304 dynamic shared bytes per block.
* **Code size.** The kernel grows from 16,276 to 23,440 bytes. Only one of 887 kernels changes. The Linux host, tables and launch descriptors match. The comparison accounts for 139 relative references across 43 other kernels. The disabled HIP object is byte-identical to the control.
* **Memory.** Like the [single-position reader](qwen4-slots291.md#counts-for-one-full-block), the new paths ask each lane for a full 16-byte header. For two to four positions, requested weight bytes summed over lanes rise from 36,864 to 49,152 per block. The distinct 64 × 288 bytes of weights stay the same. Measure cache traffic, register use, instruction fetch and stalls before drawing conclusions about speed or energy.

## One-window scenarios

The [synthetic device test](qwen4-probe309.md) holds the number of selections at 32 while varying how many positions share each expert. The down trial saves only 0.16% of modeled instructions with no sharing. The test compares every FP32 output to a scalar calculation as well as the original kernel.

The [Pro VII profile](report-qwen4-gfx906.md#where-the-time-goes-internal-profiler) recorded rounded mean distinct expert counts. The full group histogram is unknown. The following ranges assume all eight selections per position pass through this kernel, grouped by expert. The [bounds](../tools/qwen4_slots291.py) consider each possible extreme mix at the reported mean. They apply **only to active, full Q4_K down blocks**.

| Window | Mean distinct experts | Fewer instructions vs [291](data/qwen4-batch298-groups.csv) | Fewer vs [278](data/qwen4-batch298-fold.csv) |
|---:|---:|---:|---:|
| 1 | 8.0 | 0.16% | 43.08% |
| 2 | 12.7 | 17.23% | 41.38% |
| 3 | 17.0 | 15.78–23.75% | 40.49–40.98% |
| 4 | 20.1 | 16.09–29.60% | 39.52–40.26% |
| 4 | 20.6 | 15.37–28.48% | 39.72–40.42% |

Each column compares against its own baseline. The historical GPU profile spent **4.24 of 23.6 ms** on all resident experts at width four, including gate and up. Only part of that stage uses this kernel. The instruction counts cannot determine end-to-end speed. Check actual expert placement, group sizes and dispatch first.

## Reproduce and reverse

Use the [pinned Strata checkout and offline LLVM inputs](qwen4-fold257.md#reproduce-and-reverse). The checker applies [278](../tools/qwen4-fold278.patch), [291](../tools/qwen4-slots291.patch) and [298](../tools/qwen4-batch298.patch) in order in a temporary directory. It checks each reversal. With local inputs it compiles the control, disabled build and trial.

```sh
set -e
python3 -B tools/qwen4_slots291_test.py
python3 -B tools/qwen4_batch298.py --strata "$strata" --sanitize
python3 -B tools/qwen4_batch298.py --strata "$strata" --inputs "$inputs" --clang "$clangxx"
```

The CPU simulator matched 23,265,280 header and weight selections, 23,101,440 FP32 partials, 721,920 outputs and 2,693,586 untouched slots. It checked 4,512 copies and 72,288 fallback decisions under AddressSanitizer and UndefinedBehaviorSanitizer. Eight deliberate errors failed their checks. CPU simulation covers address and arithmetic differences. It cannot establish GPU synchronization or model quality.

After migration, qualify the controls first. Keep `STRATA_TEST_FOLD278=1` and `STRATA_TEST_SLOTS291=1` in both builds. Leave 277 and 285 out of this comparison. Alternate `STRATA_TEST_BATCH298=0`, `1`, `0`. Confirm dispatch to `native_down_lds_kernel<12,256,false,false,false>`, 288-byte rows and full tiles. The 512-thread path, other layouts, partial tiles and groups larger than four keep the original logic. Check output bits on fixed routes and test all four group sizes. Run agent and coding tasks separately, with verified tools, exact file bytes and tests. Record decode, first-token latency, total task time, GPU Wh and joules per correct task. Report any concurrent-client tests separately.

Switch back to the control or rebuild with `STRATA_TEST_BATCH298=0`. Reverse 298 before 291 and 278 to remove the source changes. The packaged series is unchanged.
