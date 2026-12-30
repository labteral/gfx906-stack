# IQ2_XXS output projections for experts in RAM

**Experiment 263 · DeepSeek V4.1 Flash 1214 Maya-XS · 30 December 2026.** The new AVX2 reader uses 2,304 bytes of input scratch per active call and keeps the original 66-byte weight blocks. The first comparison to make on the Xeon is against Maya's existing IQ2 v1 reader. It already saves much of the work in the basic path. **No new hardware throughput, task quality, time to first token or energy result is available.**

![Broadwell model for 64 output rows, including one input rearrangement for the paired reader](img/maya-signs263.svg)

[AVX2 reader](../tools/maya_signs263.hpp) · [Maya integration](../tools/maya-signs263.patch) · [Loop counts and hashes](data/maya-signs263.csv) · [Linux link](data/maya-signs263-linux.csv)

## How often it could run

The [held routing replay](data/maya-reuse.csv) has 404,882 CPU groups for one position. Of those, 128,285 use IQ2_XXS down. If every one reached this reader, that would be 128,285 × 5,120 rows × 9 blocks, or **5,911,372,800 block evaluations**. The other 276,597 singleton groups use [IQ1_S down](maya-pair248.md). Both kinds use IQ1_S gate and up. Only one projection of the first group changes here.

This count combines prompt and verification work from one sequence. One position means one use of a particular expert within a window. Other experts in the same window can serve several positions. The capture cannot tell us which CPU implementation served a live request, what fraction of CPU work was exposed after PCIe transfers, or how concurrent sessions would behave.

## What changes in the CPU loop

In the [pinned Maya selector](https://github.com/mw00/project-maya/blob/51748ca0ee993e970e7dd15f06bbac624531e102/src/ds4/ds4_iq_cpu.cpp#L1620-L1698), `DS4_IQ_OWN=1` returns before the timing comparison with second-generation rows. With `DS4_IQ_GATHER=0` the basic AVX2 reader looks up magnitudes and signs in two tables. Keep those settings fixed when isolating these changes. Run Maya's ordinary automatic selector separately as a deployment control.

* **IQ2 v1** is [existing Maya code](https://github.com/mw00/project-maya/blob/51748ca0ee993e970e7dd15f06bbac624531e102/src/kernels/cpu/iq2v_avx2.inc#L26-L121). It prepares the next block's signs and scales while processing the current one. The Linux object stores eight scales to the stack and broadcasts them back.
* **Paired Q8** puts chunks 0, 1, 4 and 5 in one 128-bit half and 2, 3, 6 and 7 in the other. The input rearrangement happens once per row range. Each block keeps its sign words in this order. A word blend and two masks unpack four 7-bit codes. A nibble lookup supplies parity. Each scale shuffle serves two chunks. A compiler fence keeps the grid indices as byte loads in this build. The generated loop has no CPU fence instruction.
* **Rounding** stays at the same boundaries. A signed byte negation wraps at −128, as in the original AVX2 code. Each pair sum has magnitude at most 2 × 43 × 128 = 11,008, below signed 16-bit saturation. Even with scale 31, the eight chunks contribute at most 4 × 8 × 43 × 128 × 31 = 5,459,968 per signed 32-bit lane. Both halves return to the original eight lanes before FP32 conversion. Block order, the fused multiply-add and horizontal sum stay fixed.

## Compiler comparison

The [reproduction script](../tools/maya_signs263_schedule.py) compiles complete Linux translation units with Clang 23.1.8. Each assembly listing has to reassemble to the exact object. It follows the normal binary16 scale path and the four iterations of the basic two-chunk loop. It also checks the basic loop inside the patched build.

| Reader | Instructions / block | µops / block | Loads / stores | 9 blocks, no alias | 9 blocks, conservative |
|---|---:|---:|---:|---:|---:|
| Maya two tables | 360 | 395 | 94 / 1 | 913 | 912 |
| Maya IQ2 v1 | 213 | 243 | 98 / 1 | 584 | 652 |
| Paired Q8 halves | 178 | 203 | 86 / 0 | 522 | 522 |
| Input preparation, once per range | 28 | 36 | 8 / 8 | 93 | 399 |

The last two columns are LLVM MCA cycles on the Broadwell model. The first allows loads to pass older stores. The second enforces conservative ordering. For the chart, run each dot loop for 576 blocks, corresponding to 64 rows. Charge the paired path one additional nine-block input preparation. The paired total falls **12.8% and 22.1%** below IQ2 v1 in the two models. At a single row the same calculation costs **615 and 921** cycles, above v1 in both cases. Check the actual row ranges on the machine.

These sums omit the boundaries between rows, initial setup outside the loops, dispatch, cache misses and worker scheduling. They cannot establish a change in expert latency or tokens per second. The three-way comparison uses the same fixed placement and leaves the GPU weights untouched.

## Correctness and reproduction

The [CPU test](../tools/maya_signs263.cpp) checked 65,536 sign masks, 227,700 weight blocks, every finite binary16 scale encoding, 25,300 FP32 outputs and 310 guard values. All 1,821,600 integer lanes matched a separate scalar dot calculation in emulation. Changing the first field mask from `0x7f` to `0x3f` in a disposable copy failed the mask test. AddressSanitizer and UndefinedBehaviorSanitizer passed. Both Apple Clang and the MinGW compiler built x86-64 objects.

The [linked CPU check](../tools/maya_cpu_offline.py) exercises the original, disabled, existing v1, paired and conflicting-switch paths in separate processes. It compares 5,961,864 bytes per path and schedule across real Q8_K conversions and both down formats. On Apple silicon both schedules exercised the non-x86 fallback. The x86-64 test requires 184,320 selected output rows per active arm and schedule, across one, four and 15 workers. The other arms must select zero rows.

Use the [pinned Linux build inputs](maya-linux.md). The optional compiler commands assume `llvm-mca` beside `clang++`.

```sh
set -e
python3 -B tools/maya_signs263.py --maya "$maya" --sanitize
python3 -B tools/maya_cpu_offline.py --maya "$maya" --native "$llama"
python3 -B tools/maya_signs263_schedule.py --maya "$maya" --llama "$llama" \
  --inputs "$inputs" --link-inputs "$libs" --clang "$clang" > "$out/loops.csv"
cmp "$out/loops.csv" docs/data/maya-signs263.csv
python3 -B tools/maya_linux.py --signs263 --maya "$maya" --llama "$llama" \
  --inputs "$inputs" --link-inputs "$libs" --clang "$clang" > "$out/linux.csv"
cmp "$out/linux.csv" docs/data/maya-signs263-linux.csv
```

The Linux link check rebuilt the CPU reader, reused 95 control objects after matching the complete original executable and retained all 33 HIP images. With the experiment disabled at compile time, the CPU object matched the original byte for byte. Enabling both options in the build added 5,376 bytes to the executable. No extra expert storage is required.

## Hardware comparison after migration

1. Run `python3 -B tools/maya_signs263.py --maya "$maya" --require-native` and the linked CPU check. Require AVX2, FMA and F16C. Use the same executable for the [isolated plans](maya-pilot.md) `iq2v263` and `signs263`. Each compares its own candidate with the same two-table control. Both runtime switches default to off. Conflicting or invalid values leave the original dispatch in place.
2. On the first eligible call, the process checks the selected reader against ggml on twelve 2,304-element rows. Only successful single-position IQ2_XXS calls with the XS dimensions and Q8_K input are eligible. The [startup checker](maya-startup155.md) requires `ds4: signs263 mode=2` for v1 or `mode=1` for paired in the middle process. Reject a missing marker. Keep the existing IQ1_S and GPU settings fixed.
3. Bracket paired with v1 on identical CPU inputs before a live test. Record row counts, total call time and CPU package energy. Recheck the automatic selector. Then compare exact output on fixed prefixes and run A1 and B1 separately with tools. Track verified tokens per round, decode, TTFT, wall time, GPU Wh and joules per token. Keep concurrency separate. Restore both control switches and the original executable to revert.
