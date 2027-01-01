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

## Fault injection in the IQ2 readers

**1 January 2027 · Offline check 323.** An equality check can pass even when a test never reads the changed entry. The [CPU fixture](../tools/maya_signs263.cpp) substitutes entry zero for entry 255 in a private copy of the paired reader's table. The original ggml table stays intact. The sum of the eight magnitudes changes from 203 to 64. One block has unit scale and all input bytes equal one, so the difference cannot cancel.

| CPU replay | Deliberate fault | Local result |
|---|---|---|
| Maya paired reader, emulated AVX2 | Nine blocks × eight chunks × four fields × two signs | All 576 outputs changed by the expected amount. The zero-scale and unreferenced controls matched. |
| [Maya down projection](maya-sign269.md) | Substitute the staged entry in the packed table | Exactly 40 signed bytes changed, with both unreferenced controls intact. |
| [Qwen4 gate and up](qwen4-sign305.md) | Substitute the magnitude code, keep the sign table intact | Exactly 40 signed bytes changed, with both unreferenced controls intact. |

The [shared check](../tools/iq2_fault323.hpp) inspects every byte of the two staged readers. Five magnitudes differ in each of four fields for both signs. The two readers specialize at build time. They have no runtime fallback in this check.

The [linked x86-64 test](../tools/maya_signs263.py) runs two more processes per queue setting. Forcing the defective reader must change only nonzero singleton IQ2 projections. With the original selector active, the same private table must be reached once at initialization, zero projection rows may use the rejected reader and the full snapshot must match stock. The clean reader must still process 184,320 rows. Apple silicon runs the arithmetic emulation and the non-x86 fallback. The linked selector requires AVX2, FMA and F16C.

Run the CPU checks below plus the [Maya unpack test](../tools/maya_sign269_math.py) with `--maya "$maya"` and the [Qwen4 reader test](../tools/qwen4_sign305.py) with `--strata "$strata"`. The fault exists only in temporary test binaries. No engine switch, production table, hardware timing, power reading or live task score changes.

## Correctness and reproduction

The [CPU test](../tools/maya_signs263.cpp) checked 65,536 sign masks, 227,700 weight blocks, every finite binary16 scale encoding, 25,300 FP32 outputs and 310 guard values. All 1,821,600 integer lanes matched a separate scalar dot calculation in emulation. Changing the first field mask from `0x7f` to `0x3f` in a disposable copy failed the mask test. AddressSanitizer and UndefinedBehaviorSanitizer passed. Both Apple Clang and the MinGW compiler built x86-64 objects.

The [linked CPU check](../tools/maya_cpu_offline.py) exercises the original, disabled, existing v1, paired and conflicting-switch paths in separate processes. It compares 5,961,864 bytes per path and schedule across real Q8_K conversions and both down formats. On Apple silicon both schedules exercised the non-x86 fallback. The x86-64 test requires 184,320 selected output rows per active arm and schedule, across one, four and 15 workers. The other arms must select zero rows.

The [native Linux AVX2 run](https://github.com/labteral/gfx906-stack/actions/runs/52750435472) passed the sign masks, 25,300 FP32 outputs and both schedules with 184,320 rows per active reader in each. The runner verifies the arithmetic and dispatch. Performance on the target Xeon is still open.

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

## Comparing complete CPU calls

**Experiment 264.** The [automatic selector](https://github.com/mw00/project-maya/blob/51748ca0ee993e970e7dd15f06bbac624531e102/src/ds4/ds4_iq_cpu.cpp#L1255-L1295) benchmarks streamed weights at 4,096 values per row without a hint. Maya-XS down reads 2,304. That changes the ratio of per-row work to dot products. Whether it changes the winning reader on the Xeon is open.

The [CPU driver](../tools/maya_auto264.py) builds a temporary copy from the pinned sources. It strips inherited reader overrides and uses the original down dispatch as its first control. `--iq1-rows 1` matches the XS sessions. `--iq1-rows 0` reproduces Maya's bare HIP default. Each setting stays fixed throughout a process. Maya still chooses its readers automatically.

The [test adapter](../tools/maya_auto264_probe.cpp) varies only the IQ2_XXS streaming calibration width. The default uses 32 rows of 16 blocks. The alternate uses 56 rows of nine blocks. On x86 the adapter checks the allocated stride against the reading stride and counts five single-position reference passes. Both candidate readers must pass the original arithmetic check at 2,304 values.

Each process calibrates once. The [fixture](../tools/maya_auto264.cpp) runs the full CPU expert call with generated data, including both Q8 conversions, gate, up, activation, worker waits and down. All three choices must match, including intermediate arrays, padding and guard rows. Only the single-position groups may switch readers. In the mixed case two groups stay on the original path. Every position belongs to one sequence.

| Inputs and schedule | Positions per expert | Workers | Banks | Jobs in one pass | Eligible rows per candidate on x86 | Bytes compared per path |
|---|---|---:|---:|---:|---:|---:|
| Shared, serial | 1, 1, 1, 1 | 15 | 4 | 1,872 | 81,920 | 2,314,240 |
| Distinct, tickets | 1, 1, 1, 1 | 1 | 1 | 472 | 20,480 | 578,560 |
| Mixed, parallel | 1, 1, 2, 2 | 4 | 1 | 464 | 10,240 | 678,912 |
| Shared, split | 1, 1, 1, 1 | 4 | 1 | 468 | 20,480 | 578,560 |

One bank contains 30,597,120 weight bytes. Four banks rotate through 122,388,480 bytes. On Apple silicon both widths passed the fallback checks, 8,300,544 bytes per path for each IQ1_S setting. Flipping one bit in a disposable copy stopped the test before it returned any output. The x86-64 Linux executable cross-linked with 40 CPU library objects and no GPU runtime. Cross-linking gives no timing result.

The [native Linux run](https://github.com/labteral/gfx906-stack/actions/runs/52753828987) passed all 16 combinations, comparing 16,601,088 bytes per path. That runner reported IQ1 `fast-3` and IQ2 `v3` at both widths in every case. The calibration change alone did not alter its reported choices. The target Xeon has its own calibration.

The [input sharing study](maya-fan270.md) adds `--common` to check 16 frequent layouts at one calibration width. To compare two readers at a specific group count, select a layout such as `--layout fan-21`. Two of its three experts share an input.

### Measuring on an idle Xeon

Use the [pinned sources](maya-linux.md). The first command checks the table without collecting performance samples. Each later invocation times one comparison. Use the same CPU affinity and memory placement on every run.

```sh
set -e
python3 -B tools/maya_auto264.py --maya "$maya" --llama "$llama" --require-native --matrix
for width in 4096 2304; do
  for pair in iq2v263 signs263 paired-v1; do
    python3 -B tools/maya_auto264.py --maya "$maya" --llama "$llama" \
      --require-native --iq1-rows 1 --width "$width" --run-native "$pair" \
      --layout shared --workers 15 --banks 4 --passes 64 \
      > "$out/iq2-$width-$pair.csv"
  done
done
```

The first two comparisons bracket each candidate with the automatic choice. The last brackets the paired reader with v1. The CSV records the first IQ1_S and IQ2_XXS branches for single-position calls, the requested width and both executable and output hashes. `native` means Maya delegated to its native CPU layer. Inspect the selected branches before comparing separate processes. If automatic already selects v1, the first bracket tests dispatch overhead.

Each of the nine brackets uses control, candidate, control. Calls rotate through resident banks. The driver checks every bank before timing and the final call of each arm afterwards. It withholds the gain above 3% spread and requires seven wins and over 3% median throughput gain against the faster adjacent controls. Optional `--rapl-zone N` uses the [same package checks](maya-share253.md#timing-complete-cpu-calls) and reads energy outside each timed interval. Leave the option out if no matching package counter is readable. CPU joules exclude the GPU. Timing a CPU call cannot establish a change in session speed.

The test leaves no changes in Maya, activation settings or power limits. The alternate calibration width exists only in this test executable.

## Automatic control in the engine

**Experiment 265.** The [engine patch](../tools/maya-auto265.patch) keeps `DS4_IQ1S_ROWS=1` and allows Maya to choose its CPU readers. Every process in a comparison uses the same executable. The reference reports its actual choices. There are three independent tests.

| Pilot | Reference | Middle process | Expected mode |
|---|---|---|---:|
| `width265` | Automatic, 4,096 columns | Calibrate streamed IQ2_XXS at 2,304 columns | 3 |
| `iq2v265` | Automatic, 4,096 columns | Use Maya v1 on eligible single-position down work | 1 |
| `signs265` | Automatic, 4,096 columns | Use paired Q8 halves on the same work | 2 |

Use the [preparation procedure](maya-pilot.md) and add just one of these plans. They set `DS4_TEST_AUDIT265=1` to record the first eligible call. All three options off gives mode 0. An absent audit switch, a malformed or conflicting choice, an inherited reader override or an unsupported CPU leaves Maya's original dispatch in place without a valid trial marker. Revert with the control environment. Return to the unmodified executable and environment to remove instrumentation.

The [startup checker](maya-startup155.md) reads one marker per process. `gate` reports IQ1_S on one position. `down` reports the underlying automatic IQ2_XXS choices at one, two and five positions. For IQ2, codes 0–6 denote native CPU, two tables, one table, v1, v2, v3 and fast rows. For IQ1, 0 denotes the native CPU layer, 1–4 the regular forms with FMA settings 0–3, and 5–8 the fast forms with the same four settings. Both controls must agree on every code. Only a width change can alter the middle process's automatic IQ2 choices. If `width265` chooses the same readers, it has no demonstrated dispatch benefit. Check startup time separately.

```sh
python3 -B tools/maya_linux.py --signs265 --maya "$maya" --llama "$llama" \
  --inputs "$inputs" --link-inputs "$libs" --clang "$clang" > "$out/automatic.csv"
cmp "$out/automatic.csv" docs/data/maya-signs265-linux.csv
python3 -B tools/maya_prepare.py --trial signs265 --maya "$maya" --llama "$llama" --out "$out/pilot"
python3 -B tools/maya_prepare.py --verify "$out/pilot"
# After three fresh runs on the target, keep the full logs private.
python3 -B tools/maya_startup155.py --trial signs265 --compare "$before" "$trial" "$after"
```

**Offline evidence.** The [Linux link](data/maya-signs265-linux.csv) was byte-identical across the three automatic trials. It added 7,384 bytes and kept all 33 HIP images identical to the control. The CPU object built with the patch disabled matched the original. The [linked host check](../tools/maya_auto265.py) compares 5,961,864 bytes per setting through two schedulers. All ten settings passed on the non-x86 fallback. The x86 check additionally requires 184,320 eligible rows per active option and zero for rejected options per scheduler. Hardware throughput, first response, task quality and energy remain open.

The [native Linux comparison](https://github.com/labteral/gfx906-stack/actions/runs/52755042520) passed all ten settings with both queues. Each path compared 5,961,864 bytes. This confirms the output and selection checks on that x86 runner. Target Xeon performance remains open.

## Checking the AVX2 selector on a wider x86 host

**Experiment 268.** The Linux runner for experiment 264 chose IQ2 v3 and fast IQ1_S. The Xeon E5-2697 v4 cannot select those paths. In the [pinned selector](https://github.com/mw00/project-maya/blob/51748ca0ee993e970e7dd15f06bbac624531e102/src/ds4/ds4_iq_cpu.cpp#L1665-L1692), IQ2 v2 needs AVX-VNNI and v3 needs additional AVX-512 features. Forcing `DS4_IQ_OWN=1` would bypass the calibration we want to check.

The [host-only test](../tools/maya_cap268.py) repeats the matrix in fresh x86 processes after hiding AVX-512 and VNNI from Maya's IQ selector. It preserves the host's actual AVX2, FMA, F16C and BMI2 detection. It checks every output against the unrestricted run. The same check covers the control and three valid engine options under both schedulers. Each limited process must confirm the feature mask. The automatic IQ2 reader must stay the same at one, two and five positions with this mask.

```sh
python3 -B tools/maya_cpu_offline.py --maya "$maya" --native "$llama"
```

Only the temporary comparison sources contain this switch. The engine, ggml and the timed benchmark remain unchanged. CPU libraries can still use their own instruction selection. This exercises the decision logic on a wider host. It cannot reproduce the Xeon's timings, cache behavior or choice of fastest reader. Both comparison executables cross-linked for x86-64 Linux. The local Arm run exercises only the fallback.

The [Linux x86-64 check](https://github.com/labteral/gfx906-stack/actions/runs/52759736893) chose IQ2 v1 in all 16 capped whole-call cases. Across both calibration widths, the outputs matched the unrestricted paths. The engine comparison also passed 14 settings with each queue, including four capped settings and 5,961,864 checked bytes per path. The choice on the Xeon remains an open measurement.

## Hardware comparison after migration

1. Run `python3 -B tools/maya_signs263.py --maya "$maya" --require-native` and the linked CPU check. Require AVX2, FMA and F16C. Use the same executable for the [isolated plans](maya-pilot.md) `iq2v263` and `signs263`. Each compares its own candidate with the same two-table control. Both runtime switches default to off. Conflicting or invalid values leave the original dispatch in place.
2. On the first eligible call, the process checks the selected reader against ggml on twelve 2,304-element rows. Only successful single-position IQ2_XXS calls with the XS dimensions and Q8_K input are eligible. The [startup checker](maya-startup155.md) requires `ds4: signs263 mode=2` for v1 or `mode=1` for paired in the middle process. Reject a missing marker. Keep the existing IQ1_S and GPU settings fixed.
3. Bracket paired with v1 on identical CPU inputs before a live test. Record row counts, total call time and CPU package energy. Recheck the automatic selector. Then compare exact output on fixed prefixes and run A1 and B1 separately with tools. Track verified tokens per round, decode, TTFT, wall time, GPU Wh and joules per token. Keep concurrency separate. Restore both control switches and the original executable to revert.
