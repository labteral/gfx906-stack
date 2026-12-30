# Skipping unused activation rows on Radeon VII

**Offline experiment 152, 29 December 2026.** Maya allocates eight expert slots per position. DeepSeek V4.1 Flash 1214 selects six. Some of those six run on the CPU. The current grouped IQ path quantizes all eight intermediate activation rows for the final projection, including the slots the GPU will never read. The [candidate](../tools/maya-live152.patch) omits padding at launch and checks the existing device plan before touching each remaining row.

![GPU rows and active expert groups by window width](img/maya-slots.svg)

[Work counts for all available widths](data/maya-slots.csv) · [Source histograms](data/maya-reuse.csv) · [Rebuild the counts](../tools/maya_slots.py)

## How much work could this avoid?

The held [route replay](maya-reuse.md) mixes prompt and decode. Its 1,684 windows wider than one contain 6,124 evaluated positions. Apply the rank131 placement model and assume the grouped Q8_K path ran throughout. In each of 40 trunk layers, one activation row has 2,304 columns. Nine blocks of 256 threads cover it.

| Across those windows | Rows | Blocks launched | Blocks quantizing |
|---|---:|---:|---:|
| Original eight slots | 1,959,680 | 17,637,120 | 17,637,120 |
| Six slots, skip CPU assignments | 1,059,088 live | 13,227,840 | 9,531,792 |

Omitting 489,920 padded rows reduces the launch count by **25%**. The remaining grid still launches blocks for 410,672 CPU rows. Each such block exits before reading an activation or entering a barrier. Together these changes would skip quantization on **45.96% of the original rows**. This estimate covers only the intermediate Q8_K conversion. Actual prompts may use different kernels. No speed or energy gain has been measured.

The chart shows widths with at least 100 held windows. One selected expert can serve different positions in the same window. Its weights can form one group while each position still needs a distinct activation row. The second panel counts groups only in the 12 layers with IQ2_XXS down weights. A group that was already empty exits early in the original projection.

The [active-group experiment](maya-groups153.md) examines a different step, the down projection itself. Test it separately.

## What changes in HIP

The new grid has dimensions `(9, 6, T)` and keeps the original eight-slot stride in memory. All threads in a block test the same entry in the plan. Host and streamed assignments have already been merged before the grouping kernel on the same stream. The down projection indexes its quantized activations through the grouped entries. Unused rows stay untouched. There is no new scratch buffer, stream synchronization or change to expert order.

The switch requires a single-target gfx906 wave64 HIP build, widths 2–16, six picks, 5,120 hidden and 2,304 intermediate columns, IQ1_S gate/up, IQ1_S or IQ2_XXS down and Q8_K enabled. A missing plan or grouping pointer, mixed layout, per-pick CPU mask or other shape keeps the previous route.

| Linked gfx906 kernel | Original | Candidate |
|---|---:|---:|
| Static instructions | 485 | 478 |
| Branches | 46 | 47 |
| Vector / scalar registers | 10 / 17 | 10 / 22 |
| Wait sites / block barriers | 49 / 2 | 49 / 2 |
| Shared memory / spills | 64 B / 0 | 64 B / 0 |

LLVM 23.1.8 emitted one scalar 64-bit plan load followed by a uniform exit for unassigned rows. The new dependency and five additional scalar registers may cost more than the saved work. The original 79 kernel bodies matched after accounting for 12 verified constant-table displacements. The disabled object matched the control byte for byte.

## Reproduce and roll back

```sh
python3 -B tools/maya_slots.py --check
python3 -B tools/maya_live152.py --maya "$maya"
CXX="$clang" python3 -B tools/maya_live152.py --maya "$maya" \
  --inputs "$inputs" --clang "$clang" --sanitize
```

The [host harness](../tools/maya_live152.cpp) uses the source grouping and quantization bodies. A simulation of 38 windows and 398 positions covered all 64 presence masks, crossed assignments, repeated picks, high-bit addresses and signed ties. All 2,700,288 int8 values and 84,384 FP32 scale values matched on 1,172 live rows. All 2,012 skipped rows retained their sentinels. CPU address and undefined behavior sanitizers passed. These checks cannot establish GPU memory visibility or device rounding.

Use the [pilot guide](maya-pilot.md) with `--trial live152`. Only the trial defines `DS4_TEST_LIVE152=1` at compile time. Confirm `q8k_live152` runs on a grouped window. Check intermediate bytes and scales on the active rows, then compare fixed prefixes and full A1 and B1 separately. Track TTFT, total time and GPU energy alongside decode. Switch to the control executable to revert. Model files and service settings stay unchanged.

## One wave per block of 256 values

**Experiment 222 · 30 December 2026 · Offline.** The [HIP patch](../tools/maya-wave222.patch) keeps the row selection from 152. It gives each of 64 threads four consecutive FP32 inputs. Each thread loads 16 bytes, retains the original inputs for quantization and writes the four resulting bytes together. The eight copies of the scale still go to the original addresses. No additional device allocation is needed.

![Compiled instructions, waits and registers and the modeled number of active waves for the three quantizers](img/maya-wave222.svg)

The compiled [resource table](data/maya-wave222.csv) counts instruction sites. The [window replay](data/maya-slots.csv) counts 9,531,792 blocks that would quantize an active row under the same grouping assumptions as 152. Multiplying by four waves for 152 or one for 222 gives the last two bars. Both still launch 13,227,840 workgroups, including those that skip CPU assignments. Each wave now has more arithmetic per lane. Fewer independent waves can also make memory latency harder to hide on small grids.

### Keeping the first signed maximum

The sign of the first largest magnitude sets the sign of the scale. With opposite signs at equal magnitude, choosing the wrong index changes both the quantized bytes and the scale. The kernel rearranges a copy of the input registers in groups of eight lanes. Lane `l` holds positions `j + 8i` within its original 32 inputs, where `j = 4(l & 1) + ((l >> 1) & 3)` and `i` runs from 0 to 3. It compares distances 16 and 8 locally. XOR exchanges at lane distances 1, 4 and 2 then implement the original index distances 4, 2 and 1. Each comparison retains the lower original index on a tie. Finally, all lanes read the eight group winners in order. The original FP32 division, multiplication and nearest-even rounding operate on the unpermuted inputs.

The [CPU simulator](../tools/maya_live152.cpp) runs the extracted kernels and decodes each lane permutation. Across 38 synthetic windows of widths 2–16, both down formats matched the original for 2,700,288 active bytes and 84,384 FP32 scales. The 2,012 unused rows retained their sentinels. An independent check put two maxima with opposite signs in every pair of 256 positions. All 32,640 pairs and 8,355,840 output bytes matched the signed scale and nearest-even reference. AddressSanitizer and UndefinedBehaviorSanitizer passed. These checks cover finite synthetic values and CPU rounding. Model responses, device arithmetic and energy still require a physical Radeon.

### How much time would matter?

In the earlier instrumented [A1](data/maya-stages-114-a1-solo.csv) and [B1](data/maya-stages-114-b1-solo.csv) sessions, this conversion was only part of the grouping and expert interval. The table uses [decode samples](../tools/maya_stages.py) from experiment 114, one session at a time. It excludes prefill. The planner and workload differ from the route replay above.

| Task | Multi-position samples / all | Grouping and experts at widths 2–16 | All sampled layer time | Saving per multi-position sample for 1% of all time |
|---|---:|---:|---:|---:|
| A1 agent | 803 / 852 | 286.75 ms | 3,045.60 ms | 37.93 µs |
| B1 coding | 1,300 / 1,368 | 490.90 ms | 4,968.76 ms | 38.22 µs |

Divide 1% of all sampled time by the number of multi-position samples. This assumes every one of those calls qualifies and other stages stay fixed. If fewer calls qualify, each needs to save more. The counters give no isolated duration for this kernel.

### Test and rollback

The [checker](../tools/maya_live152.py) applies 152 and then 222 in a temporary source tree. With the [pinned HIP inputs](maya-linux.md) it builds the original, 152 and 222 translation units and verifies that the patched source reproduces the first two objects byte for byte with their original flags.

```sh
python3 -B tools/maya_live152.py --maya "$maya" --wave222
python3 -B tools/maya_live152.py --maya "$maya" --wave222 --sanitize
python3 -B tools/maya_live152.py --maya "$maya" --wave222 --inputs "$inputs" --clang "$clang"
```

Use `--trial wave222` in the [pilot guide](maya-pilot.md). It sets only `DS4_TEST_WAVE222=1` on the HIP trial build. Confirm a `q8k_wave222` launch with 64 threads on the expected slots. Compare with the unmodified control first, then bracket the trial with two 152 runs to isolate the wave change. Require exact active bytes, scales, expert results and fixed-prefix scores, followed by separate A1 and B1 task checks. Track decode, first payload, elapsed task time and GPU energy at matched settings. Revert by selecting the control executable. No driver change is involved.
