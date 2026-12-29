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
