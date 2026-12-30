# Stop after the last active position in a DeepSeek expert group

**Offline experiment 272 · DeepSeek V4.1 Flash 1214 Maya-XS · Radeon VII · 30 December 2026.** An expert assigned four positions of capacity may receive only one input. Ending the loop there cuts the branch count to two for that case. The four selected kernels cover **551,257 of 605,668 GPU groups** in one recorded sequence at widths two through six. The CPU check matched all 3,624,960 live FP32 partials. Device speed, power and agent quality remain open.

![Path estimates by group, with one active position shown separately](img/maya-stop272.svg)

[Experiment 273](maya-step273.md) applies the same path analysis to the two input projections. Their gate and up weights use IQ1_S in every layer.

[Experiment 293](maya-down293.md) keeps this exit and compares two IQ1_S tables and shared activation addresses in the output projection.

[HIP patch](../tools/maya-stop272.patch) · [Compiler counts](data/maya-stop272.csv) · [Paths by live count](data/maya-stop272-paths.csv) · [Weighted ranges](data/maya-stop272-work.csv) · [Linked binary digests](data/maya-stop272-linux.csv)

## Why count live positions?

The [original table](data/maya-pick271-work.csv) describes a single sequence that mixes prompt work and verification. Each group represents one expert on the GPU. Its live count is the number of input positions that chose that expert. Capacity is the maximum the kernel handles in a pass. Neither quantity counts clients. The distribution is conditional on the [original dispatch](maya-pick271.md) and carries no A1 or B1 labels.

Of the 551,257 eligible groups, 338,991 had one live position (61.5%). The four kernels cover 838,128 of 936,983 assignments (89.4%). The trial keeps the capacity, routing, grouping, weights, shared table and two block barriers. It caches the first entry after the group publishes its indices and reloads that entry on every pass. The loop ends at the first inactive slot. The final reduction and store use the same end condition.

The [pinned dispatcher](https://github.com/mw00/project-maya/blob/51748ca0ee993e970e7dd15f06bbac624531e102/src/ds4/ds4_iq.cu#L3093-L3101) requires complete 256-value blocks for both formats. Eight lanes each consume 32 values in each step, so the loop can advance by whole blocks with a common end test. Each lane still visits the same weights in the same order. The trial includes the [accumulator selection from experiment 271](maya-pick271.md) within its own patch. Apply one patch at a time.

## What changes in the compiled code?

| Format | Slots | Active | Original instructions | Select addend | Exit early | Original branches | Exit early branches |
|---|---:|---:|---:|---:|---:|---:|---:|
| IQ1_S | 4 | 1 | 142–158 | 138–140 | 121 | 7–8 | 2 |
| IQ1_S | 5 | 1 | 139–157 | 135–137 | 112 | 8–9 | 2 |
| IQ1_S | 6 | 1 | 144–164 | 139–141 | 112 | 9–10 | 2 |
| IQ2_XXS | 4 | 1 | 145–161 | 140–142 | 124 | 7–8 | 2 |

The [control flow analysis](../tools/maya_dot_loop.py) follows direct branches within the smallest natural loop containing every signed dot site. It counts an interior iteration from the loop header through a return to that header. The analysis excludes setup, the last iteration, the lane reduction and stores. It rejects inner cycles and unknown branch targets. At 2,304 columns the loop takes nine steps, eight with a return to the header.

For `n` live inputs the [verifier](../tools/maya_pick271.py) retains paths with `8n` signed dot instructions and `n` FP32 accumulator updates. It checks every retained path for `3 + 3n` vector loads. Caching the first index moves one shared read outside the loop. Each remaining path has `3 + n` shared reads in the trial. A signature is a distinct combination of instruction, branch, wait, arithmetic and load counts. All 19 eligible format, capacity and live-count combinations have one signature each after the change.

The analysis can include impossible paths because it does not evaluate correlated branch predicates. The [weighted table](../tools/maya_stop272.py) averages each lower and upper bound separately using observed group frequencies. Each group gets the same weight per occurrence. On that mix, the original uses 161.6–186.3 instructions per interior iteration. Selection alone uses 154.0–156.0. Early exit uses 137.1. The corresponding counts of wait sites are 10.6–10.8, 10.1 and 6.3. A wait can find all operands ready. These counts give no cycle, energy or token rate estimate.

## Why restrict the patch?

| Format | Slots | VGPRs before and after | SGPRs before and after | Code bytes before and after |
|---|---:|---:|---:|---:|
| IQ1_S | 4 | 47 / 47 | 66 / 64 | 3,432 / 3,076 |
| IQ1_S | 5 | 60 / 60 | 68 / 66 | 3,956 / 3,444 |
| IQ1_S | 6 | 61 / 62 | 70 / 68 | 4,512 / 3,812 |
| IQ2_XXS | 4 | 47 / 45 | 44 / 41 | 3,292 / 2,924 |

The four kernels keep their existing register allocation in the descriptors, use the same shared memory and have no spills. In isolated compiler probes, extending early exit to IQ2_XXS at five and six slots raised VGPR use from 48 and 51 to 59 and 61. The full trial leaves both kernels unchanged. It also leaves all single-position launches, gate/up kernels and CPU code unchanged.

## Correctness and reproduction

The [serial harness](../tools/maya_pick271_math.cpp) checks 188 cases including full 5,120 by 2,304 shapes, unused slots, ungrouped plans and up to three successive passes over noncontiguous entries. It checks the ordered partials against the original eight-lane and 16-lane paths. The selected code executed 9,901,056 updates. All 1,812,480 pre-reduction sums matched. Deliberately reusing the first entry for the second input changed 163,840 results. AddressSanitizer and UndefinedBehaviorSanitizer passed. Serial execution cannot validate device synchronization.

The cross-build reused the other pinned objects and compiled the IQ unit with the switch enabled and disabled using Clang 23.1.8. The disabled object and linked control matched the original bytes. Both executables occupy 57,162,040 bytes. Outside the IQ bundle and GNU build ID their bytes match. All 32 other HIP images match. Within the changed image the tables and 1,441 remaining kernels match after resolving 373 table references. The verifier checks the launch references and the registered kernel descriptors.

Use the [pinned inputs](maya-linux.md) and an empty output directory. Both link checks verify their own part of the path table.

```sh
set -e
python3 -B tools/maya_pick271_test.py
python3 -B tools/maya_stop272.py | cmp - docs/data/maya-stop272-work.csv
python3 -B tools/maya_pick271_math.py --maya "$maya" --stop272
CXX="$clang" python3 -B tools/maya_pick271_math.py --maya "$maya" --stop272 --sanitize
for arm in pick271 stop272; do
  python3 -B tools/maya_linux.py --"$arm" --maya "$maya" --llama "$llama" \
    --inputs "$inputs" --link-inputs "$link_inputs" --clang "$clang" > "$out/$arm.csv"
  cmp "$out/$arm.csv" "docs/data/maya-$arm-linux.csv"
done
python3 -B tools/maya_prepare.py --trial stop272 --maya "$maya" --llama "$llama" --out "$out/pilot"
python3 -B tools/maya_prepare.py --verify "$out/pilot"
```

After migration, run [control, trial, control](maya-pilot.md#measure-and-roll-back) with only `DS4_TEST_STOP272=1` added to the trial HIP build. Time one active position and a full group separately. Compare the four-slot cases first and check the sixth slot for occupancy. Require identical fixed-prefix results and verified tools, answers and files. Measure A1 and B1 separately with a single client, recording accepted tokens per round, decode rate, time to first token, task time, GPU Wh and joules per token. Keep concurrency separate. Restore the original binary to roll back.
