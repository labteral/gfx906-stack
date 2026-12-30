# Choosing the accumulator before the expert output FMA

**Offline experiment 271 · DeepSeek V4.1 Flash 1214 Maya-XS · Radeon VII · 30 December 2026.** The six grouped down kernels have **28.7% to 36.6% fewer static instructions in the dot product loop**. All 2,912,256 live FP32 partials matched in the CPU check. Both sides of a branch contribute to the static count, even when only one executes. No device speed, task quality, latency or power result is available yet.

![Grouped down kernels on gfx906 with both types of expert output weights](img/maya-pick271.svg)

[Experiment 272](maya-stop272.md) counts paths through the original and modified loops separately for each active count. It also checks a third build that stops at the last live entry.

[HIP patch](../tools/maya-pick271.patch) · [Compiler table](data/maya-pick271.csv) · [Linux digests](data/maya-pick271-linux.csv) · [Live positions by format and capacity](data/maya-pick271-work.csv)

## How much work could use this?

In the final part of the [rank131 replay](maya-reuse.md), 1,642 windows had two to six positions. They assigned 936,983 picks to 605,668 expert groups on the GPU, including weights pulled from RAM. **365,896 groups (60.41%) served just one position.** This is a fixed replay of one sequence with prompt and verification work. It has no separate A1 or B1 labels.

The [grouped caller](https://github.com/mw00/project-maya/blob/51748ca0ee993e970e7dd15f06bbac624531e102/src/ds4/ds4_gguf.cu#L2270-L2278) passes the width of the window to [the selector](https://github.com/mw00/project-maya/blob/51748ca0ee993e970e7dd15f06bbac624531e102/src/ds4/ds4_iq.cu#L2381-L2387). With the original five- and six-position dispatch enabled, widths two through four select four slots. Widths five and six have their own kernels. A live group can use fewer slots. The test only changes paired eight-lane rows, with persistent blocks for IQ1_S and the regular grid for IQ2_XXS. The one-position launch, other capacities, gate and up, CPU execution and routing are unchanged. Confirm actual dispatch on the device.

## What changes in the loop

A lane alternates between two running sums. At 2,304 columns there are nine steps, five in the first chain and four in the second. The original source selects one of two multiply-add statements. The trial chooses the previous value first, computes one fused multiply-add, then writes the selected chain. The same signed dot product, activation scale, rounding and final addition order apply. Both versions already perform one update per active position and step.

| Down | Slots | Loop instructions | Branches | Wait sites | Fused accumulator sites | VGPRs |
|---|---:|---:|---:|---:|---:|---:|
| IQ1_S | 4 | 334 to 238 | 22 to 9 | 24 to 20 | 8 to 4 | 47 to 46 |
| IQ1_S | 5 | 401 to 269 | 28 to 11 | 30 to 25 | 10 to 5 | 60 to 58 |
| IQ1_S | 6 | 484 to 307 | 34 to 13 | 40 to 29 | 12 to 6 | 61 to 60 |
| IQ2_XXS | 4 | 337 to 240 | 22 to 9 | 24 to 19 | 8 to 4 | 47 |
| IQ2_XXS | 5 | 411 to 278 | 28 to 11 | 29 to 23 | 10 to 5 | 48 to 49 |
| IQ2_XXS | 6 | 493 to 316 | 34 to 13 | 38 to 27 | 12 to 6 | 51 |

The [loop counter](../tools/maya_dot_loop.py) follows control flow in the linked image. It finds the innermost natural loop containing every signed dot site, including paths the compiler put before the main body. The [checks](../tools/maya_pick271_test.py) cover multiple back edges, nested loops and rejected disassemblies. The control digests match the independent [reduction study](maya-fold258.md). IQ2_XXS loop counts also match the corrected [sign study](maya-sign269.md).

The new code adds three conditional selects per slot. Every pair retains the same number of signed dots, vector loads, shared reads and block barriers. Neither build spills. At IQ2_XXS capacity five the extra VGPR changes the allocation in the kernel descriptor and may reduce occupancy. At IQ1_S capacity six the allocation moves the other way. A wait site may complete immediately. Comparing actual latency by active count is important, especially with just one live position.

## Checks and rollback

The [serial harness](../tools/maya_pick271_math.cpp) runs the pinned down templates on generated weights and inputs. It compares both ordered chains with the original and the corresponding 16-lane partials, including unused slots and output guards. The 158 cases span one, two, eight, nine and ten blocks, noncontiguous entries up to slot 127, ungrouped plans, inactive slots and both formats. The trial executed 12,361,728 selected updates and matched 1,456,128 merged values before the lane reduction. Reversing the addend selection corrupted all 491,520 checked values in two full-size cases. AddressSanitizer and UndefinedBehaviorSanitizer passed. The host test serializes shared ID writes. It cannot verify wave timing or device arithmetic.

The cross-build reused the pinned control objects and recompiled `ds4_iq.cu` twice with Clang 23.1.8. The disabled object and linked control matched byte for byte. The trial executable shrank by 4,096 bytes. The changed image size shifts linked addresses. The [verifier](../tools/maya_pick271.py) therefore compares both host objects after clearing the embedded HIP payload, checks all six launch references and verifies the 32 other device images byte for byte. In the changed image all seven tables and the other 1,439 kernel bodies matched after resolving 371 table references.

Use the [pinned build inputs](maya-linux.md) and a fresh output directory.

```sh
set -e
python3 -B tools/maya_pick271_test.py
python3 -B tools/maya_pick271.py --work | cmp - docs/data/maya-pick271-work.csv
python3 -B tools/maya_pick271_math.py --maya "$maya"
CXX="$clang" python3 -B tools/maya_pick271_math.py --maya "$maya" --sanitize
python3 -B tools/maya_linux.py --pick271 --maya "$maya" --llama "$llama" \
  --inputs "$inputs" --link-inputs "$link_inputs" --clang "$clang" > "$out/pick271.csv"
cmp "$out/pick271.csv" docs/data/maya-pick271-linux.csv
python3 -B tools/maya_prepare.py --trial pick271 --maya "$maya" --llama "$llama" --out "$out/pilot"
python3 -B tools/maya_prepare.py --verify "$out/pilot"
```

After migration, run the [control, trial, control comparison](maya-pilot.md#measure-and-roll-back) with only `DS4_TEST_PICK271=1` in the trial HIP build. Start with capacity four at one and four live positions. Check both five-slot occupancy and six-slot stalls. Verify fixed prefixes, exact tool calls, files and final answers before comparing single-session decode, accepted tokens per round, time to first token, task time, GPU Wh and joules per token. Run A1 and B1 separately. Keep concurrent clients in a separate test. Revert by restoring the original executable.
