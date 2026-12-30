# Gate and up projections with partial expert groups

**Offline experiment 273 · DeepSeek V4.1 Flash 1214 Maya-XS · Radeon VII · 30 December 2026.** The shortest compiled path uses byte selection and stops at the last live input. Its weighted count is **188.6 instructions per interior iteration**, down from 233.5–235.4 in the original loop. This is a count of instructions along possible paths. GPU latency, energy and model quality still require a device test.

![Four combinations for the gate and up loops, with all eligible groups and the one-input subset](img/maya-step273.svg)

[Early exit patch](../tools/maya-step273.patch) · [Byte decoder](../tools/maya-perm255.patch) · [Compiled kernels](data/maya-step273.csv) · [Path counts](data/maya-step273-paths.csv) · [Weighted results](data/maya-step273-work.csv)

[Experiment 276](maya-addr276.md) reuses both early-exit builds as controls and includes the cost of preparing each group in a separate estimate.

## Where this could help

All 40 layers use [IQ1_S for both gate and up](maya-fetch-hip.md). The two projections read the same input but different weights. Each expert handles a contiguous list of active positions. A kernel with six slots can have just one active input. Previously the unrolled loop checked the remaining slots individually. Now both the calculation and output loops stop at the first unused slot. Weight access, the input row for each expert, accumulation order, wave reductions, activation, barriers and routing stay the same.

The [public counts](data/maya-pick271-work.csv) contain 605,668 GPU groups and 936,983 assignments across widths two through six. One recorded sequence mixes prompt work and verification. It has 365,896 groups with a single active position. The estimates combine both down formats because their gate and up projections use the same format. They assume the original dispatch to persistent kernels with four, five and six slots. This is one client. A one-position launch uses a separate kernel.

## Separate the two effects

| Build | Decoder | Loop | Weighted instructions | Wait sites | Branches | VGPRs at 4 / 5 / 6 slots |
|---|---|---|---:|---:|---:|---:|
| Original | Original | Check each slot | 233.5–235.4 | 14.1 | 5.5–7.5 | 74 / 76 / 78 |
| `step273` | Original | Exit early | 213.6 | 6.2 | 2.5 | 76 / 78 / 80 |
| [`perm255`](maya-perm255.md) | Byte selection | Check each slot | 208.1–210.1 | 12.7 | 5.5–7.5 | 74 / 76 / 78 |
| `perm273` | Byte selection | Exit early | 188.6 | 5.2 | 2.5 | 74 / 76 / 78 |

The added exit alone costs two vector registers. At five slots the compiler reserves a larger group of registers. With byte selection enabled the exit keeps the vector count and lowers scalar use by two registers in all three kernels. The combined build inherits the [one-position trade-off](maya-perm255.md) of byte selection. Its one-position kernel matches `perm255` byte for byte after resolving any relocated table address.

The [path analysis](maya-stop272.md) counts a return from one loop header to the next, excluding setup, the final step and activation. At 5,120 columns each of 32 logical lanes consumes five sub-blocks and returns to the header four times. Each live position contributes 16 signed dot instructions and two FP32 accumulator updates. The [verifier](../tools/maya_step273.py) checks six weight loads, three input loads per active position and eight shared table reads plus one shared index per active position. Every group contributes once to the weighted mean. Correlated branch conditions can make some paths infeasible. Fewer possible waits need not save time.

## Checks

* Both [the original decoder pair](data/maya-step273-linux.csv) and [the byte selection pair](data/maya-perm273-linux.csv) link against the same pinned objects. With the new switch disabled, the IQ object and executable match their respective controls. The linker produces four 57,162,040-byte Linux executables. All comparisons use Clang 23.1.8.
* Each pair changes three kernels. All 32 other HIP images, the seven IQ tables and all 1,442 other IQ kernels match after resolving 438 or 430 table references respectively. Host bytes outside the IQ bundle and build ID match. Neither pair spills.
* The [CPU wave simulation](../tools/maya_lane145_math.cpp) checks grouped, empty, ungrouped and fallback cases. Each exit build matched the original on 11,206,656 grouped FP32 values before reduction, including a one-slot control. Each also matched 20,480 values for empty and sparse plans and 272,384 fallback values. It counted 6,223,872 early exits over logical lanes with the same barrier counts and entry fetches. Both builds passed AddressSanitizer and UndefinedBehaviorSanitizer.
* In two deliberately incorrect copies, dropping the last input failed the exit count check and reusing the first input row failed the bitwise comparison. The simulator cannot verify device scheduling or wall time.

## Reproduce and roll back

Use [the pinned inputs](maya-linux.md) and a fresh output directory. `perm273` prepares `perm255` on both sides. The only difference within each pair is `DS4_TEST_STEP273=1` in the trial HIP build.

```sh
set -e
python3 -B tools/maya_linux_test.py
python3 -B tools/maya_step273.py | cmp - docs/data/maya-step273-work.csv
python3 -B tools/maya_lane145_math.py --maya "$maya" --step273
python3 -B tools/maya_lane145_math.py --maya "$maya" --step273 --perm255
for arm in step273 perm273; do
  python3 -B tools/maya_linux.py --"$arm" --maya "$maya" --llama "$llama" \
    --inputs "$inputs" --link-inputs "$link_inputs" --clang "$clang" > "$out/$arm.csv"
  cmp "$out/$arm.csv" "docs/data/maya-$arm-linux.csv"
  python3 -B tools/maya_prepare.py --trial "$arm" --maya "$maya" --llama "$llama" --out "$out/$arm"
  python3 -B tools/maya_prepare.py --verify "$out/$arm"
done
```

After migration, check grouped outputs at one live input and at capacity. Time the fifth slot separately. Compare the original with `step273` and with `perm255` before testing the combination against its matched control. Keep the down, CPU and routing options fixed. In [separate single-client A1 and B1 runs](maya-pilot.md#measure-and-roll-back) verify the full task, tools and files before comparing accepted tokens per round, decode, first-token latency, task time, GPU Wh and joules per token. Track concurrent requests separately. Restore the original rank 131 executable to undo both changes.
