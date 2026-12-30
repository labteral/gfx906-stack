# DeepSeek XS startup checks on a single Radeon VII

The [preparation tool](../tools/maya_prepare.py) now sets one reader for streamed experts. [Maya at the pinned revision](https://github.com/mw00/project-maya/blob/51748ca0ee993e970e7dd15f06bbac624531e102/src/ds4/ds4_model.cu) defaults to two. The previous recipe also left pinning by need and the CPU/GPU check implicit. These settings affect where the weights come from and which paths run.

## What the three saved sessions show

Each [rank131 session](maya-rounds142.md) reported 112.2 of 112.2 GB pinned, one reader, one GPU, fresh timings for 40 layers, both fixed planner classes, two cache activations, one loaded predictor table and all 40 layer markers. The pin sizes are rounded to the nearest 0.1 GB. They cannot prove that every page was pinned or tell us how much data crossed PCIe.

| Single session | Pin setup (s) | Lane setup (ms) | Host pull timeouts | Decode (tok/s) | Task result |
|---|---:|---:|---:|---:|---|
| A1 | 6.1 | 498 | 1 | 22.610 | Passed all four turns |
| B1 | 6.4 | 478 | 0 | 23.923 | Passed all five turns and file checks |
| B1 repeat | 6.7 | 457 | 0 | 25.814 | Failed, missing final newline |

**What timed out in A1.** A host reader polled for the end of a device pull for more than 200 ms. Maya then stopped waiting for that marker for later pulls. The internal lane timing lost its stream component. The message alone cannot distinguish late execution, host scheduling and delayed visibility. It does not say an expert was lost. Keep the full [client intervals](maya-stream144.md), engine decode and [energy measurements](maya-visible146.md) in the record. Do not remove the slow interval or use this session as a clean per-transfer control.

Maya compares four experts per class on one normalized input with 5,120 outputs each. All three processes printed these same summaries at the displayed precision.

| Gate / up / down | Copy bytes per expert | Bit-identical CPU/GPU outputs | Maximum absolute difference | Maximum relative to largest output |
|---|---:|---:|---:|---:|
| IQ1_S / IQ1_S / IQ1_S | 6,912,000 | 3,511 / 20,480 | 1.91e-6 | 1.85e-7 |
| IQ1_S / IQ1_S / IQ2_XXS | 7,649,280 | 3,413 / 20,480 | 1.91e-6 | 2.43e-7 |

Matching these summaries is a comparability check. Many individual FP32 values differ across lanes. Compare exact outputs separately and keep the full agent and coding acceptance tests.

The [fixed profile check](maya-static171.md) adds an optional `--fixed "$fixed"` argument. It verifies both files in the local snapshot and requires each log to name the same initial profile. The historical records predate this control.

## Reproduce the check privately

Use complete engine stderr logs, each from a fresh process. Keep the logs local. The [checker](../tools/maya_startup155.py) prints only aggregate values and predefined messages.

```sh
python3 -B tools/maya_startup155_test.py
python3 -B tools/maya_startup155.py --log "$control"
python3 -B tools/maya_startup155.py --compare "$before" "$trial" "$after"
python3 -B tools/maya_startup155.py --compare "$before" "$trial" "$after" --trial groups153
```

- A single log reports a host pull timeout as a warning. A timing comparison rejects any such warning, a reused log, a reported read or copy failure, partial pin coverage, changed pinned size, different lane summaries or an incomplete startup. A new machine can have a different memory layout. Compare matched processes on that machine.
- Use `--trial vote138` for voting windows starting at one and continuing every 256 windows with zero reported resets and skips. The vote path replaces the usual layer markers. The last marker bounds the observed prefix. A tail shorter than 256 windows can go unreported.
- Use `--trial gate143` for the extra IQ1_S gate/up capacities or `--trial groups153` for the paired IQ2_XXS down grid. The reference processes must use the ordinary dispatch. A marker proves selection at the host call site. Check completion and actual device work separately.
- For [expert grouping](maya-group261.md), `--trial parallel261` requires mode 2 and `--trial group261` requires mode 1. Each log must contain exactly one matching announcement in the trial and none in the two controls.
- For [IQ2_XXS output projections](maya-signs263.md), `--trial iq2v263` requires `ds4: signs263 mode=2` and `--trial signs263` requires `ds4: signs263 mode=1`. Require exactly one marker after setup, only in the middle process. It confirms the first eligible call passed the ggml check.
- For [static CPU copies](maya-copies231.md#isolated-maya-pilot), choose `--trial planes233-1gb` or `--trial planes233-4gb` to match the private mask. Require the exact full and mixed counts before the first ranked layer, zero skips and one marker each for gate/up and down. Both control logs must be free of copy events.
- For the [interleaved readers](maya-tile236.md#one-activation-for-gate-and-up), specify `--trial` with `tile238`, `line247`, `pack239` or `trit282` followed by `-1gb` or `-4gb`, such as `--trial trit282-1gb`. A mixed layout or mismatched budget invalidates the comparison, even if the storage totals match.
- For [earlier scale correction](maya-read286.md#native-test-and-rollback), use `--reader-plan "$out"` with `tile286`, `line286` or `trit286` and the budget suffix. Start all three processes with `--verbose` and copies enabled. The checker requires the plan's control, trial and control build IDs plus the same layout and counts throughout.
- For [conversion timing](maya-tile236.md#preparing-the-copies-with-a-table), use `tile242-1gb`, `tile242-4gb`, `pack242-1gb` or `pack242-4gb`. Every process must use the same reader, budget and private mask. The checker verifies counts and layout markers, requires table modes 0, 1, 0 and reports `copy_build_us`. Verify the mask digest locally before each launch.
- Use `--trial stage251` for the [Linux revision](maya-pair248.md#linux-build) or `--trial pair248` for the first pairing. Require readiness between streaming setup and the first ranked layer, followed by one selection per row length (2,304 and 5,120) in the same fused correction mode. Reject mismatched markers and any such marker in the control logs.
- Use `--trial share253` for [shared Q8 blocks](maya-share253.md). Require `stage251` in both controls and `share253` in the middle process, with matching fused correction across all three. Reject missing or mixed dispatch and allocation fallback.
- For the [automatic IQ2 control](maya-signs263.md#automatic-control-in-the-engine), use `--trial iq2v265`, `--trial signs265` or `--trial width265`. All three process logs need the `auto265` message. Both controls must report mode 0, width 4,096 and identical reader codes. Reject a change in the IQ1_S choice anywhere. Only `width265` allows the middle process to select different automatic IQ2_XXS readers.
- For other candidates this checks the shared setup only. Use the individual [pilot instructions](maya-pilot.md) to verify binary identity, activation and outputs. A log alone cannot prove the process identity, task, coefficient digest or absence of inherited flags.

## Changes to the common plan

| Purpose | Explicit settings |
|---|---|
| Read in place, one reader, no token-level trial switching | `MAYA_DS4_PIN_BY_NEED=1`, `DS4_STREAM_THREADS=1`, `DS4_STREAM_TOKEN_AB=0` |
| Calibrate without persisting to the model directory, compare both lanes | `DS4_LANE_CAL=none`, `DS4_LANE_CHECK=1` |
| Keep copy mode and attention output fixed | `MAYA_DS4_FLOW_COPY_DMA=0`, `DS4_ATTN_F16_OUT=0` |
| Keep draft sizing and context reuse fixed | `MAYA_DS4_DRAFT_COST=0`, `MAYA_DS4_RESTORE_TAIL_AUTO=0`, `MAYA_DS4_SFX_EXT=0`, `MAYA_DS4_SLOT_KEEP=1` |

The [build audit](../tools/maya_prepare_test.py) now checks the quoted host macro `MAYA_HIP_ARCHS="gfx906"` as well as the HIP offload target. The launchers for [149](maya-six149.md), [152](maya-live152.md) and [153](maya-groups153.md) require both. The audit accepted a local CMake database with the explicit HIP C++20 option and rejected an earlier configuration without it. Neither database represents a hardware test.

Use a new output directory for each [pilot](maya-pilot.md). To revert, leave the original environment, executable and model directory untouched and discard the isolated experiment. No driver change or live inference is part of this check.
