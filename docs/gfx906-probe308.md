# DeepSeek expert kernels without a model server

**Offline experiment 308 · Radeon VII · 31 December 2026.** The new test compares three builds on identical synthetic weights. It checks outputs before accepting timings. The Linux probe and reference module build offline. The CPU stand-in passed its fault tests. **No kernel has run on a Radeon VII in this experiment.** There is no new session rate, quality score or energy result.

![Modeled blocks with useful row work for one and six active experts](img/gfx906-probe308.svg)

[Launch configurations and image digests](data/gfx906-probe308.csv) · [Python verifier](../tools/gfx906_probe.py) · [HIP launcher](../tools/gfx906_probe.cpp) · [CPU tests](../tools/gfx906_probe_test.py)

## What the comparison can distinguish

The [grid experiments](maya-grid296.md) isolate a change in the block limit on top of a modified weight reader. The added `block` reference compiles the original `ds4_iq.cu` in the pinned public Maya tree. These are separate four-slot IQ1_S projections with 5,120 embedding values and 2,304 feed-forward values.

| Projection | Original | Modified reader | Reader with revised grid | Predicted blocks with one active expert |
|---|---:|---:|---:|---:|
| Down | 300 | 240 · code294 | 300 · grid296 | 160 have work in each build |
| Gate and up | 180 | 180 · gate295 | 240 · cap297 | All have work in each build |

The table shows planned grid sizes at 60 compute units. The down trial restores the original grid size. A single expert supplies 160 down items, so a larger grid can leave more blocks with nothing to compute. Six experts supply 960 items, enough for every block to work. A gate and up group supplies 288 items. These are geometry calculations. The HIP resource query must agree with the predicted limits before the probe launches a kernel.

Each shape has capacity for 24 groups. Four shapes have six active experts with one, two, three or four positions each. A fifth mixes group sizes 1, 2, 3, 4, 2 and 4. A sixth leaves a single active expert with four positions. The probe forces the four-slot entry point even where an engine could choose a smaller specialization. Multiple positions can come from one verification window. None of the shapes represents concurrent users.

## What has been checked offline

* The original module built from a clean checkout matches the earlier Linux object by SHA-256. The probe checks both entry points, the 144-byte argument and the four-byte capacity argument. All 20 host fields agree with the pinned type and offsets. The Linux x86-64 executable links against the pinned ROCm 7.2.4 library.
* The host tests simulate allocation, launch, copies, events and release. They compute a known first row from the synthetic input and use placeholders elsewhere. They check all six shapes, the return to the original build and the complete timing order. Sixteen injected faults include damaged guard data, unwritten outputs, an altered input, differences on the last shape, a failed launch and a zero event interval.
* The CPU stand-in tests the launcher. Only a device run can test the actual kernels. The repository checks run the stand-in and verify the configuration table without loading HIP.

## Prepare and verify offline

Use the [pinned packages, sources and LLVM tools](maya-linux.md#reproduce). Reuse the two directories from the [module preparation step](gfx906-occupancy300.md#prepare-without-a-gpu). Each must contain exactly its two verified code objects. Build the original module just once in a new file outside those directories.

```sh
set -e
python3 -B tools/gfx906_probe_test.py
python3 -B tools/gfx906_probe.py --prepare-base "$out/block.co" \
  --maya "$maya" --llama "$llama" --inputs "$inputs" \
  --link-inputs "$link_inputs" --clang "$clangxx"
for family in deepseek-down deepseek-gate
do
  python3 -B tools/gfx906_probe.py --verify "$family" \
    --base "$out/block.co" --directory "$out/$family"
done
```

## Device checks after migration

Use an idle Linux test host with the intended 60-CU card, wave64 and real target `gfx906:sramecc+:xnack-`. Use the visible HIP ordinal in `device`. The [runtime requirements](gfx906-occupancy300.md#device-check-after-migration) apply. Only `--check-output` and `--time` contact the device. Run one family at a time.

```sh
family=deepseek-down
python3 -B tools/gfx906_probe.py --check-output "$family" --device "$device" \
  --base "$out/block.co" --directory "$out/$family"
```

The launcher uses six generated 6,912,000-byte blobs, signed int8 activations with FP32 scales and noncontiguous destinations. It checks 409,600 down or 184,320 gate and up FP32 values per build over the six shapes. Every active value must be finite. The first output of each entry has a known answer using grid index zero and both signs of the IQ1_S shift across the two projections. Each pass must match the first reference bit for bit. Untouched output slots and guards must retain their original bytes. The launcher checks read-only inputs and repeats the reference at the end of each shape.

For timings, replace `--check-output` with `--time`. This repeats the entire preflight before starting any timer. The CSV keeps each rotation separate. Each build appears twice in each order position over six rotations. Each device interval spans 16 launches on the same buffers. Validation follows the last launch of each batch. No CSV is emitted if any check, event or cleanup fails.

Compare the same shape against both controls. These are warm synthetic kernel times. Host submission gaps can enter the event interval. A short kernel test gives no estimate of board energy per token. For a live decision use the [isolated pilot](maya-pilot.md#measure-and-roll-back) with exact answers, tools, file bytes, TTFT, task time, continuous GPU Wh and joules per output token. Keep A1 and B1 separate. The launcher installs nothing. Exiting releases the test process and the engine configuration stays unchanged.
