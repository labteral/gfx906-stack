# DeepSeek XS · Choosing the CPU weight layout while PCIe reads from RAM

**30 December 2026 · Offline pilot 304.** Keep the selector off until the host is calibrated. At a hypothetical 40 GB/s, the 4 GB plan can skip 13,770 of 40,862 expanded reads and still serve every expert. The model saves **33.84 GB of additional logical reads**. The estimated time saving on missing experts moves from 1.52% to 1.58%. Overestimating bandwidth can make even the limited version slower than the original.

![How a fixed 40 GB/s limit and a matched limit compare across six memory bandwidths](img/maya-cap304.svg)

The [public replay](data/maya-cap304.csv) uses the same three intervals of one historical sequence as the [static copy study](maya-copies231.md). It mixes prompt and verification work. Width 1–6 counts positions in a window. None of these rows measures a session, concurrency, generation speed, quality, latency or power.

## Spending bandwidth only on useful copies

A CPU worker can read an original 50-byte IQ1_S block or a predecoded [70-byte copy](maya-read286.md#pairing-adjacent-outputs) for the same output. While that worker runs, the GPU can read different experts from host RAM. The [new overlay](../tools/maya-cap304.patch) changes which CPU representation is used. It preserves expert choice, device assignment, transfer order, VRAM and CPU placement, the original inputs and the reduction order. Only warm, single-device trunk visits with the fixed planner and ordinary CPU entries can use the limit. Other calls retain the existing selection.

The [host table](../tools/maya_cap304.hpp) is built once on the service thread. For each combination of format, CPU group count and transfer count, it computes how many expanded copies to allow. The first eligible entries in the original vector get those slots. The remaining eligible entries use original weights, even if workers process jobs in another order. Both projections see the same mask. A mixed expert has an IQ2_XXS down projection that always uses the existing reader.

The [cost model](../tools/maya_cap304.py) extends the [fixed split](maya-balance229.md) with one more lower bound. Let `n` be missing experts, `k` the number using their expanded CPU copy and `B` the assumed bandwidth in decimal MB/s, equal to bytes per microsecond.

- Baseline payload is `n × blob_bytes`, including each transfer once. The extra bytes are `k × eligible_matrices × 46,080 × (block_bytes − 50)`. There are three eligible matrices in a full expert and two in a mixed one.
- At rate `r` relative to original weights, subtract `k × eligible_matrices × (265/3) × (1 − 1/r)` microseconds from the CPU path. Keep the CPU and transfer setup costs fixed.
- The visit price is the maximum of CPU time, transfer time and combined payload divided by `B`, followed by the unchanged GPU tail. Compare against original weights under the same bandwidth constraint. This avoids charging transfers twice.
- This maximum of straight lines in `k` is convex. Stop at the first tie or increase. Using fewer copies wins a tie. Clip the result to the number actually eligible on that visit. The table covers at most 36 groups and 16 pulls. No prediction of future routes is needed.

This assumes one logical read of each matrix. Caches, read amplification, concurrent traffic, time to build copies, controller overhead and burst timing can change the result. The 76.8 GB/s point is the raw four-channel DDR4-2400 ceiling for the [original host](report-maya-gfx906.md), calculated as `4 × 2,400 million × 8 bytes/s`. The available payload bandwidth after migration is unknown.

## Results and sensitivity

The final interval has 70,920 layer visits. Using every available 70-byte copy adds 99.67 GB of logical reads over original weights. This table assumes copied projections run at 1.5×. Positive percentages save time on the modeled split. All three strategies are compared against original reads under the same bandwidth assumption.

| Available GB/s | Use every copy | Limit set for 40 GB/s | Matched limit | Groups using a copy with matched limit | Added GB with matched limit |
|---:|---:|---:|---:|---:|---:|
| 32 | −2.07% | −1.28% | +0.06% | 2,458 | 6.28 |
| 36 | +0.11% | +0.45% | +0.85% | 17,695 | 41.78 |
| 40 | +1.52% | +1.58% | +1.58% | 27,092 | 65.83 |
| 48 | +1.70% | +1.63% | +1.70% | 28,138 | 68.66 |
| 56 | +1.70% | +1.63% | +1.70% | 28,148 | 68.69 |
| 76.8 | +1.70% | +1.63% | +1.70% | 28,148 | 68.69 |

At 40 GB/s the two earlier intervals change from 1.17% to 1.20% and 1.41% to 1.53%. At 32 GB/s the fixed 40 GB/s setting loses time on 17,498 visits in the final interval. A matched setting cannot lose in this model because it can always choose zero copies. This property does not extend to an incorrect calibration or to hardware.

The CSV includes a 1 GB starting point and the 4 GB pilot limit. The 12 and 24 GB cases are analytical only. The 58 and 76-byte alternatives illustrate traffic sensitivity. The engine overlay accepts only the 70-byte layout. The extra 70-byte scenarios hold the plan at 40 GB/s and 1.5× while varying the actual modeled rate from 1× to 2×. Lower logical traffic alone cannot establish an energy saving.

## Reproduce offline

```sh
set -eu
python3 -B tools/maya_cap304_test.py
python3 -B tools/maya_cap304.py | cmp - docs/data/maya-cap304.csv
python3 -B tools/maya_cap304.py --mbps 40000 --rate-pct 150
```

The [independent C++ calculation](../tools/maya_cap304_test.cpp) enumerates all feasible counts for 486,336 cases, including splits the planner normally avoids. It also checks sparse eligibility masks. The [CPU fixture](../tools/maya_planes233.cpp) checks the real lookup on reordered entries, both expert classes, source overrides and groups with multiple positions. With address and undefined behavior sanitizers on Apple silicon it passed 37 rejected setups, 30,296 packed outputs and 3,584 fallbacks under AVX2 emulation.

Use the [pinned Linux build inputs](maya-linux.md#reproduce). If the six link packages are separate, also pass `--link-inputs`. The [linked result](data/maya-cap304-linux.csv) preserved all 33 HIP images and 4,172 descriptors. Compiling out the selector restored the exact `duo290` control binary.

```sh
set -eu
python3 -B tools/maya_planes233.py --trial cap304 --maya "$maya" --sanitize
python3 -B tools/maya_linux.py --cap304 --maya "$maya" --llama "$llama" \
    --inputs "$inputs" --clang "$clangxx" > "$work/cap304.csv"
cmp "$work/cap304.csv" docs/data/maya-cap304-linux.csv
```

## Native test and rollback

First measure [complete CPU calls](maya-read286.md#complete-cpu-calls) and [overlap with transfers](maya-balance229.md#measure-the-two-lanes-together) separately. Keep the host, threads, profile, copy mask, clock policy and input mix fixed. Use a conservative estimate of available shared bandwidth and the measured projection rate. Start at 1 GB and check memory pressure before trying 4 GB.

```sh
set -eu
gb=1
python3 -B tools/maya_prepare.py --trial cap304 --maya "$maya" --llama "$llama" --out "$out"
python3 -B tools/maya_prepare.py --verify "$out"
python3 -B tools/maya_planes233.py --trial cap304 --trace "$trace" --gb "$gb" --private-out "$mask"
```

Follow the [isolated build and controls](maya-pilot.md#build-on-a-linux-test-host). Use `--verbose` and the plan's environment in all three fresh processes. Supply the same private rank table, `DS4_TEST_PLANES233_FILE="$mask"`, `DS4_TEST_CAP304_MBPS="$mbps"` and `DS4_TEST_CAP304_RATE="$rate"`. The rate is a percent of original throughput, one of 100, 125, 150 or 200. Bandwidth is positive decimal MB/s. Missing or invalid parameters leave limiting inactive. The plan changes only `DS4_TEST_CAP304` from 0 to 1 and back to 0. Check the shared build ID, actual configuration, both projection markers and at least one bypass.

```sh
python3 -B tools/maya_startup155.py --fixed "$fixed" --reader-plan "$out" \
    --trial "cap304-${gb}gb" --cap304 "$mbps" "$rate" --compare "$before" "$candidate" "$after"
```

Require exact output parity before timing. Score single-session A1 and B1 separately with [live task checks](maya-pilot.md#measure-and-roll-back), TTFT, task time, GPU Wh and joules per token. Measure host energy separately if available. Set `DS4_TEST_CAP304=0` to restore the unlimited reader. Use the original build without CPU copies to remove the pilot entirely.
