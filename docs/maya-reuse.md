# Maya XS expert reuse within a window

**Optimize CPU experts serving one row, even in wider windows.** Under rank131, 404,882 of 412,649 CPU groups serve one row. Only three exceed four rows, all with five picks. Widening a four-row CPU pass to eight would save just **3,433 logical bytes per evaluated row**. Resident and pulled experts account for 415,615 of the 423,561 repeat picks.

[Exact width and multiplicity counts](data/maya-reuse.csv) · [Census](../tools/maya_reuse.py) · [Tests](../tools/maya_reuse_test.py)

## Placement on the same 1,815 held windows

The archive mixes prompt and decode work without phase labels. Count **6,255 evaluated rows** once across 40 trunk layers, excluding the drafter. Verification includes rejected rows. Width alone cannot isolate decode-only bytes per verified row.

Each row picks six experts per layer. A **group** collects picks of one expert in one layer and window. All placements preserve 1,501,200 picks and 1,077,639 groups. The last four columns give logical weight MB/row in decimal units. The caps 4 and 8 limit rows sharing each weight pass.

| Placement | Lane | Groups | Picks | Singletons | Picks/group | Per pick | 4 | 8 | Once |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Recorded | Resident | 406,021 | 667,071 | 60.53% | 1.6429 | 758.103 | 474.400 | 463.287 | 461.451 |
| Recorded | Pulled | 200,275 | 347,765 | 48.92% | 1.7364 | 398.371 | 234.061 | 229.651 | 229.169 |
| Recorded | CPU | 471,343 | 486,364 | 96.93% | 1.0319 | 555.490 | 538.346 | 538.338 | 538.338 |
| rank131 | Resident | 489,179 | 807,315 | 60.33% | 1.6503 | 917.950 | 572.205 | 558.380 | 556.241 |
| rank131 | Pulled | 175,811 | 273,290 | 57.23% | 1.5545 | 313.437 | 203.147 | 201.444 | 201.265 |
| rank131 | CPU | 412,649 | 420,595 | 98.12% | 1.0193 | 480.578 | 471.455 | 471.452 | 471.452 |
| votes | Resident | 497,447 | 817,411 | 60.60% | 1.6432 | 929.379 | 581.513 | 567.740 | 565.617 |
| votes | Pulled | 173,351 | 269,247 | 57.59% | 1.5532 | 308.862 | 200.422 | 198.667 | 198.473 |
| votes | CPU | 406,841 | 414,542 | 98.15% | 1.0189 | 473.723 | 464.873 | 464.868 | 464.868 |

The archive records picks and pre-split residency. All three splits are modeled. [Plan105](../tools/maya_cache_replay.py) assumes warm misses, pulls the most repeated first and leaves the rest on CPU. Staged pulls count. Recorded flags inherit prior cache history. [Fixed 131](data/maya-retention.csv) trains on the first half. It and [causal voting](maya-policy.md) restart on the previously studied second half with empty history, 767 empty dynamic slots and one static proxy per layer.

Across lanes, one read per group costs **1,228.958 MB/row** versus **1,711.964** per pick under every placement. Host demand (CPU + pulled, once each) falls from 767.508 to 672.717 to 663.341 MB/row. Planned PCIe payload is the pulled subset, charged once regardless of later device reads.

## What the kernels can reuse

The next table shows rank131 picks/group by window width and by down-projection format. Extra bytes compare a four-row cap with one pass per group. Device combines resident and pulled.

| Subset | Rows | Resident | Pulled | CPU | Extra device MB/row | Extra CPU B/row |
|---|---:|---:|---:|---:|---:|---:|
| Width 1–6 | 5,601 | 1.5509 | 1.4629 | 1.0156 | 7.016 | 2,600 |
| Width 7–16 | 654 | 3.6311 | 2.5793 | 1.0613 | 110.592 | 10,569 |
| IQ1_S | 6,255 | 1.6513 | 1.5123 | 1.0178 | 12.741 | 2,210 |
| IQ2_XXS | 6,255 | 1.6478 | 1.6373 | 1.0223 | 5.104 | 1,223 |

- **CPU.** In `ds4_model.cu`, `serve_lane` packs up to eight remaining uses per entry after `lane_take_win`. The AVX2 loops `iq1s_rows_n` and `iq_rows_n` in `ds4_iq_cpu.cpp` take four per pass. Other dispatches can differ. The [earlier census](report-maya-gfx906.md#fixed-a1-input-replay-useful-for-profiling-not-an-engine-comparison) counted 1,611,627 four-row passes for 1,589,917 misses **before** splitting all 14,897 rows. Of the 21,710 extra passes, 21,693 belong to planned pulls, leaving 17 on CPU.
- **Device.** `moe_win_group` groups by slot after fetch. `win_experts` in `ds4_gguf.cu` passes window width to `ds4_iq.cu`. Both `gu_ne` and `dn_ne` select capacity 1, 4, 5, 6, 8 or 16, covering the whole group in one pass. A four-row cap would add 17.845 MB/row and an eight-row cap 2.317. At widths 5–6, 81.39% of device groups have one or two picks. A kernel specialized for these groups could leave larger ones intact. A uniform four-row cap would add 5,521 passes there.

With one device pass and four-row CPU passes, rank131 costs **1,228.962 logical MB/row**. This applies the window model to mixed data. Actual prompt kernels, physical traffic, cache effects, background swaps, time and quality are unmeasured. Live placement changes can alter subsequent routes.

## Reproduce

CSV columns `n1` through `n16` count groups with `m` picks. Sum `blob_bytes × n_m × ceil(m / cap)` and divide by rows counted once per width within one placement and scope. Use cap 1 for per-pick and 16 for once. Gate and up use IQ1_S. The 28 IQ1_S and 12 IQ2_XXS down layers cost 6,912,000 and 7,649,280 bytes per expert respectively. The three extra CPU passes cost `(2 × 6,912,000 + 7,649,280) / 6,255` bytes/row.

Python 3.10+ checks the public counts against the [cache](data/maya-cache-replay.csv), fixed and [policy](data/maya-policy-blocks.csv) tables. The summary includes overlapping subsets. Only the optional private replay needs NumPy and a locally supplied archive. It keeps routes and coefficients in memory.

```sh
python3 -B -S tools/maya_reuse_test.py -v
python3 -B -S tools/maya_reuse.py | cmp - docs/data/maya-reuse.csv
python3 -B -S tools/maya_reuse.py --summary
python3 -B tools/maya_reuse.py --verify "$PRIVATE_TRACE"
```
