# Should earlier layers get more expert memory?

**Experiments 159 and 160 · DeepSeek V4.1 Flash 1214 Maya-XS.** Earlier layers spent longer in the transfer stage in two archived Radeon VII sessions. The best allocation fitted to earlier routes barely improved planned transfer volume over an even split on the final interval. With the voting predictor it also sent 138 extra expert-row assignments to the CPU. Keep the simpler even split as a candidate for an isolated test.

## Measured on Radeon VII · One session per task

![Final CPU wait and transfer time in early and late layers](img/maya-halves159.svg)

The [A1 agent](data/maya-stages-114-a1-solo.csv) and [B1 coding](data/maya-stages-114-b1-solo.csv) observations come from experiment 114. They cover **one request at a time**. Width counts positions in one verification window. The first 20 layers accounted for 53.27% of the total recorded final CPU wait in A1 and 55.23% in B1. Their shares of transfer time were 54.78% and 57.32%. These raw shares use all 852 and 1,368 decode samples.

The [matched analysis](../tools/maya_halves159.py) gives both halves the same width mix within each session. Each width from 1 to 6 gets its share of the pooled observations. Six A1 and 49 B1 observations fall outside this comparison. Times are **microseconds per sampled layer and window**. A transfer interval includes delays in getting work ready. The final CPU wait measures the exposed end of an overlapping operation.

| Session | Early / late samples | CPU wait, early / late | Ratio | Transfer, early / late | Ratio |
|---|---:|---:|---:|---:|---:|
| A1 | 435 / 411 | 101.14 / 95.55 | 1.058 | 2,204.55 / 1,702.94 | 1.295 |
| B1 | 657 / 662 | 100.78 / 86.97 | 1.159 | 2,099.09 / 1,551.19 | 1.353 |

The [per-width table](data/maya-halves159.csv) includes a sensitivity check. All 12 layers with a larger IQ2_XXS down projection in the route replay fall in the early half. Assuming the same map for 114 leaves 8 early and 20 late IQ1_S layers. The wait ratios become 1.244 and 1.197, and the transfer ratios become 1.211 and 1.326. The early and late layers can still have different numbers of misses. Neither comparison establishes a causal effect of moving memory.

## Modeled from a separate route capture · Fixed VRAM

The [capacity optimizer](../tools/maya_capacity160.py) enumerates 8–32 dynamic slots per layer. For each of three chronological prefixes it records the [cost of all 1,000 choices](data/maya-capacity160-curves.csv) with frequency over 32 windows. It uses dynamic programming separately for each expert size to minimize planned transfers, then host misses, squared distance from an even allocation and finally the ordered slot vector. It preserves 561 IQ1 and 206 IQ2 slots, **5,453,383,680 bytes** in total. For the last prefix, all 120 costs at the original allocations and at ±4 slots agree with the [earlier replay](data/maya-layer-budget.csv).

Evaluation starts with empty dynamic slots, one fixed expert and one spare per layer. Rank131 fits its score table on the prefix. [Voting](maya-policy.md) uses only preceding windows since the evaluation boundary. All alternatives see the same expert choices. The [evaluation table](data/maya-capacity160.csv) and [controls](data/maya-policy-blocks.csv) contain aggregate counts. MB are decimal. A row is a model input position, including both prompt and verification work.

| Prefix windows | Evaluation windows | Rows | Slots moved from original | Rank131 even → fitted MB/row | Voting even → fitted MB/row |
|---:|---:|---:|---:|---:|---:|
| 605 | 605–1,209 | 3,405 | 64 | 184.202 → 184.384 | 181.937 → 182.222 |
| 1,210 | 1,210–1,814 | 1,893 | 52 | 212.005 → 211.992 | 209.229 → 209.249 |
| 1,815 | 1,815–3,629 | 6,255 | 58 | 200.265 → 200.262 | 197.457 → 197.404 |

The original, even and fitted splits on the last interval have different CPU costs.

| Predictor | Split | Planned PCIe MB/row | Logical host MB/row | CPU expert-row assignments |
|---|---|---:|---:|---:|
| Rank131 | Original | 201.265 | 672.717 | 420,595 |
| Rank131 | Even | 200.265 | 669.097 | 418,143 |
| Rank131 | Fitted | 200.262 | 669.016 | 418,038 |
| Voting | Original | 198.473 | 663.341 | 414,542 |
| Voting | Even | 197.457 | 659.417 | 411,870 |
| Voting | Fitted | 197.404 | 659.534 | 412,008 |

Under voting, fitting on the first 1,815 windows reduced planned PCIe traffic by 0.027% on the remaining windows. Both earlier fits increased traffic on their evaluation intervals. The optimizer solves the frequency model on the prefix exactly. Its objective omits execution time, overlap, swaps and prompt borrowing. These windows have appeared in earlier analyses. Independent device measurements remain necessary for any claim about tok/s, quality, first output, task time or energy.

The [even161 pilot](maya-even161.md) implements the simpler allocation with the original rank131 predictor. Its controls report all 40 original capacities, reserved bytes and any space lent to the prompt path.

## Moving slots across formats

Experiment 215 asks whether layers 0–19 benefit from holding more of the larger experts. It reuses the [training curves](data/maya-capacity160-curves.csv) and the evaluation boundaries above. The comparison starts from the **fitted** allocation in experiment 160, with the same predictor on both sides. The predictor never sees future routes.

An IQ1_S expert occupies 6,912,000 bytes and one with an IQ2_XXS down projection occupies 7,649,280. Keeping the dynamic allocation exactly constant means exchanging 83 smaller slots for 75 larger ones at a time. With 8–32 slots per layer only four pairs of totals fit exactly. All three prefixes chose the previous 561 / 206 split under that constraint.

The [optimizer](../tools/maya_capacity215.py) also allows any allocation under the same 5,453,383,680-byte ceiling. It minimizes planned transfer bytes on each prefix, then logical host bytes, unused capacity and the sum of squared slot counts. Ties use a deterministic order. The fixed expert and spare in each layer stay outside this budget. Each evaluation starts with cold dynamic slots.

| Prefix windows | IQ1 / IQ2 slots | Unused bytes | Extra bytes in layers 0–19 | Rank131 PCIe MB/row | Voting PCIe MB/row |
|---:|---:|---:|---:|---:|---:|
| 605 | 530 / 234 | 92,160 | 158,883,840 | 184.384 → 184.197 | 182.222 → 181.875 |
| 1,210 | 520 / 243 | 368,640 | 144,783,360 | 211.992 → 212.574 | 209.249 → 209.849 |
| 1,815 | 530 / 234 | 92,160 | 124,323,840 | 200.262 → 200.081 | 197.404 → 197.343 |

![Early transfer savings largely cancel out in the later layers. CPU assignments increase in all six comparisons.](img/maya-capacity215.svg)

In the final 6,255 rows, Rank131 saved 1.984 MB/row in the first half and added 1.802 MB/row in the second. CPU assignments rose from 418,038 to 418,941. Voting saved 0.062 MB/row overall and added 634 CPU assignments. Both predictors increased traffic on the middle interval. The [per-layer replay](data/maya-capacity215.csv) gives little reason to change the current allocation on traffic alone. A timing-based decision needs matched measurements of exposed waits and overlapping work. These are mixed routing windows from a separate capture, with no A1 or B1 session speed or energy measurement.

## Reproduce

```sh
python3 -B tools/maya_halves159.py | cmp - docs/data/maya-halves159.csv
python3 -B tools/maya_halves159_test.py
python3 -B tools/maya_capacity160.py --verify
python3 -B tools/maya_capacity160_test.py
python3 -B tools/maya_capacity215_test.py
python3 -B tools/maya_capacity215.py --csv | cmp - docs/data/maya-capacity215.csv
```

The public checks recalculate the allocations and validate counts. Recomputing the routing decisions requires NumPy and the private original route archive.

```sh
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -B tools/maya_capacity160.py --trace "$ROUTE71" --verify
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -B tools/maya_capacity215.py --trace "$ROUTE71" --csv | cmp - docs/data/maya-capacity215.csv
```

For a fresh [observer 150](maya-sample150.md) session, run `python3 -B tools/maya_halves159.py --log "$capture"`. This mode additionally matches the scheduled pulls and inferred bytes per pull. It requires all 40 layers and a complete capture. Review the counts, exclusions, unknown sizes and small cells. Observer 150 has different timing boundaries and omits the phase label. Its reader has been tested on synthetic data. Report it separately from experiment 114.
