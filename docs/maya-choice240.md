# Should RAM copies change GPU expert placement?

**30 December 2026 · Offline experiment 240.** Keep the original split for the first [Maya CPU pilots](maya-tile236.md#one-activation-for-gate-and-up). At 4 GB, a planner that favors leaving copied experts on the CPU finds many more uses for the compact copies. Even assuming those projections run 25% faster, the extra saving is only **0.39% of modeled missing-expert cost**. If the copies run at the original rate, that planner costs **0.52% more**. The first test should measure the reader itself.

![Modeled cost relative to the original split with the same RAM copies](img/maya-choice240.svg)

This is one sequence of mixed prompt and verification work with fixed router choices. Width counts positions in a window. The replay has no concurrent requests, hardware timing, energy, TTFT, task outcome or measured tok/s. [A1 and B1 results](../README.md) remain unchanged. The earlier intervals and the last interval have been examined in previous experiments. They do not constitute fresh independent validation.

## What changes in the last interval

The following rows use 4 GB of 62-byte copies, 70,920 layer visits at widths 1 to 6 and the hypothetical 1.25× rate. Savings compare each policy with the **original split using those same copies**. The last column also shows the combined effect relative to the original reader and split.

| Transfer rule | Uses of a copy | Misses | Pulls | CPU picks | Extra saving | Combined saving |
|---|---:|---:|---:|---:|---:|---:|
| Original | 45,516 | 541,195 | 161,389 | 385,740 | 0% | 1.20% |
| Count only | 46,990 | 541,434 | 158,308 | 389,344 | 0.10% | 1.30% |
| Order only | 69,969 | 543,154 | 161,895 | 387,165 | 0.22% | 1.41% |
| Weighted scores | 53,530 | 541,817 | 158,116 | 389,880 | 0.23% | 1.43% |
| Count and order | 70,045 | 543,371 | 158,023 | 391,552 | 0.39% | 1.58% |

Changing count alone would save 0.135% with the original miss sets. Replaying all the subsequent landings brings this to 0.102%. With both count and order changed, the transfer payload falls by 24.10 GB but the extra logical CPU weight reads attributable to larger blocks rise from 66.56 to 102.39 GB. Host reads also depend on changes to the underlying work, cache hits and memory contention. The payload figures cannot determine energy use.

Count and order change the backend for **51,948 routed picks** across 25,453 visits. Counting only the difference in CPU picks would miss moves in opposite directions. CPU and GPU reductions can round differently. Even if the CPU reader alone matches bit for bit, a changed backend can alter future routing and answers.

| Block bytes | RAM | Earlier 1 | Earlier 2 | Last | Last if copies have no speed advantage |
|---|---:|---:|---:|---:|---:|
| 62 | 1 GB | +0.116% | +0.089% | +0.123% | −0.117% |
| 62 | 4 GB | +0.307% | +0.424% | +0.392% | −0.517% |
| 70 | 4 GB | +0.275% | +0.357% | +0.366% | −0.450% |
| 62 | 12 GB | +0.657% | +0.915% | +0.784% | −1.827% |

Positive numbers are extra savings from count and order. The 12 GB case is a sensitivity check. The pilots accept 1 or 4 GB only. Both layouts use the same hypothetical rates here. Their [loop estimates](maya-tile236.md) differ.

## Calculation

1. Select the same [static RAM copies](maya-copies231.md#how-the-choices-were-made) using only earlier singleton CPU assignments. Start each policy with the same static residents and empty dynamic slots. Recompute the misses and landings after every visit. Preserve the [rank131](maya-balance229.md) history, capacity, protection of current hits and cap of 16 pulls. Every policy retains normal ranking and planning above width 6. Previous decisions can still affect these wider windows.
2. Within each set of misses, highest current multiplicity always comes first. The original order then uses the learned score and recent frequency. `order` moves copied singletons behind uncovered ones. `count` keeps the original order and chooses the least expensive transfer prefix. `both` combines those changes. `weighted` also chooses a prefix, scaling positive promotion and retention scores by the fraction of CPU work remaining. It discounts eligible singletons for promotion and all copied residents for retention, since the next multiplicity is unknown.
3. For each prefix use [the original CPU, transfer and GPU coefficients](maya-balance229.md). Discount the CPU suffix only for singletons with a ready copy. A full expert discounts 265 µs of modeled CPU work, a mixed one two thirds of that because its down projection stays unchanged. At rate `r` the saving on that work is `1 − 1/r`. Charge `max(adjusted CPU, transfer) + GPU tail`. Use exact integer units of 1/180 µs and take the smaller prefix on ties. A transfer can complete without admission and still costs a pull.
4. Choose all prefixes at 1.25×. Reprice the same decisions at 0.8×, 1×, 1.25×, 1.5× and 2×. Extra savings always use the fixed split at that same rate. `would_resplit` counts visits where recalculating the prefix on that policy's own misses and order would change the original count. `local_save` sums that one-visit benefit before feedback. `count_only_local_pct` always uses the original policy's visits.

The [aggregate counts](data/maya-choice240.csv) contain no route identifiers. The [summary](data/maya-choice240-summary.csv) separates both layouts, three budgets, widths 1, 2–6, 1–6 and 7–16, and all three intervals. The [checker](../tools/maya_choice240.py) reconstructs all 108 fixed buckets from the public 229, 231 and 237 histograms. Only the private replay can reproduce individual assignments and changed cache contents.

```sh
python3 -B tools/maya_choice240_test.py
python3 -B tools/maya_choice240.py | cmp - docs/data/maya-choice240-summary.csv
# Optional with the original local capture and NumPy
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python3 -B tools/maya_choice240.py --trace "$trace" > /dev/null
```

There is no runtime switch for the replay. After migration, first compare the [isolated readers](maya-pilot.md) against their own controls at the original split. Check prefixes, tools, all four A1 answers, all five B1 answers, exact file bytes and tests. Record per-task decode, first token, elapsed time, memory pressure and joules per output token. A different transfer plan would require its own quality and energy comparison.
