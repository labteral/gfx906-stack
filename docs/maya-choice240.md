# Should RAM copies change GPU expert placement?

**30 December 2026 · Offline experiment 240.** Keep the original split for the first [Maya CPU pilots](maya-tile236.md#one-activation-for-gate-and-up). At 4 GB, a planner that favors leaving copied experts on the CPU finds many more uses for the compact copies. Even assuming those projections run 25% faster, the extra saving is only **0.39% of modeled missing-expert cost**. If the copies run at the original rate, that planner costs **0.52% more**. The first test should measure the reader itself.

![Modeled cost relative to the original split with the same RAM copies](img/maya-choice240.svg)

This is one sequence of mixed prompt and verification work with fixed router choices. Width counts positions in a window. The replay has no concurrent requests, hardware timing, energy, TTFT, task outcome or measured tok/s. [A1 and B1 results](../README.md) remain unchanged. The earlier intervals and the last interval have been examined in previous experiments. They do not constitute fresh independent validation.

## What changes in the last interval

For a fixed split with an expanded transfer format, see [the cost of replacing the original RAM weights](maya-replace249.md). That comparison charges every affected PCIe pull.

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

## Replacing RAM copies while keeping the GPU plan

**Offline experiment 241.** Keep the original GPU assignments and update just the secondary CPU copies. At 4 GB with compact blocks, replacing them every 32 windows made the final interval more expensive even if preparing them took zero time. Of 23,150 replacements, 8,319 never served a single eligible group and 6,540 served just one. Keep the first hardware test static.

![Frequency of replacement, unused copies and modeled cost](img/maya-refresh241.svg)

Each causal policy starts with the same earlier selection. Count singleton CPU groups after GPU placement in completed windows of width 1 to 6. Every 32, 128 or 512 such windows, compare challengers and incumbents within each size class. Swap the highest-scoring challenger with the weakest incumbent only if its lead strictly exceeds the margin. Repeat until no pair qualifies. Keep the number of copies in each class fixed. Wider windows still update GPU residency but contribute no CPU scores or savings here.

| Lookback | Margin | Added uses after losses | Rebuilds | Conversion traffic | Gross saving at 1.25× | Time available per full copy |
|---|---:|---:|---:|---:|---:|---:|
| 32 | 0 | −5,166 | 23,150 | 319.08 GB | −160.39 ms | None |
| 128 | 0 | +3,074 | 4,453 | 61.74 GB | 84.21 ms | 21 µs |
| 512 | 0 | +4,926 | 803 | 11.19 GB | 140.80 ms | 195 µs |
| 128 | 4 | +6,291 | 2,012 | 27.95 GB | 183.23 ms | 102 µs |
| 128 | 8 | +5,910 | 650 | 9.04 GB | 176.81 ms | 303 µs |
| 128 | 16 | +603 | 21 | 0.30 GB | 18.40 ms | 952 µs |

These are sums over the final interval. Every rebuild reads 50 bytes per block and writes 62 here, before allocator overhead, partial writes or eviction effects. The read traffic from using those larger copies also changes. The margin of eight adds 8.66 GB of such reads relative to the static copies. The [summary](data/maya-refresh241-summary.csv) lists these separately.

At 1.25× a full copy saves at most 53 µs per use. A visible conversion cost of 1 ms would require at least 19 uses before eviction, and more if simultaneous transfers hide some CPU work or the displaced copy would have been useful. To price all replacements, subtract the static policy's savings and divide the difference by `full builds + 2/3 × mixed builds`. This assumes a mixed copy costs two thirds as much to prepare. Negative limits indicate a loss even with free preparation. A blank limit means zero conversions. Visible cost includes any interference with the CPU or PCIe during conversion.

The margin of eight saved 0.072%, 0.207% and 0.146% of original modeled split cost **before conversion** across the three intervals. Its break-even budgets were 56, 386 and 303 µs per full copy. In contrast, accumulating scores since the start of each test with margin eight lost 16.27 ms in the first interval even with free conversion. No such rates or conversion costs have been measured on the target machine.

The [historical run 106](report-maya-gfx906.md#avx2-expert-copies) recorded 22,329 additional copies with a different layout, policy and workload. Host contention excluded that run. It motivates counting replacements and provides no timing calibration here.

The [raw aggregates](data/maya-refresh241.csv) track every replacement until eviction or the end of the interval. Rebuilding an original copy counts again. `uses_new` includes uses after such a return. `gained` and `lost` compare available copies at each use with the original fixed selection. `save125`, `save150` and `save200` are savings relative to the original reader in units of 1/180 µs. The deliberately noncausal `future128` uses the *next* interval, including the first one, and provides a coverage ceiling for policies swapping only on those boundaries. It cannot run online and does not maximize time saved under overlap.

```sh
python3 -B tools/maya_refresh241_test.py
python3 -B tools/maya_refresh241.py | cmp - docs/data/maya-refresh241-summary.csv
# Optional private replay
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python3 -B tools/maya_refresh241.py --trace "$trace" > /dev/null
```
