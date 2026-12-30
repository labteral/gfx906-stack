# Can previous routes predict the next PCIe transfer?

**Experiment 220 · DeepSeek V4.1 Flash 1214 Maya-XS.** Keep speculative copies off. Matching the six experts of individual positions can predict the next layer's needs. Most of the apparent opportunity disappears when the existing CPU and GPU assignments must stay the same.

![On-plan precision and coverage, extra PCIe traffic and potential split savings](img/maya-look220.svg)

## Predictions against Rank131

The final 1,815 windows include 5,601 rows at widths 1–6. Over all 40 layers that gives 70,920 visits and 161,389 planned pulls carrying 1,155.372 GB. Layer zero has no predecessor and stays in the denominator. Width counts positions within a **single sequence**. The mixed capture cannot provide live A1, B1 or concurrent rates.

| Prediction rule | Guesses | Needed on either device | Planned for GPU | Precision | Coverage | Extra PCIe | Split saving |
|---|---:|---:|---:|---:|---:|---:|---:|
| Row votes | 68,854 | 46,381 | 27,837 | 40.43% | 17.25% | 292.03 GB | 0.992% |
| Recent counts and rank | 68,854 | 45,822 | 30,246 | 43.93% | 18.74% | 274.81 GB | 1.061% |
| Add previous pull history | 68,854 | 45,906 | 30,482 | 44.27% | 18.89% | 273.12 GB | 1.073% |
| Support ≥ 1.5 | 13,011 | 11,481 | 9,545 | 73.36% | 5.91% | 24.86 GB | 0.285% |
| Support ≥ 2 | 4,222 | 3,855 | 3,425 | 81.12% | 2.12% | 5.73 GB | 0.103% |
| Joint filter | 6,984 | 6,431 | 5,549 | 79.45% | 3.44% | 10.35 GB | 0.165% |

Precision divides planned hits by guesses. Coverage divides them by all planned pulls. For example, with the strict filter 430 correct predictions concern CPU work and another 367 miss the route entirely. Charging one blob for each of those 797 guesses adds 5.73 GB. A predicted pull that matches the actual plan would move earlier, with no change to total bytes.

**The saving is optimistic.** For a match, remove the transfer and, if last, the associated setup cost from the link side of the [warm split estimate](maya-ring217.md). Keep the CPU assignments and GPU work unchanged. The CPU often remains on the critical path. Even this calculation assumes free prediction, spare staging, a fully hidden early copy, no contention and no time lost to wrong guesses. Board energy and TTFT require hardware measurements.

A separate sensitivity check counts a routed prediction as a free resident expert and recomputes the split for that visit only. The recent-count rule then saves 7.55% of modeled split cost, with no charge for unused guesses. This changes assignments and may change rounding. The next visit still uses the original cache and route. The result cannot establish an end-to-end speedup or equivalent quality.

The [follow-up replay](maya-lead280.md) also charges unfinished copies, updates the actual simulated cache and accounts for the time left by the preceding layer. Replanning with 4 KiB chunks saved 2.24% of modeled split time with 10.80% more link traffic. Preserving assignments reduced the saving to 0.71%.

The [native CPU implementation and paired timings](maya-lead280.md#cpu-cost-of-predicting-the-next-expert) cover the recent-count rule with bounded history and fixed assignments.

## How the CPU predictor works

For each adjacent layer pair retain up to 2,048 completed row pairs. Build a bit mask per source expert and count matches with six masks at a time. For each current position, take the eight closest rows with at least three source experts in common. Newer rows break ties. Each extra match multiplies the weight by four. Normalize to 4,096 units per position, rounding each neighbor separately. Exclude current residents and the fixed expert in the target layer.

* `V` adds the weights of neighbors whose target row used an expert. `R` multiplies each weight by the target pick's reverse rank from 6 to 1. `H` counts the corresponding support where the expert was actually transferred. `F` counts uses in the preceding 32 target windows.
* Row votes maximize `V`. Recent counts maximize `100V + 5R + 6 × 4096F`. Pull history adds `32H` to that score. Break ties by higher `R` then lower expert index.
* The three filters start from the recent-count winner. They respectively require `V` ≥ 1.5 or 2 positions of support, or `V + H` ≥ 2.5. At most one guess is made before the target layer's picks or scores are visible. Only after scoring does the predictor learn any position of the current pair.

Each evaluation interval resets the cache and neighbor history. Rank131 coefficients come from the earlier prefix. Windows of 7–16 positions contribute completed examples but issue no predictions. The two 605-window development intervals guided the rules. With support ≥ 2, precision reached 74.83% and 79.61% with 3.00% and 1.80% coverage. The final interval has appeared in earlier tests on this capture. Adding past transfers to the score improved precision there by 0.34 percentage points but reduced it slightly in both development intervals.

## Reproduce

The [aggregate data](data/maya-look220.csv) contain counts by interval, width band, format and rule. The [checker](../tools/maya_look220.py) compares every reference group with [217](data/maya-ring217.csv). The [tests](../tools/maya_look220_test.py) check all 64 membership combinations, brute-force neighbor selection across two wraps, current-window isolation, filtered subsets and corrupt totals.

```sh
python3 -B tools/maya_look220_test.py
python3 -B tools/maya_look220.py
python3 -B tools/maya_look220.py --csv | cmp - docs/data/maya-look220.csv
# Optional original trace and NumPy
python3 -B tools/maya_look220.py --trace "$trace"
```

No weights were moved. The engine is unchanged. The separate [next-router observer](maya-next184.md) needs live hidden states, and may give different predictions. Before moving any bytes, measure idle link intervals, exact destinations, CPU delays, task checks, time to first token, total time and joules per correct task separately for A1 and B1.
