# Which DeepSeek CPU calls do the tests cover?

**Offline experiment 270 · DeepSeek V4.1 Flash 1214 Maya-XS · 30 December 2026.** The three original tests always assigned four experts to the CPU. They matched the input sharing in 1.45% of calls in the final interval. Adding 15 patterns brings that to **60.87% of calls and 40.62% of CPU expert groups**. This measures how well the fixtures describe one routing capture. The larger calls are still underrepresented. We have no new speed, latency, quality or energy measurement.

![Share of calls and expert groups covered in each interval](img/maya-fan270.svg)

[Counts by pattern](data/maya-fan270.csv) · [Coverage by interval, width and down format](data/maya-fan270-summary.csv) · [Replay and audit](../tools/maya_fan270.py) · [CPU input generator](../tools/maya_banks.hpp)

## Count the inputs as well as the experts

A call is one layer visit with at least one expert assigned to the CPU. A group is one such expert, which may process several positions. Each position that uses it adds one output slot. In `fan-21`, two different experts share an input and a third uses another input. Each processes a single position. This pattern occurred 6,165 times in the final interval. The next most common pattern, `fan-1`, occurred 5,854 times. Even two calls with the same four experts and two inputs can distribute work differently, as in `fan-31` and `fan-22`.

We ranked calls where every CPU expert processes just one position, using the first two development intervals together. Sorting the input counts from largest to smallest removes position order. The 16 most frequent patterns included the existing `shared` case. We kept `distinct` and `mixed` too. In `mixed` two experts use the first input, one uses the first and second, and one uses the second and third. The tests check the actual input indices and output offsets as well as the counts.

## Final interval

The [rank131 replay](maya-share253.md#how-much-work-repeats) covers one sequence with prompt and verification work. Of 1,815 final windows, 1,773 had one to six positions, totaling 5,601 positions. Across 40 layers that gives 70,920 visits. We exclude 416 visits with no CPU work. The remaining calls used 385,740 output slots. Only 12,193 calls had exactly four CPU experts. The original cases matched 1,023 of them.

| Positions | Down projection | Calls matched / active | Coverage | Groups matched / total | Coverage |
|---|---|---:|---:|---:|---:|
| 1 | Both | 5,039 / 5,039 | 100% | 9,923 / 9,923 | 100% |
| 2–6 | Both | 37,880 / 65,465 | 57.86% | 144,371 / 369,883 | 39.03% |
| 1–6 | IQ1_S | 30,658 / 49,285 | 62.21% | 108,658 / 259,984 | 41.79% |
| 1–6 | IQ2_XXS | 12,261 / 21,219 | 57.78% | 45,636 / 119,822 | 38.09% |
| **1–6** | **Both** | **42,919 / 70,504** | **60.87%** | **154,294 / 379,806** | **40.62%** |

The 16 common patterns alone account for 42,732 calls and 153,546 groups. The table includes all 18 cases. The rows overlap. Width counts positions in the same sequence. There are no concurrent clients or separate A1 and B1 labels here. Matching a pattern ignores the expert identities, weight reuse between calls, cache state, job order and relative CPU and GPU completion times. This capture has informed other experiments. A fresh task is needed to test generalization.

## Reproduce the checks

The [resident-copy comparison](maya-read286.md#complete-cpu-calls) also exercises these patterns, with separate controls for the existing packed layout and the new decoder.

The public counts contain only aggregated frequencies. The first command checks those counts against the [CPU split](maya-balance229.md) and [input reuse](maya-share253.md) tables. The last two use the [pinned source checkouts](maya-pilot.md) and synthetic inputs. They require no GPU or model.

```sh
python3 -B tools/maya_fan270.py | cmp - docs/data/maya-fan270-summary.csv
python3 -B tools/maya_fan270_test.py
python3 -B tools/maya_calls256.py --maya "$maya" --llama "$llama" --common
python3 -B tools/maya_auto264.py --maya "$maya" --llama "$llama" --common --width 2304 --iq1-rows 1
```

Each `--common` run cycles through four schedules with four workers and one weight bank. On Apple silicon the [IQ1_S check](maya-share253.md#isolating-index-calculation) matched 38,031,360 bytes per path across five implementations and both down formats, using AVX2 emulation. The [automatic IQ2_XXS comparison](maya-signs263.md#comparing-complete-cpu-calls) matched 9,507,840 bytes per path on the Arm fallback. Both totals include scratch space and guards. Both executables cross-linked for x86-64 Linux. Native reader selection on the Xeon still needs a separate check.

For a hardware comparison after migration, add `--require-native` and check the reported reader choices. Then use `--layout fan-21` in a single paired comparison, holding format, workers, banks and schedule fixed. Check `fan-1` and `fan-3221` separately to expose small and large calls. Compare the nine brackets and package energy per call before trying the agent. The four schedules rotate in the untimed checks, so comparing their times across patterns would confound two changes. Keep the original three cases for regression tests. This changes only the CPU fixtures. The model, production binaries and defaults are unchanged.
