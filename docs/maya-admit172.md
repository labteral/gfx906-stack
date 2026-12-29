# When should a transferred expert stay in VRAM?

**29 December 2026 · CPU replay only.** The extra admission rule saved 226 planned transfers out of 173,351 (0.13%) relative to [voting](maya-policy.md). It kept the number of transfers fixed at each decision and changed only which weights remained available for later windows. The extra computation slowed the local CPU planner in all twelve paired measurements. Keep this rule in the offline replay while larger opportunities are tested on the Radeon.

![Planned bytes with voting and selective admission relative to rank 131, by width and starting layout](img/maya-admit172.svg)

The clearest difference was in the 654 rows at widths 7–16. With the original allocation, voting increased planned bytes by 0.344% relative to rank 131. Adding the rule reduced the gap to 0.003%. These widths combine prompt and verification work. The replay has no reliable split by task, turn or number of clients.

## What changes at a miss

1. Keep one fixed expert per layer and the same 767 dynamic slots across the 40 layers. The dynamic budget is 5,453,383,680 bytes. Use the existing warm split, multiplicity ordering, vote score, protected slots and victim selection.
2. Charge every scheduled transfer. A free slot takes the arriving expert. If all slots are protected, the weight stays in the staging buffer for this operation. Otherwise compare the arriving expert with the proposed victim.
3. Keep the resident expert only when its predicted advantage exceeds 0.10. The next arrival may challenge the same resident. The current operation still uses all its selected experts and there is no prefetch.
4. After the next four windows have fully completed, label which expert appeared first. Exclude equal first visits and pairs where neither returned. A decision at window `t` can affect the fit used for `t+5` at the earliest. Discard unresolved pairs at a fold boundary.

The [C++ comparison](../tools/maya_admit172.cpp) fits a small linear predictor over the last 128 completed sets of labels with a ridge penalty of 32. The 18 inputs describe window width, layer half, incoming multiplicity, first and last row membership, reuse and age of the resident, recent frequency and normalized votes for both experts, plus an intercept. No expert IDs enter the fitted coefficients. The [fixture](../tools/maya_vote138.cpp) cancels a reservation before simulating completion. The regular service and all compiled pilots are unchanged.

## Replay results

The [work table](data/maya-admit172.csv) covers the original two development intervals of 605 windows each and the following 1,815 reserved windows. State starts empty at each interval. The three 605-window blocks of the reserved interval share state. Counts include the same 6,255 rows in every reserved comparison.

| Reserved layout | MB/row voting | MB/row with rule | Fewer pulls | Fewer CPU assignments | Fewer missed groups |
|---|---:|---:|---:|---:|---:|
| Original slots, lowest initial index fixed | 198.473 | 198.209 | 226 | 766 | 936 |
| Original slots, shipped profile | 196.450 | 196.170 | 241 | 759 | 933 |
| Even slots, lowest initial index fixed | 197.457 | 197.209 | 213 | 593 | 808 |

The single candidate had to reduce pulls, bytes and CPU assignments without increasing group misses relative to **both** rank 131 and voting. It passed this screen in each development interval and on the reserved interval. In the first two intervals it saved 129 and 90 transfers over voting. The [shipped profile](maya-static171.md) and [even allocation](maya-even161.md) are sensitivity checks on the same routes. The model was unchanged for both. The fixed experts of the historical live sessions remain unknown.

In the original reserved layout, the rule admitted 159,381 transfers, declined 8,115 and found no available slot for another 5,629. All 173,125 transfers count toward traffic. Of 166,729 comparisons, 110,940 had a clear winner, 43,830 had no return, 11,467 tied and 492 ended before the observation period closed. The rule picked the earlier return 77,380 times (69.75%), compared with 76,053 (68.55%) for always admitting on **those same pairs**. These [labels](data/maya-admit172-labels.csv) describe reuse prediction. They say nothing about the correctness of a model answer.

## Cost of the decision

[All timed passes](data/maya-admit172-cpu.csv) used one Apple M1 Max CPU thread, Apple Clang 15 and C++20 with `-O3`. Each policy had one untimed pass, followed by 12 pairs with alternating order. Each pass replays all 1,815 windows with the original slots. The timed interval includes the scoring, split, reservation, bookkeeping and online fit. Input generation, fixture construction, actual weight reads and GPU work are excluded.

| Median µs per window | Voting | With admission | Median within-pair increase |
|---|---:|---:|---:|
| Wall clock | 167.17 | 178.42 | 13.88 |
| CPU thread | 167.15 | 178.41 | 13.89 |

The split model sums `max(CPU, transfer) + GPU` using the existing integer costs for each layer. Its total falls by 198,078 modeled µs, or 109.13 µs per window. The model omits live overlap and synchronization. The Mac measurements and the modeled Xeon costs cannot be subtracted to estimate a hardware gain.

## Reproduce

The first command checks the public totals against the vote, rank and profile tables. The second runs the extracted planner and synthetic checks for expiry, ties, threshold, delay and protected slots. The remaining commands need the original private route archive. Inputs stay in memory and an anonymous pipe. Only aggregate values are printed.

```sh
python3 -B tools/maya_admit172.py
python3 -B tools/maya_admit172.py --maya "$maya"
CXX=clang++ python3 -B tools/maya_admit172.py --maya "$maya" --trace "$ROUTE71" --sanitize
python3 -B tools/maya_admit172.py --maya "$maya" --trace "$ROUTE71" --timing > comparison.csv
```

The CPU replay matched the separate Python prototype on all three original intervals. A second replay with ASan and UBSan reproduced all five sets of counts. The public aggregates allow arithmetic and control checks without revealing route data.

A later hardware experiment would need a separate opt-in change, fixed profiles, the recorded vote control on both sides, and individual A1 and B1 quality checks. Compare delay to first token, total task time, sustained decode and energy per generated token. There is no new GPU result or change to the default configuration.
