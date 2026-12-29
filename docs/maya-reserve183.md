# Reserving VRAM for frequent experts

**Experiment 183 · DeepSeek V4.1 Flash 1214 Maya-XS · Offline, 29 December 2026.** Keeping the most frequent experts in VRAM for a whole evaluation interval increased planned PCIe traffic and assignments to the CPU. Retain the replaceable slots for both policies.

![Cost of locking slots for experts seen frequently in an earlier prefix](img/maya-reserve183.svg)

## Same number of bytes, different use of the slots

| Ranking | Target share | Locked / replaceable | Resident picks | Planned MB per row | CPU picks | Transfers without a cache slot |
|---|---:|---:|---:|---:|---:|---:|
| Rank 131 | 0% | 0 / 767 | 53.78% | 201.265 | 420,595 | 7,389 |
| Rank 131 | 25% | 191 / 576 | 52.75% | 205.348 | 429,579 | 10,872 |
| Rank 131 | 50% | 383 / 384 | 50.55% | 213.566 | 447,635 | 23,033 |
| Voting | 0% | 0 / 767 | 54.45% | 198.473 | 414,542 | 7,478 |
| Voting | 25% | 191 / 576 | 53.42% | 202.670 | 423,747 | 11,064 |
| Voting | 50% | 383 / 384 | 51.10% | 211.450 | 443,323 | 23,492 |

The 40 layers retain the original fixed expert and spare in each layer. The experiment divides the remaining **5,453,383,680 bytes** between locked and replaceable experts. It rounds the target count down within each weight format and distributes the remaining whole slots by largest fractional remainder. The 25% and 50% cases lock 1,357,793,280 and 2,723,235,840 bytes respectively. No part of this memory is counted twice.

The first 1,815 windows supply the frequency counts, including repeated picks, and the rank 131 fit. Ties use the lower expert index. Each locked set excludes the original fixed expert. The replay gives reservations a favorable start by assuming all locked experts are already loaded for free. Replaceable slots and online history start empty. Both rankers still see the complete committed routing history. Each case evaluates the same remaining 1,815 windows with 6,255 rows and 1,501,200 expert assignments.

A locked expert helps only when requested. A slot held by an unused expert cannot accept another transfer. When no eligible slot is left, the transfer still incurs the planned bytes and uses temporary storage. The next request must fetch that expert again if it is still missing. Under rank 131 the half reservation raised these transfers from 7,389 to 23,033. The direction of the traffic change also holds separately in the 1–6 and 7–16 position bands. A position is a row of a single forward pass. These widths do not count simultaneous users.

The [starting profile](maya-static171.md) matters. The original fixed expert is the lowest index in each recorded initial set. Pinning additional experts by frequency differs from replacing that one fixed expert or adapting the ranking to [recent routes](maya-policy.md). This single sequence mixes prompt and verification work with frozen routes. There is no live change to A1 or B1, no hardware timing, energy measurement, quality check or concurrency result.

## Check the data

The [aggregate table](data/maya-reserve183.csv) contains one row per policy, percentage and observed width. The [tests](../tools/maya_reserve183_test.py) check slot and byte conservation, pick accounting, cache pressure and the two no-reservation controls against the original [replay blocks](data/maya-policy-blocks.csv). The optional [full replay](../tools/maya_reserve183.py) requires NumPy and the local route archive. The archive is private. Only aggregated counts are published.

```sh
python3 -B tools/maya_reserve183_test.py
python3 -B tools/maya_reserve183.py --trace "$archive" --csv | cmp - docs/data/maya-reserve183.csv
```
