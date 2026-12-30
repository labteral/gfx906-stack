# Can one RAM representation serve the CPU and GPU?

**Try the original-weight reader first.** In the last interval at widths 1–6, improving all eligible IQ1_S projections by **3.28% in rate** would match 4 GB of transfer-aware 64-byte replacements running 25% faster. The [58-byte case](#replacing-with-58-byte-records) raises the threshold to **5.81%**. Both calculations assume free conversion after transfer. The [revised Linux reader](maya-pair248.md#linux-build) keeps the original weights and GPU format. Its instruction counts do not establish its rate.

![Host coverage and extra transfer cost for 4 GB and the conversion time each interval can afford](img/maya-replace249.svg)

This is a fixed-route replay of one sequence with the original [rank131 placement](maya-balance229.md). A width counts positions, including prompt and verification work. It does not count concurrent sessions. These three chronological intervals have already informed other experiments. This comparison adds no independent agent runs, hardware timings, energy measurements or changes to the A1 and B1 results.

## Keeping or replacing a block

The [one-line reader](maya-tile236.md#one-cache-line-per-block) uses 64 bytes per 256 weights. The working pilot retains the original 50 bytes as well. If the CPU could discard the original, every selected block would cost 14 extra bytes in RAM. The GPU would then need a way to read a different format. This study charges the expanded PCIe payload and varies a hypothetical extra conversion cost on the transfer side. The GPU resident slots keep their original size.

At **4 GB** extra RAM and widths 1–6, the last interval had 70,920 layer visits and 161,389 transfers. Every row below uses the same split and visits. A CPU use means exactly one position called a selected expert on the CPU. Percentages are savings on the original modeled cost of handling missing experts.

| Selection | Experts | CPU uses | Expanded pulls | Extra PCIe | At 1× | At 1.25× | At 1.25× plus 25 µs |
|---|---:|---:|---:|---:|---:|---:|---:|
| Duplicate, CPU frequency | 511 | 44,395 | 0 | 0 | 0% | +1.165% | +1.165% |
| Replace, CPU frequency | 2,295 | 162,850 | 75,824 | 130.12 GB | −4.955% | −2.363% | −3.617% |
| Replace, price transfers | 2,282 | 124,227 | 18,475 | 32.02 GB | −1.128% | +1.650% | +1.377% |

Using raw CPU counts for replacement loses even at 2× in all three intervals. A highly used expert may also stream frequently. Accounting for that risk on earlier visits reduces the last interval's extra traffic by **98.10 GB**. The selected singleton accesses still read an extra 216.79 GB of weight payload on the CPU, versus 75.57 GB for duplicates. Logical reads can hit a cache. Neither figure measures power.

## How much extra work fits?

For each interval and budget the transfer-aware selection stays fixed. The crossover is the first whole number of additional microseconds per expanded pull that erases its advantage over keeping a duplicate. Both alternatives assume a 1.25× rate on eligible selected projections. A zero means the replacement already loses without conversion.

| Extra RAM | Earlier 1 | Earlier 2 | Last | Rate gain needed with 50-byte weights in the last interval |
|---|---:|---:|---:|---:|
| 1 GB | 59 µs | 147 µs | 116 µs | 1.39% |
| 4 GB | 12 µs | 64 µs | 44 µs | 3.28% |
| 12 GB | 0 µs | 0 µs | 0 µs | 3.68% |

At 4 GB, the original-weight reader would need 1.91%, 3.40% and 3.28% across the three intervals to match replacement, or 1.63%, 2.21% and 2.27% to match duplicates. These thresholds assume the reader covers **all** single-position IQ1_S projections. Check actual dispatch and rate on the target host. On widths 7–16 the last interval's replacement saving is only 0.237%, falling to −0.089% with 25 µs of conversion.

## Model and checks

The [CPU-only replay](#keeping-selected-experts-on-the-cpu) below also removes the expanded transfers. It changes which device executes each group and can increase the work for repeated positions.

1. Use the same [prefix and class budgets](maya-copies231.md#how-the-choices-were-made) as before. On the second half of each training prefix, count CPU singleton uses and every transfer, including staged pulls without admission. For `k` IQ1_S projections (3 full or 2 mixed), frequency scores use `k × uses`. Transfer-aware scores take the positive part of `265 × k × uses / 15 − pull_cost × extra_bytes × pulls / blob_bytes` in microseconds. The first term assumes a 1.25× rate. Freeze the selection before evaluating the interval.
2. Use `14 × 46,080 × k` extra bytes per replacement. Charge 64 bytes per block for duplicates and keep their transfers unchanged. The mixed IQ2_XXS down projection stays unchanged. Multiply only the per-expert transfer coefficient by the relative extra bytes. The fixed transfer setup and GPU tail keep their original values.
3. Charge `max(CPU − saving, transfer + extra) + GPU tail` at every visit. The CPU discount applies only to selected singleton IQ1_S projections. The baseline uses the original weight reader everywhere. No-discount cases still pay transfer costs. Evaluate in integer units of 1/74,700 µs. Search in whole microseconds for the crossover and in basis points for the minimum rate gain across all eligible projections.
4. This assumes a future replacement could handle repeated groups and prompt paths at their original cost, reconstruct exact GPU blocks, free every original and require no extra staging budget. Those are optimistic assumptions. The pilot keeps both representations. Do not remove the originals based on this replay.

The [histogram](data/maya-replace249.csv) aggregates visits by format, width band, misses, CPU uses and expanded transfers. It omits visits with neither a use nor an expanded pull. The [selections](data/maya-replace249-slots.csv) contain counts only. The [summary](data/maya-replace249-summary.csv) covers all three budgets and intervals. The checker verifies the duplicate histograms against 246, the full CPU distribution and the 229 visit counts. The tests independently calculate both sides of the overlap using rational numbers.

```sh
python3 -B tools/maya_replace249_test.py
python3 -B tools/maya_replace249.py | cmp - docs/data/maya-replace249-summary.csv
# Optional with the original private capture
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python3 -B tools/maya_replace249.py --trace "$trace" > /dev/null
```

## Replacing with 58-byte records

**Experiment 283 · Offline, 30 December.** If the [58-byte layout](maya-tile236.md#eight-ternary-weights-in-13-bits) replaced a 50-byte block, each block would add just eight bytes in RAM. At 4 GB the transfer-aware selection reaches 4,017 experts. The [working pilot](maya-tile236.md#one-activation-for-gate-and-up) holds both records for 562 experts and uses the originals for transfers. The following comparison keeps the routes and GPU assignments fixed and changes only the size and price of the copies.

![Savings on the missing-expert split and allowance for conversion at two width ranges](img/maya-replace283.svg)

In the last interval, widths 1–6 gave 70,920 visits. A positive percentage means less time in the modeled split. All three rows assume a 25% higher CPU rate on the selected single-position IQ1_S projections. The final column adds 25 µs to the transfer side for every expanded pull. The assumed rate, conversion time and savings have not been measured on the Radeon VII host.

| Selection, 4 GB | Experts | CPU uses | Expanded pulls | Extra PCIe | Saving | Saving with 25 µs |
|---|---:|---:|---:|---:|---:|---:|
| Duplicate, CPU frequency | 562 | 48,795 | 0 | 0 GB | 1.280% | 1.280% |
| Replace, CPU frequency | 4,038 | 241,641 | 108,940 | 106.53 GB | 0.200% | −1.562% |
| Replace, price transfers | 4,017 | 203,517 | 43,254 | 42.62 GB | 2.756% | 2.106% |

Pricing transfers avoids 63.90 GB compared with frequency alone. Even so, the selected CPU uses read 202.05 GB of extra weight payload, compared with 47.55 GB for duplicates. With the original CPU rate and free conversion the priced selection **adds 1.377%** to split time. A larger selection can be a net loss even if it fits comfortably in RAM. Power and energy remain unmeasured.

The table gives the first whole extra µs per expanded transfer at which the priced selection loses its advantage over duplicates, for the same 25% CPU assumption. Each column recomputes the crossover from the combined visits before rounding.

| Budget | Widths | Earlier 1 | Earlier 2 | Last |
|---|---|---:|---:|---:|
| 1 GB | 1–6 | 107 | 143 | 124 |
| 1 GB | 1–16 | 94 | 142 | 122 |
| 4 GB | 1–6 | 41 | 72 | 56 |
| 4 GB | 1–16 | 18 | 70 | 50 |
| 12 GB | 1–6 | 0 | 1 | 0 |
| 12 GB | 1–16 | 0 | 0 | 0 |

The wider visits matter most in the first interval. At 4 GB with the 25 µs charge, including them brings the priced saving down from 1.348% to **0.669%**, below the duplicate saving of **0.886%**. In the last interval the corresponding all-width values are 1.921% and 1.234%. These are three parts of the same captured sequence. Width counts positions within a call. No concurrent requests or new A1 or B1 sessions ran.

Keep the originals for the initial test. The [inverse transfer probe](maya-restore284.md) checks reconstruction of all 50 bytes, including scales. A replacement still has to cover every extra transfer, temporary buffer and repeated-position fallback. The [setup timer](maya-tile236.md#preparing-the-copies-with-a-table) measured the opposite conversion on another CPU. It cannot supply the cost here.

The [public histogram](data/maya-replace283.csv) and [selection counts](data/maya-replace283-slots.csv) reproduce both the [per-width summary](data/maya-replace283-summary.csv) and [all widths](data/maya-replace283-overall.csv). The duplicate controls must match the [281 replay](data/maya-trit281-summary.csv).

```sh
python3 -B tools/maya_replace249_test.py
python3 -B tools/maya_replace249.py --trit281 | cmp - docs/data/maya-replace283-summary.csv
python3 -B tools/maya_replace249.py --trit281 --overall | cmp - docs/data/maya-replace283-overall.csv
# Optional with the original private capture
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python3 -B tools/maya_replace249.py --trit281 --trace "$trace" > /dev/null
```

## Keeping selected experts on the CPU

**Keep transfers available for every expert.** Reserving 4 GB of selected records for CPU use alone can reduce PCIe traffic. But the apparent advantage depends on how repeated calls are priced. Some of the wider windows become much slower in the model. This alternative changes which device computes many picks and would need full task validation.

![Modeled CPU-only savings for two policies and three intervals with and without a repetition charge](img/maya-cpu250.svg)

In the last interval, the transfer-aware selection moves 51,036 picks to CPU and 26,294 to GPU across 32,974 visits at widths 1–6. That is **77,330 changed picks** for a net increase of 24,742 CPU picks. The hypothetical policy transfers 55.09 GB less over PCIe. Its serial fallback reads an extra 297.36 GB from the larger selected records alone, before accounting for different miss sets. These traffic estimates cannot predict energy or answer quality.

| 4 GB selection, last interval | Selected singleton uses | Repeated groups | Extra positions | Saving without repeat charge | Saving with serial calls | With serial calls at widths 7–16 |
|---|---:|---:|---:|---:|---:|---:|
| CPU frequency | 278,802 | 52,636 | 64,134 | −1.79% | −9.04% | −14.20% |
| Price transfers | 141,295 | 13,567 | 16,041 | +3.48% | +1.81% | −5.43% |
| Also price repeats | 106,340 | 8,491 | 10,384 | +2.65% | +1.54% | −3.61% |

Only the last column uses widths 7–16. In the first interval the serial scenario costs 6.10% more on wider windows even when pricing transfers. At widths 1–6, a 1 GB transfer-aware selection gives 0.43%, 0.86% and 0.96% savings with serial calls. Without a faster reader even its optimistic case loses in all three intervals.

The [replay](../tools/maya_cpu250.py) uses the same fixed router choices. Apply the selection to every width. Stable partitioning puts the reserved experts after all other misses. Only the leading unreserved experts may transfer. Choose a prefix at 1.25× using the original cost function with the discount for selected singleton groups. Recompute every landing and eviction. Selection by frequency and transfer price uses the exact same profiles as above. The repeat-aware rule also subtracts one original IQ1_S projection cost per extra position and selected projection on the training prefix, including previous GPU hits.

The original model prices a repeated group once. The optimistic column keeps this cost. The serial column runs each selected IQ1_S projection once per position at a hypothetical 1.25× rate. A group of `q` positions now costs `q / 1.25` times its original projection cost. Both scenarios leave mixed IQ2_XXS down work alone. In the [summary](data/maya-cpu250-summary.csv) the half and full cases instead add 50% or 100% of the original projection cost per extra position. All cost percentages denote savings against the same original split. The [counts and integer times](data/maya-cpu250.csv) use 180 units per µs. The checker reconstructs the controls from experiment 229, verifies budgets and reconciles the moves in each direction. No CPU-only setting is installed.

```sh
python3 -B tools/maya_cpu250_test.py
python3 -B tools/maya_cpu250.py | cmp - docs/data/maya-cpu250-summary.csv
# Optional private replay
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python3 -B tools/maya_cpu250.py --trace "$trace" > /dev/null
```
