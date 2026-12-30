# Can one RAM representation serve the CPU and GPU?

**Try the original-weight reader first.** In the last interval, improving all eligible IQ1_S projections by just **3.28% in rate** would match the modeled saving from 4 GB of carefully selected replacement records running 25% faster. The original weights would still fit the existing transfer and GPU formats. The [paired Q8 pilot](maya-pair248.md) is a way to test this threshold. Its instruction counts do not establish its rate.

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
