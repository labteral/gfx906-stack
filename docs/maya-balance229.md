# How much can faster CPU experts or PCIe transfers change?

**Experiment 229 · DeepSeek V4.1 Flash 1214 Maya-XS · Offline, 30 December 2026.** Measure the CPU first. In the last part of the routing capture, a hypothetical 25% increase in CPU throughput lowered modeled expert cost by 13.13% with a new split. The same increase in transfer throughput saved 6.68%. Applying the corresponding planner settings at unchanged hardware speeds raised the cost by 4.53% and 6.35%.

These are estimates for one part of a layer. **The Radeon VII has no new measured speed or energy result here.** The trace combines prompt and verification work from one sequence. Window width counts positions. It says nothing about concurrent users.

![Modeled cost versus the original split and a complete replay with new placements](img/maya-balance229.svg)

## What changes in the replay

The [fixed plan](../tools/maya-plan105.patch) assigns each distinct expert missing from VRAM to the CPU or to a transfer followed by GPU computation. It freezes both per-expert coefficients. For `n` missing experts the planner tries every transfer count `s` from zero through `min(n,16)`. With warm RAM the modeled cost is `max(cpu, transfer) + s × gpu`. Each active path pays its own setup cost once. Ties favor fewer transfers.

| Down format | CPU µs/expert | CPU setup µs | Transfer µs/expert | Transfer setup µs | GPU µs/pull | Ideal transfer µs/expert |
|---|---:|---:|---:|---:|---:|---:|
| IQ1_S | 265 | 133 | 606 | 28 | 19 | 438.75 |
| IQ2_XXS | 305 | 132 | 652 | 27 | 18 | 485.55 |

The [original machine](report-maya-gfx906.md#pcie-and-vram-checks) reported 8 GT/s ×16. With [PCI-SIG's 128b/130b encoding](https://pcisig.com/sites/default/files/2026-01/PCI-SIG%20Cabling%20Webinar_FINAL.pdf#page=4), the one-way ceiling before packet overhead is `8 × 16 × 128/130 ÷ 8 = 15.754 GB/s`. The ideal case divides 6,912,000 or 7,649,280 bytes by this rate. It keeps setup and GPU cost. This optimistic limit assumes the complete expert still crosses that link. Recheck the negotiated link after any machine change.

A 25% rate improvement divides the affected per-expert time by 1.25. Setup and the GPU coefficient stay fixed. For each of 13 scenarios, the [replay](../tools/maya_balance229.py) uses the same fixed-point rank scores learned from the earlier prefix. It starts with the same cache capacity and empty dynamic slots. Every scenario has its own admissions, evictions and later misses. All current picks and the six experts per position stay fixed. CPU and PCIe can compete for RAM bandwidth on the host. The scenarios vary their rates independently and make no claim that both increases are attainable.

## Final interval, widths 1–6

Across 70,920 visits to 40 layers, the control had 541,195 distinct misses, 161,389 planned transfers, 160,401 admissions and 385,740 expert assignments to CPU rows. A single missing expert can serve several rows. The [public histogram](data/maya-balance229.csv) retains counts by interval, width band, format, policy and miss count. The control matches the [earlier replay](maya-ring217.md) in every band.

| Assumption | Original assignments | Replan each visit alone | Replan with cache updates | Planned GB | CPU assignments |
|---|---:|---:|---:|---:|---:|
| Original | 0% | 0% | 0% | 1,155.37 | 385,740 |
| CPU +25% | 8.88% | 13.64% | 13.13% | 951.72 | 422,332 |
| Transfer +25% | 1.96% | 6.40% | 6.68% | 1,365.99 | 351,916 |
| Transfer at link limit | 2.16% | 9.05% | 9.53% | 1,482.60 | 332,910 |
| Both +25% | 18.30% | 18.30% | 18.30% | 1,155.37 | 385,740 |
| CPU +50% | 11.20% | 23.71% | 22.99% | 837.80 | 443,761 |
| CPU +50%, transfer +25% | 25.01% | 27.32% | 26.95% | 988.68 | 415,958 |

Percentages are reductions in the summed split cost relative to the original rates and assignments. The middle column recalculates the best split for the original misses at each visit. The next column lets each decision affect subsequent cache contents. A faster CPU moves work back to RAM, so fewer transfers populate the cache. With the CPU +25% assumption the replay has 544,798 misses and still wins on modeled cost. With both rates up 25%, no transfer count changed in this band.

The [summary](data/maya-balance229-summary.csv) also gives the two earlier intervals, widths 1, 2–6 and 7–16 separately, slower hosts and more aggressive hypothetical rates. The CPU +25% case saved 13.31%, 13.18% and 13.13% across the three intervals at widths 1–6. Transfer +25% saved 6.72%, 6.61% and 6.68%. `settings_only_us` reprices the changed assignments and cache history at the original costs. That is the risk of tuning the numbers before measuring the hardware.

The [static copy replay](maya-copies231.md) checks how much of this CPU work a second weight layout in RAM could reach, keeping the original split fixed.

## Decision for the next isolated test

1. Measure the warm CPU and transfer times separately by format and batch size under the original plan. Use the [clock observer](maya-sample150.md#separating-two-waits-inside-fetch) in a separate run to locate waits. Check the original [CPU queue](maya-queue169.md) and [IQ1_S rows](maya-iq1-single.md) before changing assignments.
2. First test an implementation change with the planner held fixed. Only recalibrate after measuring a repeatable change in time per expert. Keep a second control with the original split. Changing which backend computes a row can alter rounding, cache contents and later routing.
3. Require matching prefixes, exact tool results, A1's four answers, B1's five answers, all file bytes and tests. Compare each task separately on fresh control, candidate and control sessions. Report TTFT, wall time, GPU Wh and joules per output token alongside decode. [Historical accepted sessions](maya-requests164.md) would need about 24.63% and 20.26% less **total decode time** at fixed output to reach 30 tok/s. A reduction in one component has a smaller end-to-end effect.

The replay leaves the weights, model binaries and deployment untouched.

## Measure the two lanes together

**Offline experiment 230, 30 December 2026.** The [optional observer](../tools/maya-cost230.patch) pairs the existing host clocks for one CPU call and its corresponding transfer. A CPU benchmark with the bus idle could overstate the CPU's contribution under load. Start by comparing the paired groups with the frozen coefficients above. A systematic delay on the CPU side calls for a different test than a late transfer or a long gap between the two.

| CSV output | Interpretation |
|---|---|
| `mean_cpu_us` | Host time inside the CPU expert call, including dispatch and worker completion |
| `mean_transfer_us` | Host time from starting the reader job until it observes the device's completion flag. Includes scheduling and polling |
| `mean_overlap_us` | Mean intersection of the two intervals, calculated separately for each visit |
| `mean_span_us` | Mean time from the first start to the last finish, including any gap. Excludes later GPU work |
| `cpu_last` and `transfer_last` | Counts of strictly later completions on paired visits. A simultaneous finish increments neither |
| `*_after_setup` | Mean lane time less the corresponding fixed setup cost, divided by entries or pulls. Negative values flag a questionable setup assumption |

The [recorder](../tools/maya_cost230.hpp) groups warm trunk visits by down format, position count (1–16), CPU entries, transferred experts and whether a CPU entry covers multiple positions. An entry covers up to eight rows. The CSV omits the per-entry estimate on reused CPU work and leaves the normalized cost of an inactive lane blank. A mean over such groups must weight each by its sample count. Width alone cannot distinguish prompt work from verification. Use one process and **one session** per task.

The service thread saves one pending observation and consumes it after the usual reader wait, before the next job overwrites its times. There are no extra clock reads or waits. Empty visits, cold or unmapped work and at most one final unfinished transfer are counted separately. The [reader](../tools/maya_cost230.py) requires a complete [startup](maya-startup155.md), both paired formats, consistent totals and a clean footer. A failed transfer, mismatched job, timeout or corrupt record invalidates the capture.

```sh
python3 -B tools/maya_cost230_test.py
python3 -B tools/maya_cost230.py --maya "$maya"
python3 -B tools/maya_cost230.py --maya "$maya" --sanitize
python3 -B tools/maya_prepare.py --trial cost230 --maya "$maya" --llama "$llama" --out "$out"
python3 -B tools/maya_prepare.py --verify "$out"
# After one complete diagnostic session on the target host
python3 -B tools/maya_cost230.py --log "$capture" > costs.csv
```

In the [isolated pilot](maya-pilot.md) the same executable runs with `DS4_TEST_COST230=0`, then `1`, then `0`. Only `1` allocates a 6.44 MiB host table and writes aggregated counters to stderr at shutdown. Keep the full process log private. Record the footer counts and check the coverage before interpreting the means. Run the [fetch clocks](maya-sample150.md#separating-two-waits-inside-fetch) separately. Neither observer tunes the planner. Use fresh runs with diagnostics disabled to qualify speed, tools, answers, latency and energy.

The [host fixture](../tools/maya_cost230.cpp) exercised both hooks with **176,830 synthetic visits and 46,986 populated groups** plus 25 separate error cases. Optimized and sanitizer checks passed, including a silent control and byte-for-byte source reversal. All 33 device images matched in the [Linux link check](data/maya-cost230-linux.csv). The timing overhead and the actual costs on the new host remain unknown.

## Reproduce

```sh
# Public aggregates and independent checks
python3 -B tools/maya_balance229_test.py
python3 -B tools/maya_balance229.py | cmp - docs/data/maya-balance229-summary.csv
python3 -B tools/charts.py --check

# Optional pinned checkout and original local route capture
python3 -B tools/maya_balance229.py --maya "$maya" > checked.csv
cmp checked.csv docs/data/maya-balance229-summary.csv
python3 -B tools/maya_balance229.py --trace "$trace" --csv | cmp - docs/data/maya-balance229.csv
```

The integer model uses 60 units per microsecond to represent every rate exactly. The [CPU fixture](../tools/maya_balance229.cpp) checks the pinned single-position function and the extracted multi-position loop over both formats. All 2,522 window decisions and 182 token masks matched in cost and transfer count. Only the optional full replay needs the original capture and NumPy.
