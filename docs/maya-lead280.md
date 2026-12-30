# Can an expert copy fit before the next layer?

**Keep speculative copies off.** In this DeepSeek V4.1 Flash 1214 Maya-XS simulation, sending a whole expert whenever a guess was available increased the modeled CPU and transfer time in all three intervals. Using spare link time for a partial copy kept the original assignments and saved 0.71% of that phase in the last interval. Replanning the assignments saved 2.24% but changed the device for 23,934 picks. Neither result qualifies a faster agent.

![Modeled split time, extra PCIe traffic, early copies and picks changing device](img/maya-lead280.svg)

## How much work moves?

The last interval contains 5,601 positions at widths 1–6, or 70,920 visits across 40 layers. The first layer has no predictor and remains in the total. Rank131 assigned 385,740 picks to the CPU and requested 161,389 PCIe transfers totaling 1,155.372 GB. Its warm split estimate was 120.708 seconds. This is one mixed sequence. Width counts positions within a window. The capture cannot separate A1 from B1, measure task time, show tool correctness, or establish concurrent throughput.

| Policy | First interval | Second interval | Last interval | Unused early GB | Extra PCIe | Margin per copy |
|---|---:|---:|---:|---:|---:|---:|
| Same split, matrices | −0.46% | −0.54% | −0.54% | 77.71 | +6.73% | 17.38 µs |
| Same split, 4 KiB | −0.60% | −0.71% | −0.71% | 116.60 | +10.09% | 16.15 µs |
| Whole expert, any gap | +0.59% | +0.54% | +0.48% | 164.00 | +14.07% | −8.40 µs |
| Whole expert, at least 400 µs | −1.10% | −1.29% | −1.32% | 36.52 | +6.65% | 94.65 µs |
| Same gap, scratch only | −0.73% | −0.90% | −0.87% | 36.13 | +7.17% | 61.87 µs |
| Replan, matrices | −1.25% | −1.41% | −1.45% | 40.12 | +7.23% | 59.14 µs |
| Replan, 4 KiB | −1.83% | −2.16% | −2.24% | 57.65 | +10.80% | 59.05 µs |
| Replan, 4 KiB with support filter | −1.27% | −1.36% | −1.39% | 19.66 | +5.45% | 74.84 µs |

The first three columns are changes in modeled split time relative to the control in each interval. Negative values mean less time. The remaining columns refer to the last interval. A copy is one early submission of a whole or partial expert. Its margin is the modeled time saved divided by **all** early submissions, including wrong guesses. Prediction, synchronization, memory contention and any extra device copy must jointly fit within that margin. Costs incurred on visits without a copy reduce the budget further.

With 4 KiB chunks and replanning, 30,395 of 45,705 guesses matched a nonresident routed expert and 25,897 contributed bytes to a transfer. Of 148.97 GB sent early, 57.65 GB went unused. Total traffic rose to 1,280.19 GB. Over 18,336 visits, 17,456 picks shifted to the GPU and 6,478 to the CPU. At width one alone, the time estimate fell by 2.75% while traffic rose 20.04%. At widths 2–6 it fell 2.22% with 10.53% more traffic.

Changed cache contents also affected 141 picks in widths 7–16, where every rule disabled early copies. Including those windows reduces the estimated saving to 2.07%. Device changes can affect rounding, future routing and answers. The replay holds routing fixed.

## What the simulation charges

[Experiment 220](maya-look220.md) used the original plan throughout. Its separate 7.55% sensitivity treated a successful guess as a free resident for one visit. [This replay](../tools/maya_lead280.py) updates each policy's cache after every visit, includes GPU work for each transferred expert and carries unfinished copies into the next split.

1. Compute the previous layer's CPU time remaining after its link work, floored at zero. This is the entire assumed opportunity in the same window. No GPU tail, inter-layer delay or time from other windows is added. A partial credit that leaves the CPU as the bottleneck can still free the link for the next layer. The available time is modeled, never sampled.
2. Use the [recent-count predictor](maya-look220.md#how-the-cpu-predictor-works) on completed adjacent-layer pairs. Exclude current residents and the static expert. The optional support filter requires one position of weighted votes. History and dynamic slots reset at each interval. Rank coefficients use the preceding prefix. The same historical capture informed earlier experiments.
3. Charge setup plus transfer time for the speculative bytes. The two formats cost 28 + 606 µs and 27 + 652 µs per whole expert. A 400 µs threshold can leave unfinished work. Charge this debt even when the guess misses. Matrix prefixes take the gate, then up, then down as space permits. The first two together cost 432 or 420 µs. The 4 KiB rule sends the largest aligned prefix that fits, or the whole expert when possible.
4. After routing, price each allowed split with up to 16 transfers. The CPU cost is setup plus work per remaining distinct miss. Link cost includes debt and a second setup when any bytes remain. Round fractional microseconds up and credit early bytes only if that expert goes to the GPU. Add the GPU cost after the slower of CPU and link. A fully staged hit goes to the GPU under the whole-expert rules. A partial hit changes the original plan only for a strictly shorter estimate. Fixed rules keep every assignment and admission unchanged.
5. Apply Rank131 eviction and protect current hits. Except for scratch-only hits, assume the staged data can land in the chosen slot at no extra cost. This optimistic assumption would require safe ownership across layers. Unused bytes are discarded. Total link bytes equal complete transfers plus unused early bytes.

## CPU cost of predicting the next expert

The [C++20 predictor](../tools/maya_forecast288.hpp) matched the Python decisions, vote totals and rank sums for every query in the fixed 4 KiB replay. It keeps the last 2,048 completed row pairs per transition in 5,751,096 bytes across 39 transitions. The query accepts the preceding layer's six expert IDs per position, resident flags and past counts. Only the subsequent update receives the target route. Widths 7–16 still update history.

The control scans the circular history by overlap level and scores all 384 IDs. The candidate skips empty levels, reads two contiguous ranges in newest-first order and scores only experts with votes. Both select the same eight nearest rows when enough matches exist. Neither makes a transfer.

![Nine paired timings in each interval, with the faster adjacent control shown above the candidate](img/maya-forecast288.svg)

| Interval | Queries | Proposals | Control ms | Candidate ms | Paired time saved | µs per proposal | Wins | Spread |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| First | 15,411 | 15,295 | 22.731 | 19.998 | 11.06% | 1.307 | 9/9 | 14.91% |
| Second | 18,116 | 17,951 | 22.558 | 18.418 | 16.18% | 1.026 | 9/9 | 11.12% |
| Last | 53,242 | 53,043 | 70.053 | 61.683 | 12.95% | 1.163 | 9/9 | 13.68% |

**All three comparisons are inconclusive under the 3% spread limit.** On an Apple M1 Max with Apple Clang 15 and `-O3`, each of nine comparisons ran control, candidate and control again, eight fresh passes each. The table shows median times for a full pass and the median paired reduction against the faster adjacent control. Spread is the larger relative range across the controls or candidates, divided by the respective minimum. See the [27 timing triples](data/maya-forecast288.csv) and [summary](data/maya-forecast288-summary.csv).

Timing includes all history updates, queries and output writes. It excludes allocation, initialization, route decoding, building resident masks and counts, planning, parity checks and data movement. The per-proposal cost divides total pass time by all guesses. Only 23,929 of 53,043 guesses in the last interval contributed bytes. The Xeon still needs its own measurements before charging any of this against the modeled 16.15 µs margin. Decode speed, first-token latency, energy and task completion remain unmeasured for this predictor.

The [test](../tools/maya_forecast288_test.py) covers generated routes through ring wrap, changes to future routes and malformed inputs. The [runner](../tools/maya_forecast288.py) uses generated routes by default. Local replay also checks ten totals against the published fixed policy for each width band and weight format.

```sh
python3 -B tools/maya_forecast288_test.py
python3 -B tools/maya_forecast288.py --sanitize
python3 -B tools/maya_forecast288.py --csv | cmp - docs/data/maya-forecast288-summary.csv
# Optional original trace and NumPy, with an existing scratch directory
python3 -B tools/maya_forecast288.py --trace "$trace" --time >"$work/times.csv"
python3 -B tools/maya_forecast288.py --csv "$work/times.csv"
```

## Reproduce and qualify

The [aggregate table](data/maya-lead280.csv) separates both weight formats, all width bands, three intervals and nine policies. [Tests](../tools/maya_lead280_test.py) check future-route isolation, exact prefix thresholds, independent enumeration of the split, scratch bypass, malformed plans and corrupted totals. The public checker ties the control and the fixed rules to the earlier replay. Individual decisions require the original private capture.

```sh
python3 -B tools/maya_lead280_test.py
python3 -B tools/maya_lead280.py
python3 -B tools/maya_lead280.py --csv | cmp - docs/data/maya-lead280.csv
# Optional original trace and NumPy
python3 -B tools/maya_lead280.py --trace "$trace"
```

No engine or driver settings changed. Before attempting copies, measure the link idle intervals and predictor overhead on the Radeon VII. If there is headroom, start with fixed assignments, compare against an unchanged control before and after, and check A1 tools and all four answers separately from B1 files, tests and five answers. Record decode, TTFT, wall time and joules per correct task. Transfer bytes alone cannot establish energy savings.
