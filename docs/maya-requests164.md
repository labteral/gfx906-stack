# Can draft acceptance alone bring DeepSeek to 30 tok/s?

**29 December 2026 · Analysis of existing Radeon VII measurements.** Credit every rejected draft with one more output token at zero extra time and keep the original rounds. The passing A1 agent session would reach **26.61 tok/s** and B1 coding **27.78 tok/s** in this scenario. For the same mix of rounds, both tasks need faster verification or other savings alongside better proposals.

This is a sensitivity calculation. A real accepted token can change the next window, the text and even the tool sequence. A different drafter can also propose more tokens per round. The calculation cannot predict that behavior or establish a hardware ceiling. Accepting incorrect proposals would violate the quality checks.

## Measured request rates

[Rank 131](report-maya-gfx906.md#predicting-which-transferred-experts-to-keep) used DeepSeek V4.1 Flash 1214 Maya-XS with live tools, one request at a time. The [request table](data/maya-requests164.csv) uses the same engine and client definitions as the [round audit](maya-rounds142.md). The engine rate weights a request by its generated token count. The median gives each timed request one vote. P10 uses the nearest rank, which is the second lowest rate in each passing session. These are small samples.

| Session | Checked outcome | Session tok/s | Median tok/s | P10 tok/s | Slowest tok/s | At least 30 tok/s |
|---|---|---:|---:|---:|---:|---:|
| A1 | Four turns and tools passed | 22.61 | 23.15 | 21.16 | 20.84 | 0/17 |
| B1 | Five turns, exact edits and 16 tests passed | 23.92 | 24.55 | 20.60 | 19.94 | 3/18 |
| B1 repeat | Failed exact rename, excluded | 25.81 | 23.07 | 20.76 | 19.20 | 4/23 |

The faster B1 repeat had a **lower** median than the passing run and a different mix of requests. The two runs cannot support a paired speed comparison. Both used the same executable. The [client audit](maya-stream144.md) accounts separately for tool gaps, first payload waits and task time.

## Holding the number and cost of rounds fixed

For each request, `n` counts generated tokens across its spans, `r` is its measured rate and `t = n / r` is effective engine time. Let `m` be the number of proposed positions minus the number kept. The scenario assigns a rate of `(n + m) / t`. Session rates divide total tokens by total effective time. This retains the original first-token convention, continuation charge and five-token residual in each session between generated tokens and estimated calls plus accepted drafts. The 32-token cutoff is applied before adding any hypothetical credit.

| Session | Effective seconds | Rejected positions | Hypothetical session tok/s | Requests at 30 in scenario | Time cut for session at 30 now | Time cut still needed in scenario |
|---|---:|---:|---:|---:|---:|---:|
| A1 | 454.79 | 1,819 | 26.61 | 2/17 | 24.63% | 11.30% |
| B1 | 509.60 | 1,967 | 27.78 | 5/18 | 20.26% | 7.39% |

## Which turns deserve a closer look?

![Seconds needed for each request to reach 30, grouped by turn](img/maya-requests164.svg)

The chart uses a stricter question than the session budget. How much effective time would each request have to save to reach 30 on its own? It sums `max(0, t − n / 30)` within each turn, replacing `n` with `n + m` for the second bar. A request already over 30 cannot cancel a slower one.

* **A1** would need 112.03 effective seconds saved across its timed requests, or 52.32 in the hypothetical case. Turn three accounts for 40.49 and 19.26 seconds respectively.
* **B1** would need 106.07 or 46.30 seconds. Turn four accounts for 66.76 or 28.16 seconds. It contains 6,564 of 12,191 timed tokens. The rename in turn two could clear 30 in aggregate in the scenario, with just one of its four requests at 30.

Prioritize observing A1 turn three and B1 turn four with the [width timer](maya-width156.md) and [stage sampler](maya-sample150.md) in separate diagnostic runs. Their duration makes them important to the task. This analysis cannot attribute that time to a particular layer or device. Preserve the other turns and use fresh tasks to check generalization.

## Reproduce and compare

[Experiment 166](maya-bonus166.md) examines a separate source of round cost. When the target accepts all five proposals, the host waits a second time for the next draw. The candidate issues it alongside verification while leaving all five proposals in place.

```sh
python3 -B tools/maya_requests164.py
python3 -B tools/maya_requests164_test.py
python3 -B tools/maya_requests164.py --session 131 A1 solo
python3 -B tools/maya_requests164.py --data "$ledger" --compare "$before" "$trial" "$after"
```

The [reader](../tools/maya_requests164.py) joins the numeric [request](data/maya-resume.csv), [verification](data/maya-decode.csv), outcome and power ledgers. It reconciles engine rates, client time after first payload, counts and GPU joules per streamed token. Use `--csv` to regenerate the table. Failed or unreviewed runs retain measured rates with empty scenario fields.

For a matched trial use three distinct `RUN/TASK/ARM` labels. The reader checks the [control, trial, control requirements](maya-rounds142.md), including recorded allocation failures. It also requires matching request and draft counts in all three sessions. Compare the trial with each control separately. The two paired medians are medians of individual percentage changes, calculated separately for the engine and client. P10 and win counts accompany the session changes, control spread, TTFT, wall time and energy. [A synthetic regression test](../tools/maya_requests164_test.py) speeds the longest request while slowing the other 16, checking that the positive session change and negative median are both visible.

Matching counts alone cannot prove identical inputs and outputs. Verify those locally, keep the energy and allocation coverage, test held-out work separately and isolate concurrent traffic. If tool paths or draft counts differ, use [the unpaired audit](../tools/maya_rounds142.py) and report the changed workload. No new GPU run is included here.
