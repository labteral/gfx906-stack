# Experiment 146 · First payload and first text or tool

In the two passing rank-131 sessions, the median wait for the **first text or tool-call entry** was **17.72 s for A1** and **11.31 s for B1**. The first payload arrived sooner because the client also counted reasoning. The later mark can be a tool-call fragment, with no prose at all. Neither timestamp establishes when the user saw text or received a final answer.

[Numeric request marks](data/maya-visible146.csv) · [Audit and optional importer](../tools/maya_visible146.py) · [Tests](../tools/maya_visible146_test.py) · [Client boundaries in 144](maya-stream144.md)

![Initial waits and the additional time until the first text or tool-call entry](img/maya-visible146.svg)

In B1 request 15, the first payload arrived at 3.82 s. The first text or tool-call entry followed at 119.95 s. In request 3 the same marks were 99.48 s and 100.61 s. The former had a long interval after the first payload, the latter a long initial wait. The [ledger](data/maya-resume.csv) records 99.39 s of initial prefill in request 3. These two delays call for separate measurements.

## Request timing

All 60 serial requests count, including the two short requests excluded from the decode-rate comparison. The failed B1 repeat remains separate. Times are seconds from each request's own start. The extra wait is calculated within each request before taking the median.

| Session | Requests | Median to payload | Median to text or tool | Median extra wait | Coincident marks |
|---|---:|---:|---:|---:|---:|
| A1 solo, pass | 17 | 6.27 | 17.72 | 11.81 | 0 |
| B1 solo, pass | 19 | 3.82 | 11.31 | 3.62 | 0 |
| B1 repeat, failed | 24 | 1.80 | 9.49 | 2.51 | 2 |

The next table sums three disjoint intervals. The last column divides the extra wait by all time from first payload to client exit, using sums across requests. A continuation stays inside the same client request.

| Session | Start to payload | Payload to text or tool | Text or tool to exit | Extra share after payload |
|---|---:|---:|---:|---:|
| A1 solo | 239.43 | 371.68 | 82.38 | 81.9% |
| B1 solo | 271.81 | 341.22 | 169.13 | 66.9% |
| B1 repeat, failed | 276.44 | 410.46 | 243.55 | 62.8% |

The client records the first parsed choice carrying reasoning, content or a tool-call entry. Its second mark requires content or a tool-call entry. The additional wait can include reasoning, buffering and delivery. The numeric marks cannot distinguish which signal arrived, separate those costs, count reasoning tokens, or measure user-interface rendering. Exit follows local stream cleanup. These data add no last-content, finish or remote-close timestamps.

## Card energy during the same intervals

| Session | Start to payload, Wh | Payload to text or tool, Wh | Text or tool to exit, Wh | Gaps, Wh | Total, Wh |
|---|---:|---:|---:|---:|---:|
| A1 solo | 9.742 | 15.545 | 3.253 | 0.062 | 28.603 |
| B1 solo | 11.405 | 14.451 | 6.892 | 0.076 | 32.824 |
| B1 repeat, failed | 12.589 | 17.576 | 9.898 | 0.101 | 40.163 |

The [power reader](../tools/maya_power.py) matches the request ledger and existing sensor windows. Keep the published start, first payload and end. Place the new boundary at `first_s + (wait_text_s − wait_s)`. This preserves exactly zero extra energy for coincident marks despite separate rounding of the power boundaries. The split uses the same interpolated trapezoids and coverage checks. It estimates energy over client intervals, with limited precision for intervals shorter than the sensor sampling period.

For each request the last two energy components sum to the original after-payload integral. The audit checks initial and gap energy against [144](data/maya-stream144.csv) and total energy against [142](data/maya-rounds142.csv). Total Wh includes inter-request gaps and excludes task margins. Rounding can affect displayed sums. In the program output, `text_or_tool_s` and `text_or_tool_wh` are cumulative through the second mark. Adding them to the three components would double-count the first two.

## Reproduce offline

```sh
python3 -B tools/maya_visible146.py
python3 -B tools/maya_visible146_test.py
```

The default command validates the public CSV and prints three session summaries. The only new data columns are `wait_s`, `wait_text_s` and `total_s`, rounded to six decimal places. They follow public request order within A1 solo (17), B1 solo (19) and B1 repeat (24). The checksum covers only this canonical numeric table. It detects a swapped middle mark even when the value fits its new window.

For optional regeneration, provide three already-local JSON files in that order. The importer emits only the numeric CSV after every session passes. The comparison below leaves the published file unchanged.

```sh
python3 -B tools/maya_visible146.py --import-json "$A_SOLO" "$B_SOLO" "$B_REPEAT" | cmp - docs/data/maya-visible146.csv
```

The importer matches the zero-based client turn, prompt count and output count to [the public ledger](data/maya-resume.csv). For the three resumed requests, client output includes one inserted token. The power window counts generated tokens from both spans without that insertion. Client reuse can describe a different span, so it is excluded from the join. The engine's accounting stays unchanged.

Before rounding, the payload wait must agree with public TTFT within 0.5 µs. The audit also requires one possible request origin consistent with all three power boundaries, each rounded within 5 µs. Validation of the rounded marks allows another 0.5 µs for each stored duration. All 60 text-or-tool marks strictly precede exit. Equality with exit can be a missing-event fallback, so the importer rejects it, including ties introduced by rounding. Equality with the first payload is valid.
