# Which speculative verification windows pay for themselves?

The [8 → 12 → 16 lookup replay](maya-ramp180.md) illustrates the tradeoff. Fewer rows sometimes come with more serial rounds. The direction of the estimated change depends on the alternative draft. Use the timer below for actual costs.

A round runs the target model on one current token and up to 15 proposed tokens. A longer window can accept more tokens and still take more time per token. We can check confidence against the two valid [rank131 sessions](maya-rounds142.md). The old logs cannot tell us the elapsed time of each round.

## Experiment 207 · Offering a second proposal already in memory

**Keep the draft thresholds unchanged.** Relaxing only the second cumulative confidence test has limited scope in the two [valid rank 131 sessions](maya-rounds142.md). The [draft head](maya-pack206.md) produced two proposals but sent just one to the verifier in 1,049 A1 rounds and 1,077 B1 rounds. What would happen if the verifier also checked the second? The first must hold before the second can help. Its successor has no recorded verdict.

![Number of extra verifier rows with a surviving first proposal, across five product thresholds](img/maya-second207.svg)

The [calculation](../tools/maya_second207.py) keeps the 0.50 floor on each score, then applies the indicated cut to their product. A cut of 0.25 admits every pair clearing both individual floors. Each candidate adds one verification row even when the first token fails. The two right columns give a deliberately optimistic scenario in which **every reachable second proposal succeeds**, extra verification takes zero time and all later rounds stay fixed.

| Session | Product cut | Extra rows | First held | Extra tokens at most | Hypothetical tok/s |
|---|---:|---:|---:|---:|---:|
| A1 agent | 0.25 | 583 | 325 | 3.16% | 23.325 |
| A1 agent | 0.40 | 346 | 215 | 2.09% | 23.083 |
| B1 coding | 0.25 | 570 | 316 | 2.59% | 24.543 |
| B1 coding | 0.40 | 341 | 194 | 1.59% | 24.303 |

These are fixed-log estimates. Live decisions can change subsequent text, routing, lookup matches and verification costs. No additional tokens were generated. With `N` measured tokens, effective time `S`, `A` extra rows and `R` first proposals held, the optimistic rate is `(N + R) / S`. At the original rate, each attempt can cost at most `1000 × S × R / (N × A)` ms on average before consuming even this best-case gain. At 0.25 that leaves 24.66 ms in A1 and 23.17 ms in B1. Reaching 30 tok/s under the same assumptions still requires saving 101.2 s and 92.7 s respectively.

The [full table](data/maya-second207.csv) includes boundary counts for four-decimal scores. One B1 pair at the individual floor could change the attempt count at 0.25 or 0.30. Its first proposal failed. One A1 pair with a surviving first proposal is ambiguous at 0.45. No threshold or verification rule was changed. A subsequent live test would need the target sampler's actual acceptance decision. A match with the ordinary next-token draw can give a different answer under sampling.

Run `python3 -B tools/maya_second207_test.py` for public checks or `python3 -B tools/maya_second207.py --rounds "$a1_tsv" "$b1_tsv"` to regenerate counts in memory from the local archives. The latter first checks all [50 calibration cells](data/maya-calibration157.csv) and both request ledgers.

## Experiment 157 · Historical acceptance

![Observed first-position acceptance and logged confidence for two single-session tasks](img/maya-calibration157.svg)

In the 70–80% confidence band, A1 accepted 351 of 587 first proposals and B1 accepted 353 of 577. In the 90–100% band the corresponding counts were 1,334 of 1,355 and 1,355 of 1,378. The largest B1 gap occurred in the 60–70% band, at −17.45 percentage points.

| Task | Draft position | Offered | Reached | Accepted | Mean confidence | Accepted / reached |
|---|---:|---:|---:|---:|---:|---:|
| A1 | 1 | 3,059 | 3,059 | 2,379 | 84.15% | 77.77% |
| A1 | 2 | 2,010 | 1,794 | 1,539 | 87.22% | 85.79% |
| A1 | 3 | 1,236 | 1,111 | 1,001 | 89.56% | 90.10% |
| A1 | 4 | 836 | 751 | 694 | 91.77% | 92.41% |
| A1 | 5 | 607 | 557 | 518 | 92.25% | 93.00% |
| **A1** | **All** | **7,748** | **7,272** | **6,131** | **87.14%** | **84.31%** |
| B1 | 1 | 3,093 | 3,093 | 2,388 | 84.11% | 77.21% |
| B1 | 2 | 2,016 | 1,804 | 1,553 | 87.62% | 86.09% |
| B1 | 3 | 1,216 | 1,110 | 996 | 90.49% | 89.73% |
| B1 | 4 | 845 | 772 | 714 | 91.85% | 92.49% |
| B1 | 5 | 626 | 579 | 548 | 93.15% | 94.65% |
| **B1** | **All** | **7,796** | **7,358** | **6,199** | **87.46%** | **84.25%** |

**Population.** One verified agent session and one verified coding session with requests of at least 32 generated tokens, including both parts of resumed requests. Only verified DSpark proposals enter the table. The first mismatch counts as reached. The following 476 A1 and 438 B1 positions consumed verification rows but could no longer be accepted. Exclude them from the confidence comparison. Prompt lookup has separate [acceptance counts](data/maya-lookup135.csv).

Selection matters. Later positions require earlier proposals to hold and the policy to have offered a sufficiently long window. The measurements cannot establish what an unoffered draft would have done. The [50-cell table](data/maya-calibration157.csv) uses four-decimal scores from historical logs. Four reached observations land exactly on interior decile boundaries and may have occupied a neighboring bin in the live policy.

The [generator](../tools/maya_calibration157.py) checks counts against the published width, lookup, truncation and per-span tables. Only the optional last command needs the two local numeric logs.

```sh
python3 -B tools/maya_calibration157.py
python3 -B tools/maya_calibration157.py --csv | cmp - docs/data/maya-calibration157.csv
python3 -B tools/maya_calibration157.py --rounds "$a1" "$b1" | cmp - docs/data/maya-calibration157.csv
```

## Experiment 156 · Measuring serial rounds

[The optional patch](../tools/maya-width156.patch) applies after [142](maya-rounds142.md). It uses the existing round start clock and reads it once more near each successful return. The interval includes the actual drafter call if any, verification or a single target step, state restoration inside the model call and updates to the policy. There are no additional device synchronizations. The observer groups results in host memory and writes only numeric counters after the span end timestamp. No prompts, token IDs, source offsets or per-round records are emitted.

The [upstream policy](https://github.com/mw00/project-maya/blob/51748ca0ee993e970e7dd15f06bbac624531e102/src/spec/draft_policy.cpp) already learns costs by context and verification width when enabled. It smooths observations. In the [trusted lookup path](https://github.com/mw00/project-maya/blob/51748ca0ee993e970e7dd15f06bbac624531e102/src/ds4/ds4_main.cpp) the policy adds an estimate for a draft that did not run. The new timer uses elapsed time without that adjustment.

| Source in the report | Work inside the measured round |
|---|---|
| `step` | Plain target step |
| `draft_unused` | Drafter ran, then a plain target step |
| `dspark` | Verify a linear DSpark proposal |
| `lookup_after_draft` | Drafter ran, then verify the lookup proposal |
| `trusted_lookup` | Verify the trusted match and skip drafting |
| `lookup_only` | Verify a match while the drafter is off or resting |

The timer records actual width and the context band before the round, with boundaries at 8,192 and 65,536 tokens. A full window accepted every proposal. A width-one step has zero proposals and is counted as full. For DSpark only, confidence bins use the in-memory scores at every reached position. These scores can differ slightly from the archived rounded values.

The [reader](../tools/maya_width156_report.py) checks every span against 142 for calls, draft calls, windows, proposals and acceptances. It also checks lookup counts, total elapsed time and the accepted prefix of each proposal chain. A new position can be reached only after the previous one held in a window with room left. Tree verification, suffix extensions, cancelled spans and missing counters invalidate the diagnostic.

## Reproduce and roll back

```sh
python3 -B tools/maya_width156_test.py
python3 -B tools/maya_width156.py --maya "$maya"
python3 -B tools/maya_width156.py --maya "$maya" --llama "$llama" --inputs "$inputs" --clang clang++ --sanitize
```

The [host fixture](../tools/maya_width156.cpp) compiles the original serial round, suffix lookup and policy against a simulated model and clock. It passed 681 spans across all six sources, verification widths 1–16 and both context boundaries. Four invalid spans were rejected. The normal and sanitizer checks passed. The Linux x86-64 main object matched the control byte for byte with the diagnostic compiled out. No GPU ran for this test.

Use the [pilot](maya-pilot.md) named `width156` to check observer overhead. The shared executable compiles C++ with `-DDS4_TEST_WIDTH156=1`. Only the middle process sets `DS4_TEST_WIDTH156=1` at runtime. Keep `DS4_TEST_ROUNDS142=1`, one live session and no unrelated warmup spans in the log. Count resumed parts separately.

```sh
python3 -B tools/maya_width156_report.py --log "$stderr" --spans "$spans"
python3 -B tools/maya_width156_report.py --log "$stderr" --spans "$spans" --odds
```

Divide each cell's elapsed time by calls plus accepted drafts to obtain milliseconds per committed token inside the round. A streamed response can stop partway through an accepted prefix. Use the independent [client timer](maya-stream144.md) for user-visible rates. Keep A1, B1 and concurrent traffic separate.

**Next decision.** Compare like contexts, sources and widths with enough samples. A width delivering more tokens per round still loses if its cost rises faster than the yield. Keep the existing confidence rule until a fresh control, candidate and second control demonstrate faster complete tasks with the same quality. Include first-token time, GPU Wh and joules per output token. Repeat any apparent win with diagnostics disabled. Restore the original process environment and executable or reverse the patch and rebuild.
