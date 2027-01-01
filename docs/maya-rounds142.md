# Experiment 142 · Time per round and tokens per round

**The same Radeon VII binary produced both coding results.** In the repeat it spent 13.21% longer per round but generated 22.16% more tokens per round. Together those changes explain the 7.91% higher decode rate. The output omitted a required final newline. The repeat is excluded from verified records. It also took 19.02% longer to finish and used 22.36% more GPU energy.

[Session and turn data](data/maya-rounds142.csv) · [Task checks](data/maya-outcomes.tsv) · [Audit](../tools/maya_rounds142.py) · [Optional counter patch](../tools/maya-rounds142.patch) · [Regression tests](../tools/maya_rounds142_test.py)

![Radeon VII session rates separated into tokens and milliseconds per round](img/maya-rounds142.svg)

## What reached the user

Each row describes a separate rank 131 session on DeepSeek V4.1 Flash 1214 Maya-XS. Only one request ran at a time. The same 32-token minimum applies to the two rate columns. A1 used working tools for all four turns. B1 required all five turns, the exact edit and the test suite. These are historical measurements from the [live report](report-maya-gfx906.md), reprocessed offline.

| Session | Quality | Engine tok/s | Client interval tok/s | Engine ≥20 | Engine ≥30 | Slowest turn tok/s |
|---|---|---:|---:|---:|---:|---:|
| A1 agent | Pass | 22.610 | 22.609 | 17/17 | 0/17 | 21.181 |
| B1 coding | Pass, 16 tests | 23.923 | 23.921 | 17/18 | 3/18 | 21.119 |
| B1 repeat | Failed exact rename, 15 tests | 25.814 | 26.100 | 21/23 | 4/23 | 20.916 |

| Session | First TTFT | Median request TTFT | Tool calls | Task time | GPU energy in request span | GPU J/token after first token |
|---|---:|---:|---:|---:|---:|---:|
| A1 agent | 66.39 s | 6.27 s | 20 | 702.4 s | 28.60 Wh | 6.592 |
| B1 coding | 59.17 s | 3.82 s | 22 | 794.2 s | 32.82 Wh | 6.294 |
| B1 repeat, failed | 55.45 s | 1.80 s | 27 | 945.3 s | 40.16 Wh | 5.795 |

The [whole-task audit](serial327.md) also counts the time before the first request and after the last response, using the same samples. The [clock comparison](serial327.md#generation-and-delivery-clocks) explains why requests 6 and 15 in the failed repeat crossed 30 tok/s only on the client clock.

**Engine.** The [request ledger](data/maya-resume.csv) combines resumed spans, excludes inserted tokens and charges continuation prefill. The [existing rate convention](../tools/maya_resume.py) removes each span's first token in the request rate, then weights requests by generated tokens. Effective time is the sum of request tokens divided by their individual rates.

**Client.** The request windows pair engine token counts with client timestamps. Count the generated tokens after one first token per request and divide by the sum of first-token-to-end intervals. This includes any pause within a continued request. The client rate is an estimate based on timestamps and engine counts. It does not measure displayed characters, independently tokenize streamed text or include the initial wait. The short first request in each B1 session still counts toward task time, tool calls, TTFT and GPU energy.

The [client timing audit](maya-stream144.md) separates initial waits, time after first payload, gaps and short requests. It also shows how much task time would change at a hypothetical 30 client tok/s.

**Power.** GPU Wh integrates the card sensor from first request start through last response end, including gaps. Task time covers the harness and excludes model startup. After-first-token J/token includes only the timed request intervals in the client rate. A resumed span gets no extra first-token subtraction on the client side. Whole-machine power remains unknown. The audit rejects incomplete sessions and sensor gaps over 0.5 seconds.

## How to read the round counts

A target-model call in the serial path verifies the current token and zero or more draft tokens. For these sessions the estimate subtracts offered drafts from [verified rows](data/maya-decode.csv). Effective ms per round divides the same effective time used for the engine rate by that estimate. These are reconstructed costs, including the first-token convention. They are distinct from instrumented GPU kernel times.

| Session | Verified rows | Offered | Estimated rounds | Tokens per round | Effective ms per round | Budget at 30 tok/s |
|---|---:|---:|---:|---:|---:|---:|
| A1 agent | 12,097 | 8,666 | 3,431 | 2.997 | 132.55 | 99.90 ms |
| B1 coding | 14,153 | 10,606 | 3,547 | 3.437 | 143.67 | 114.57 ms |
| B1 repeat, failed | 19,169 | 15,106 | 4,063 | 4.199 | 162.65 | Excluded |

The [draft histograms](data/maya-xq134.csv) record 3,240 A1 and 3,405 B1 rounds. They account for every offered draft in the two passing sessions. This leaves 191 and 142 target rows respectively outside the histogram. Plain steps can run without a draft record. The original logs cannot establish the exact reason for each missing row. Do not divide all the elapsed time by the histogram count alone.

At constant tokens per round the passing runs would require 24.63% and 20.26% less effective time per round to reach 30 tok/s. That budget changes when the drafter or workload changes. The coding rename alone averaged 6.313 tokens per round in the passing run, compared with 2.669 on the bug fix. Even the passing rename took 217.66 ms per round while delivering 29.00 tok/s. The task mix matters.

## Direct counts for future runs

The [request audit](maya-requests164.md) separates paired gains from session averages and estimates the remaining gap to 30 tok/s if every proposed draft position contributed a token at the same cost.

The [pinned CLI](https://github.com/mw00/project-maya/blob/51748ca0ee993e970e7dd15f06bbac624531e102/src/ds4/ds4_main.cpp#L4874-L4881) printed zero verification windows in its standalone DSpark summary because both sides of a conditional returned zero. The normal server's DP field counts lookup windows. Its STAT drafter counter counts calls to the drafter. Neither field provides the total number of serial target calls.

Apply the optional patch to a disposable public rank 131 tree. Rebuild the CLI. It counts every completed serial call once, including plain steps, and counts a verification window only if that call offered drafts. The standalone summary now prints the window count. With `DS4_TEST_ROUNDS142=1` the serial server writes one numeric stderr line per span after the end timestamp. No routing choices, text, token IDs, sampling or protocol output change. The counters still increment when the diagnostic line is disabled. Compare timings with the same instrumentation on both sides. Unset the variable to silence it. Reverse the patch and rebuild to remove the instrumentation.

The [cross-build check](../tools/maya_hip_build.py) compiles the full x86-64 CLI with and without the other experimental patches. The CPU check compiles the counter itself and checks the exact flag, window counts, output channel and reversal. The live GPU path still needs verification.

```sh
python3 -B tools/maya_rounds142.py
python3 -B tools/maya_rounds142_test.py
python3 -B tools/maya_rounds142.py --maya "$maya"
python3 -B tools/maya_rounds142.py --csv | cmp - docs/data/maya-rounds142.csv
```

For a new experiment use a private directory with the same files as the ledger, outcomes, decode counters, turn ledger and paired power files. Provide the serial server's diagnostic lines for one session without warmup. The audit checks the span order, count, generated tokens, offered and accepted drafts, reconstructed calls and rounded engine duration. A resumed request has two spans.

```sh
python3 -B tools/maya_rounds142.py --data "$data" --session "$run" "$task" "$arm" --log "$counters"
python3 -B tools/maya_rounds142.py --data "$data" --compare "$before" "$trial" "$after"
```

The three labels use `RUN/TASK/ARM`. Use a control, the candidate and a second control in chronological order. Keep the hardware, task fixture, prompts, sampling, cache state, instrumentation, power and thermal conditions fixed. Confirm the selected code path executed. Check each arm's diagnostic lines before comparing. The tool rejects repeated sessions, mixed tasks, incomplete power and failed or unreviewed outputs. When the [memory audit](data/maya-memory.csv) is available, the comparison rejects recorded allocation failures and reports coverage out of three. It reports percentage changes against each control separately. Positive time and energy percentages mean higher costs. A mismatch in request or draft counts is flagged. Even matching counts cannot prove equal text. Verify exact inputs and outputs locally and keep a separate held-out set. A series with substantial control drift or unequal work cannot isolate a kernel gain. Concurrent traffic needs a separate analysis.
