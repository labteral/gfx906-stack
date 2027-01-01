# Radeon VII energy per attempt and serial comparisons

**1 January 2027 · Offline analysis of the 28 December rank 131 sessions.** The GPU used 28.61 Wh in the passing agent task. Coding took two attempts and 73.01 Wh for one success. The second attempt failed an exact rename check. These three observations cannot establish a typical success rate or a new speed record.

![Energy spent before and after the first response payload and outside requests](img/maya-task327.svg)

| Workload | Result | Timed / all calls | Client tok/s | Median first payload | Task time | Mean GPU power | Full GPU energy |
|---|---|---:|---:|---:|---:|---:|---:|
| A1 | Four turns passed | 17 / 17 | 22.609 | 6.27 s | 702.4 s | 146.6 W | 28.61 Wh |
| B1 | Five turns and 16 tests passed | 18 / 19 | 23.921 | 3.82 s | 794.2 s | 148.8 W | 32.83 Wh |
| B1 repeat | Failed rename | 23 / 24 | 26.100 | 1.80 s | 945.3 s | 153.0 W | 40.17 Wh |

The [reader](../tools/serial327.py) integrates [GPU readings](../tools/maya_power.py) from the task clock's zero to the recorded task duration. It requires both endpoints and rejects gaps over 0.5 s. The sum of the three intervals must reproduce that integral. The [earlier audit](maya-rounds142.md) starts at request one and ends at the final response. The extra margins add 0.005, 0.008 and 0.010 Wh respectively. Both scopes exclude engine startup and host energy. Compute energy per success from unrounded totals including failures. Leave it undefined when no attempt passes.

The client estimate counts generated tokens after the first per request, divided by the summed [first payload to response exit](maya-stream144.md) intervals. Only decode statistics exclude calls with fewer than 32 generated tokens. All calls count for latency, task time, energy and work comparisons. The [first text or tool mark](maya-visible146.md) may be later. The recorded client boundaries cannot establish individual token arrival times.

## Generation and delivery clocks

The [threshold audit](../tools/serial_clock330.py) joins the [engine ledger](data/maya-resume.csv) to the [client request boundaries](data/maya-power-131-b1-repeat-requests.csv) by session, request and generated tokens. Both clocks put the same 35 timed requests in the passing sessions on the same side of each threshold.

| Session | Engine ≥20 | Client ≥20 | Engine ≥30 | Client ≥30 |
|---|---:|---:|---:|---:|
| A1 pass | 17/17 | 17/17 | 0/17 | 0/17 |
| B1 pass | 17/18 | 17/18 | 3/18 | 3/18 |
| B1 repeat, failed | 21/23 | 22/23 | 4/23 | 6/23 |

Two requests in the failed B1 repeat explain every disagreement. Request 6 generated 119 tokens. The engine timed 5,659 ms and the client saw only 1,230.74 ms between its first payload and exit. On request 15, with 53 tokens, the corresponding intervals were 2,708 ms and **3.39 ms**. Both crossed 30 on the client clock alone. Request 15 also crossed 20 only on that clock. The endpoints cannot identify the cause of the delay or how many tokens arrived in the first payload.

The historical `at20` and `at30` columns in [327](data/maya-task327.csv) refer to the client interval. The `requests_at20` and `requests_at30` columns in [142](data/maya-rounds142.csv) use the original engine convention. The [timing audit](maya-stream144.md) describes the two conventions for continuations. Keep every observation, including the failed repeat, in the energy calculation.

## Reproduce the historical table

```sh
python3 -B tools/serial327.py --csv | cmp - docs/data/maya-task327.csv
python3 -B tools/serial327_test.py
python3 -B tools/serial_clock330.py
python3 -B tools/serial_clock330_test.py
```

The [table](data/maya-task327.csv) includes a diagnostic failure. Private token identities and directly observed round counts were unavailable in these ledgers. The reader never treats these three sessions as a matched trial.

## Compare fresh sessions

Use one unforced task per fresh process. Keep the same host, model, fixture, warmup and sampling settings. Change one profile for the middle run and verify the original profile ran again. Keep DeepSeek A1, DeepSeek B1 and Qwen4 separate. Use the [Qwen4 window check](qwen4-windows322.md) only during diagnosis. Remove forced continuations and diagnostics for timing. Keep all raw identities local.

For each arm supply three files with a common stem, for example `before.json`, `before.csv` and `before-requests.csv`. The two CSVs follow the [power](data/maya-power-131-a1-solo.csv) and [boundary](data/maya-power-131-a1-solo-requests.csv) formats. Use seconds relative to the same task start and at least five decimal places for boundaries. The JSON file contains these fields.

| Field | Evidence required |
|---|---|
| `session`, `model`, `workload`, `fixture`, `profile` | Unique run label, model and quantization, A1/B1/Qwen4, test identity and effective configuration. The controls must have the same profile. |
| `concurrency`, `task_s`, `cpu_s` | One actual client, whole task seconds, engine CPU seconds over that task |
| `unforced`, `quiet`, `complete`, `quality_ok`, `resources_ok`, `profile_verified`, `warmup_equal`, `same_environment` | Verified booleans. Include termination checks, output checks, memory failures and device placement. |
| `tools_ok`, `tests_ok` | Verified tool use for A1/B1, passing test and file checks for B1 |
| `requests` | One record per call in order, including short calls. Use one-based `request` and `turn`, private `input_id` and `output_id` derived from actual token sequences, token counts `prompt`, `cached`, `out`, termination label `finish` and checked boolean `ok`. Supply measured post-first `draft`, `acc` and `rounds` over the same interval. |

For resumed generation account for every span and exclude inserted control tokens. In Qwen4 account for the initial native-pack window and any clipped final commit. Keep a session descriptive if counter coverage cannot be established. Never infer round counts from acceptances alone.

```sh
python3 -B tools/serial327.py --compare before.json trial.json after.json
```

The comparison reports the first differing request and field separately for control drift and trial-only differences. A mismatch prevents paired credit. For identical work, each win must beat both controls on the same request beyond timestamp rounding. Positive cost changes indicate regressions against the cheaper control. The report is descriptive. Check control spread against independently measured noise before attribution.

### Measuring generation in fresh trials

The default report uses client delivery intervals. Add `--engine` to measure generation. This requires independent engine timestamps for every request, including short calls. The report retains client latency, energy and task duration. With `--engine`, wins use the engine interval and the comparison includes both rates. The new engine convention divides the tokens after the first by the time from the first emitted token to the final engine end mark. Continued requests include all intervening gaps. Keep these records separate from the historical per-span rates.

For the [pinned Maya serial server](https://github.com/mw00/project-maya/blob/51748ca0ee993e970e7dd15f06bbac624531e102/src/ds4/ds4_main.cpp#L2136-L2279), use the [round counter patch](maya-rounds142.md#direct-counts-for-future-runs) together with `DS4_TURN_TRACE=1` and `DS4_TEST_ROUNDS142=1` in a disposable process. Save the measured task's stderr locally as `before-engine.log`, `trial-engine.log` and `after-engine.log`, excluding warmup. Keep instrumentation identical across all arms. The reader pairs each native trace with the next counter record and checks the raw decode duration. The first mark follows the first token write. The end mark includes the final statistics call. Remove both variables entirely and reverse the optional patch before uninstrumented confirmation. Setting `DS4_TURN_TRACE=0` still enables tracing.

Alternatively, supply `engine_spans` on every request in the local JSON. This is the input for Qwen 4. Each span needs the following integers.

| Fields | Meaning |
|---|---|
| `got_us`, `first_us`, `end_us` | Request receipt, first token emission and end on one monotonic engine clock, in microseconds. Use 100 µs resolution or finer. |
| `generated`, `draft`, `acc`, `rounds` | Generated tokens excluding inserted control tokens, proposals, acceptances and completed generation rounds. The totals must agree with the request. |

Use the same clock source and method throughout a comparison. A new process may use a different clock origin. Each arm must have ordered, nonoverlapping spans and the same span counts and work per request. The reader checks that engine durations fit within the client request, allowing for rounding. It never subtracts marks from different clocks. Missing or partial evidence blocks engine results. The Qwen 4 path has synthetic coverage only.

```sh
python3 -B tools/serial327.py --engine --compare before.json trial.json after.json
```

For a local installation of LLMOpt with the measured-round and full-phase energy checks, export a pilot without the original fingerprints. This step also checks first-call and median latency across all calls.

```sh
python3 -B tools/serial327.py --engine --aba before.json trial.json after.json > pilot.json &&
  python3 -B "$llmopt/scripts/llmopt.py" aba pilot.json --target 30
```

Check `rate_scope` in both the packet and the analyzer result. It must read `engine` to assess generation. Omit `--engine` for a separate client comparison. In each packet the per-request latency, duration and rate share one origin. Task time and GPU energy cover the entire client task in both cases. Both exports check first and median client latency across all calls. The engine export also checks those engine latencies. The [synthetic test](../tools/serial_clock330_test.py) holds engine work and time constant while varying delivery. The client records six wins and the engine records zero.

The default pilot requires six timed calls, two thirds of paired wins, a 3% median gain, improved pooled rate, control spread at most 3% and no cost increase. The export bounds rate rounding using the largest error implied by the timestamps. CPU and GPU cost include short calls. Predeclare different tolerances from A/A repeats when needed. For a binding speed check set `policy.min_tps` or `policy.min_request_tps` before evaluating the packet. The CLI target alone measures the remaining gap. Check the decision and repeat on independent held-out work. A pilot cannot certify sustained speed.
