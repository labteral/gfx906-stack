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

## Reproduce the historical table

```sh
python3 -B tools/serial327.py --csv | cmp - docs/data/maya-task327.csv
python3 -B tools/serial327_test.py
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

For a local installation of LLMOpt with the measured-round and full-phase energy checks, export a pilot without the original fingerprints. This step also checks first-call and median latency across all calls.

```sh
python3 -B tools/serial327.py --aba before.json trial.json after.json > pilot.json &&
  python3 -B "$llmopt/scripts/llmopt.py" aba pilot.json --target 30
```

The default pilot requires six timed calls, two thirds of paired wins, a 3% median gain, improved pooled rate, control spread at most 3% and no cost increase. The export bounds rate rounding using the largest error implied by the timestamps. CPU and GPU cost include short calls. Predeclare different tolerances from A/A repeats when needed. For a binding speed check set `policy.min_tps` or `policy.min_request_tps` before evaluating the packet. The CLI target alone measures the remaining gap. Check the decision and repeat on independent held-out work. A pilot cannot certify sustained speed.
