# Experiment 144 · When does a Maya client request end?

**Rank 131 records the client's exit from the response context.** The client stops reading at the `[DONE]` marker or iterator exhaustion, leaves the response context, then samples the end time. The interval includes local stream cleanup. A marker can arrive before transport EOF. These observations cannot establish when the server closed a connection.

[Public gap totals](data/maya-stream144.csv) · [Offline audit](../tools/maya_stream144_audit.py) · [Optional observer](../tools/maya_stream144.py) · [Tests](../tools/maya_stream144_test.py) · [Round accounting in 142](maya-rounds142.md)

A [separate client field](maya-visible146.md) also preserves the first text or tool-call entry. It can arrive much later than the initial payload.

## What would 30 tok/s change?

![Observed task time and a scenario with 30 client tokens per second](img/maya-stream144.svg)

The two passing sessions spent about a third of total task time waiting for the first payload of each request. Most of that time came from three requests per task. The engine's first-span prefill total was within 1.4 seconds of the sum of client initial waits in each run. These intervals overlap. Adding prefill to TTFT would double-count time.

| Observed, one session at a time | A1 agent | B1 coding |
|---|---:|---:|
| Total task time | 702.41 s | 794.23 s |
| Sum of waits for first payload | 239.43 s | 271.81 s |
| First-span prefill reported by engine | 238.06 s | 270.43 s |
| GPU energy during the initial waits | 9.74 Wh | 11.40 Wh |
| Three longest initial waits, request numbers | 1, 14, 6 | 3, 1, 16 |
| Combined initial wait for those three | 164.05 s | 208.33 s |
| Prompt tokens read on those three / all first spans | 26,579 / 29,000 | 32,500 / 34,550 |
| Measured first-payload-to-exit time for eligible requests | 454.06 s | 508.88 s |

The [request ledger](data/maya-resume.csv) records prompt tokens read after prefix reuse. Large new inputs and changes to prior history can both require more work. The counts alone cannot show which tokens could safely have been reused. In B1, request 3 read 14,327 tokens and took 99.48 s to deliver its first payload. A first-request-only check would miss it.

The **30 tok/s scenario** replaces the eligible client intervals with 10,266 / 30 seconds in A1 and 12,173 / 30 seconds in B1. The token counts exclude one initial payload token per timed request. The calculation keeps observed initial waits, short responses, gaps and task margins unchanged. A continued prefill remains inside its measured client interval. The scenario implies total times of 590.55 s and 691.11 s, a saving of 15.93% and 12.98%. This is arithmetic on the two recorded workloads. It neither forecasts hardware performance nor assumes an energy saving. The failed repeat has no projected time.

## Which timestamps survived

The rank-131 exporter and the matching client implementations agree on these boundaries. The exported numbers alone cannot identify the exact running client revision.

| Public field | Client observation |
|---|---|
| `start_s` | Request start relative to session start, before constructing the request |
| `first_s` | Start plus the wait for the first parsed choice with nonempty reasoning, content or a tool-call entry |
| `end_s` | Start plus total request duration, sampled after response context exit and before a requested 400 ms pause |

The exporter adds `wait_s` and `total_s` separately to the session-relative start and rounds each boundary to five decimal places. A role-only choice or usage record does not count as a payload. The separate first text-or-tool wait (`wait_text_s`) excludes reasoning. The client can fall back to the end time if a first observation is absent. The public power reader requires strictly positive intervals.

The client tracks the last payload for a fallback rate. A rate can instead come from engine counters. Neither the last payload timestamp nor a timestamp for a finish reason survives in these windows. A turn's finish label supplies no time. Experiment 142 uses the entire first-to-end interval. **There is no retrospective last-content → finish → close split.**

## What can be measured now

For adjacent serial requests the observed gap is the next start minus the previous end. The turn ledger separates gaps inside a turn from those between turns. All 60 requests contribute, including two short requests. The initial and final task margins are outside these 57 gaps.

| Session | Same turn, count / s | Between turns, count / s | All gaps, s | GPU Wh in gaps |
|---|---:|---:|---:|---:|
| A1 solo | 13 / 6.71877 | 3 / 1.20955 | 7.92832 | 0.061851 |
| B1 solo | 14 / 8.69778 | 4 / 1.83264 | 10.53042 | 0.075586 |
| B1 repeat, failed | 19 / 11.49712 | 4 / 1.82567 | 13.32279 | 0.100753 |

The pause is outside `end_s`. Its actual duration, tool work, bookkeeping and scheduling delay cannot be separated from these data. The audit never subtracts a fixed pause. It uses [the existing sensor integrator](../tools/maya_power.py) to partition energy from first start to final end. Gap energy is already included in 142's GPU Wh. The after-first J/token interval stays unchanged.

For the 58 requests with at least 32 generated tokens, the signed residual in milliseconds is

```text
1000 × (end_s − first_s) − (decode_ms + prefill_ms2 + decode_ms2)
```

The two single-span residuals below −1 s in the failed B1 repeat sum to **−7.13287 s**. Its two continued requests sum to **+0.04040 s**. The threshold is descriptive. All observations remain in the totals. A signed difference between separately timed intervals cannot identify close latency or its cause.

The audit separately checks 142's published rates. For each request the [engine convention](../tools/maya_resume.py) removes one first token per span, charges continuation prefill, excludes inserted tokens and weights the rate by generated tokens. The client removes one first token per request. The CSV's `effective_engine_s` uses that engine weighting. The residual uses the raw durations above. Empty cells indicate no matching observations.

## Optional capture on the serial client

The standalone observer uses only the Python standard library. Setting `MAYA_STREAM144=1` enables `begin()` in a client that explicitly calls it. Other settings return `None`. No client is modified automatically. Keep the existing request timestamps and power export intact.

1. Create a fresh observer per request. Pass elapsed seconds from **one request origin and one clock** throughout. Reuse the client's existing time samples wherever possible.
2. Call `choice` once per parsed choice with Boolean presence flags. Count either reasoning field, nonempty literal content, any tool-call entry and a nonempty finish reason independently. Use the same timestamp for simultaneous signals.
3. Inside the response context call `terminal` once when the marker is seen or the iterator ends cleanly. Record `close_s` immediately after context exit, before the pause. Discard interrupted captures without a terminal observation.
4. Optionally mark the end of the pause and the next request start, both relative to the **previous** request origin. Store only the returned numeric fields in serial request order. Leave missing values blank. No response objects, identifiers or finish strings enter the observer.

```python
from maya_stream144 import begin

probe = begin()
if probe is not None:
    # Synthetic seconds illustrating the separate hook points.
    probe.choice(0.10, reasoning=True)
    probe.choice(0.35, content=True)
    probe.choice(0.40, finish=True)
    probe.terminal(0.42, done=True)
    counts = probe.row(0.43, pause_end_s=0.84, next_start_s=0.92)
```

`last_content_s` covers literal content only. `last_payload_s` also covers reasoning and tools. The observer retains zero-length intervals and distinguishes marker termination from clean EOF. Missing, repeated or early finishes leave the finish-based split empty. Choice order resolves tied timestamps. Discard invalid or decreasing clock samples instead of correcting the original client data. Client-side marks include parsing and buffering. They do not measure display time, individual engine tokens, or remote shutdown.

```sh
python3 -B tools/maya_stream144_test.py
python3 -B tools/maya_stream144_audit.py
python3 -B tools/maya_stream144_audit.py --csv | cmp - docs/data/maya-stream144.csv
python3 -B tools/maya_rounds142.py --csv | cmp - docs/data/maya-rounds142.csv
```
