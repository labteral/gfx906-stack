# Where a single DeepSeek session waits

**Diagnostic 150, 29 December 2026.** The [previous sample](img/maya-stages.svg) attributed 55.5% of measured layer time in A1 and 55.0% in B1 to the fetch interval. That earlier build used a different expert policy and instrumentation. The interval included time waiting for the host to publish work. A faster copy might save little if most time goes into preparation. Recheck that split before choosing what to optimize.

The [optional observer](../tools/maya-sample150.patch) runs on the public rank131 reconstruction with the [serial counters](maya-rounds142.md). Its scope is one device, one session, 40 trunk layers, 384 experts and six selected experts per position. It ignores prompt processing and samples eligible asynchronous target forwards, including plain decode steps. A forward may evaluate several proposed positions in one session.

## How to measure

1. Follow the [pilot guide](maya-pilot.md) with `--trial sample150`. It enables `-DDS4_TEST_SAMPLE150=1` for both C++ and HIP in a clean build. The shared header changes function signatures. Rebuild all its consumers together.
2. Run an isolated control, observation, control sequence on the same prefix. Keep the existing rank table and planner settings. Leave `DS4_PROF`, `DS4_LAYOUT_PROBE`, graphs and `DS4_STREAM_ZC_NOWAIT` off. Use the trial environment with `DS4_TEST_SAMPLE150=1` only for the middle pass. Keep A1 and B1 in separate processes and capture stderr privately from start to normal teardown.
3. Check exact outputs, routing settings, eligible counts and first-token and task timing in all three passes. Record GPU energy and joules per output token. Event recording and logging can affect scheduling. Use the controls to quantify that effect. Confirm any candidate separately with the observer removed.
4. Use the control environment to stop recording. Return to the original build to remove the instrumentation.

```sh
python3 -B tools/maya_sample150.py --log "$capture" --group path
python3 -B tools/maya_sample150.py --log "$capture" --group width
python3 -B tools/maya_sample150.py --log "$capture" --group layer-width
python3 -B tools/maya_sample150.py --log "$capture" --group cpu
python3 -B tools/maya_sample150.py --log "$capture" --group width-cpu
python3 -B tools/maya_halves159.py --log "$capture"
```

The [reader](../tools/maya_sample150.py) emits numeric CSV. It expects one complete process with a `sample150_end` footer. If teardown was unavailable, supply `--windows` only with an independent count of eligible forwards from that same process. A round total can include other paths. Missing triples, duplicate sessions, inconsistent layer sizes, impossible assignments and failed measurements invalidate the capture. Keep raw logs private.

The [early and late layer comparison](maya-halves159.md) matches widths, scheduled pulls and bytes per pull within a session. Check the counts and exclusions before interpreting a difference.

## Experiment 176 · Does the wait cluster on busy CPU layers?

![Distribution of CPU expert counts by number of positions evaluated together](img/maya-groups176.svg)

In the [rank 131 replay](data/maya-ready169.csv), 21,597 of 72,600 layer visits (29.7%) assigned at least seven distinct experts to the CPU. The proportion rose from 1.7% at width two to 85.3% at width six. Repeated assignments matter. The 420,595 CPU picks represent 412,649 distinct expert groups. The [multiplicity table](data/maya-reuse.csv) confirms that none of the groups needed a second eight-position job. The replay mixes prompt and generation. It contains no wait times. The earlier stage captures have wait times but lack matching CPU counts. The two datasets cannot be joined by layer and width.

The revised observer writes `sample150g`. A single position has unique picks. For a window, the service already counts distinct misses before the split. Every pull takes an entire group, so subtracting the pull count gives the number left on CPU. The service publishes both counts and the sequence in the same 64-bit atomic word as before. The observer adds no event, synchronization or route ID.

The `cpu` report shows the distribution of exposed wait across 0, 1–3, 4–6 and at least 7 distinct CPU experts, separately for the token and window paths. `width-cpu` keeps every width separate as well. Wait share divides accumulated wait by total wait in the same path and width selection. A blank share means no recorded wait in that selection. Median and nearest-rank p95 are microseconds per sampled layer visit. The original reports still accept old `sample150` records. The CPU breakdown requires a complete new capture and rejects a mixture of versions.

Check the number of samples and the wait share by width before considering a threshold for the [ready queue](maya-queue169.md). A high count can coincide with more transfer work and more time to hide CPU work. Only a paired run can determine the effect of queueing.

[Pairing down jobs](maya-pair179.md) is a separate hypothesis for busy layers. Check `width-cpu` first. The trial needs at least seven RAM experts serving exactly one position each and keeps the original producer order.

## What each interval covers

| Column | Meaning |
|---|---|
| `attention` | Layer entry, Engram reads and attention |
| `router_shared` | Routing and shared expert work since attention |
| `resident` | Early gate/up on resident experts for one position. Zero on the grouped path |
| `fetch` | Host publication, readiness and GPU fetch on the main stream |
| `gate`, `down` | Routed projections, including their activation quantization and grouped setup |
| `wait` | Exposed wait for the CPU response after overlapping work |
| `combine`, `post` | Final weighted sum and remaining layer work, including any final device copy |
| `routed` | Subtotal of resident, gate and down. Excluded from the sum of the nine intervals |
| `pulls`, `scheduled_bytes` | Planned expert pulls and three matrix lengths rounded individually to 16 bytes per pull |
| `cpu_picks` | Assignments left on CPU after selecting transfers. Repeated experts can count more than once |

Path 1 runs the token route and waits before down. Path 2 runs a grouped window and waits after down. Both retain their original ordering and wait kernels. Time columns divide summed microseconds by evaluated positions in the **sampled layers**. They do not measure time per generated token. Pooled layer and width keys are −1 and 0. Check sample counts and coverage. The deterministic cadence can favor repeating patterns.

The first eligible forward is numbered 1. Every eighth forward starting there records layers `(i + 0, i + 13, i + 27) mod 40`, where `i` starts at zero and advances once per sampled forward. One rotation spans 40 triples. The observer reuses at most 30 events, reads them after the ordinary stream synchronization and joins lane counts by sequence number. It adds no stream synchronization, device copy or wait kernel. The output contains no expert identities, prompt or generated text.

## How to choose the next trial

Compare the same layer and width across runs. When a delay grows with scheduled bytes, check the [three-read kernel](maya-fetch-hip.md). Slow fetch with few or zero pulls warrants inspecting host readiness. When the exposed CPU wait dominates, check the [CPU path](maya-iq1-single.md) and expert assignment. A hot layer needs repeated evidence before changing the [cache budget](maya-policy.md). Scheduled bytes cannot establish actual bus traffic. Exposed wait measures only the part of CPU work that remains on the critical path.

## Offline validation

```sh
python3 -B tools/maya_sample150.py --maya "$maya"
python3 -B tools/maya_sample150.py --maya "$maya" --inputs "$inputs" --clang "$clang" --sanitize
```

The [CPU fixture](../tools/maya_sample150.cpp) uses extracted dispatch and sum code with synthetic event times. It checked 640 eligible forwards, 240 layer records and 1,200 evaluated positions across six grouping modes. Both paths covered all 40 layers. Seven injected failures invalidated their captures. [Additional tests](../tools/maya_sample150_test.py) check zero wait, distinct counts, legacy input and inconsistent records. Host address and undefined behavior sanitizers passed. Disabled host and device preprocessing matched the control with the switch omitted or zero. Enabled HIP and x86-64 syntax and exact patch reversal passed. Actual event cost and quality still require the Radeon VII.
