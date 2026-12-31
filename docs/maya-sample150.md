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

## Separating two waits inside fetch

**Diagnostic 226 · 30 December 2026 · Offline.** The [clock overlay](../tools/maya-ticks226.patch) extends observer 150 for a single gfx906 device and session. The pinned fetch kernel's built-in clock returns zero on gfx906 and the host falls back to elapsed time. Observer 150 already times the full stage with events. The new overlay uses [HIP wall-clock ticks](https://rocm.docs.amd.com/projects/HIP/en/docs-7.2.4/how-to/hip_cpp_language_extensions.html#timer-functions) to measure where its first workgroup spends time inside that interval. The original timing fields used by the planner remain unchanged.

| Report column | Measured scope |
|---|---|
| `fetch_us` | Full interval between the original stream events |
| `publish_poll_us` | Block zero polling for the host to publish the current sequence |
| `ready_poll_us` | Same block polling for the gate, up and down matrix flags, summed over all pulls |
| `remainder_us` | Fetch time left after subtracting the two polling intervals |
| `cpu_wait_us` | Separate wait for the CPU expert response, outside fetch |

Times are means **per sampled layer visit**. The report keeps path, width and pull count separate, including visits with zero pulls. `--group layer` retains the layer index too. Compare equal payloads. Width counts positions in one verification window. Every poll includes a host read and timer overhead, even when the data is ready. Some workgroups may still be copying while block zero polls. The remainder includes launch, synchronization, plan updates and data movement. It cannot establish PCIe bandwidth or the time saved by eliminating a wait.

The sampled launch uses two existing padding words in the mapped request. The publisher clears both before releasing the sequence. Only block zero writes the measurements, encoded as ticks plus one. The host checks both the sequence and completion after the usual forward synchronization. It queries `hipDeviceAttributeWallClockRate` in kHz once per observer. One millisecond corresponds to that many ticks. Missing, saturated, stale or inconsistent records invalidate the capture. The [reader](../tools/maya_ticks226.py) requires a complete footer, three original records followed by three matching clock records, a constant positive frequency, consistent matrix sizes and polling time within the stream interval.

### Offline checks

| Full model device build, Clang 23.1.8 | Original | With clocks |
|---|---:|---:|
| Fetch kernel code, bytes | 3,624 | 4,116 |
| Vector registers per thread | 18 | 22 |
| Scalar registers per wave | 66 | 68 |
| Shared bytes per workgroup | 704 | 704 |
| Register spills | 0 | 0 |
| Clock instruction pairs | 0 | 4 |

Each pair surrounds a polling loop in the generated gfx906 assembly. There is one for the sequence and one per matrix in the expert loop. Compiling with the observer gate off and reversing the patches each produced the original device object byte for byte. The [CPU fixture](../tools/maya_ticks226.cpp) checked the launch arguments for widths 1–16 and ran the original and both clock settings through 129 schedules each. Each arm checked 127,426,560 bytes, including 29 failed slots. The fixture also tested five counter boundaries and rejected 13 bad collections. These checks cover bookkeeping and data movement in a simulation. The actual clock frequency, synchronization cost and timing accuracy require hardware.

```sh
python3 -B tools/maya_ticks226_test.py
python3 -B tools/maya_ticks226.py --maya "$maya"
python3 -B tools/maya_ticks226.py --maya "$maya" --sanitize --inputs "$inputs" --clang "$clang"
python3 -B tools/maya_prepare.py --trial ticks226 --maya "$maya" --llama "$llama" --out "$out"
python3 -B tools/maya_prepare.py --verify "$out"
```

Use the [same isolated protocol](maya-pilot.md#measure-and-roll-back) as 150. The trial includes the 150 patch and uses its `DS4_TEST_SAMPLE150` switch. Run a control, the instrumented trial and a second control. Setting the switch to zero removes the samples. Restore the original executable to remove all instrumentation. Check prefix scores, tools, answers and files before comparing rates, time to first token, task time and GPU energy. Keep A1 and B1 in separate files. The observer changes the work being timed, so use uninstrumented builds for speed claims.

```sh
python3 -B tools/maya_ticks226.py --log "$capture" --group layer
python3 -B tools/maya_ticks226.py --log "$capture" --group width
```

## Long fetch and response intervals

**Diagnostic 315 · 31 December 2026.** The [archived Radeon VII runs](report-maya-gfx906.md#sampled-hip-stage-timing) used the fixed planner from 105 with observer 114. A1 passed four turns with matching tools and files. B1 passed five turns and 15 tests. The [new analysis](data/maya-wait315.csv) excludes 54 A1 and 23 B1 prefill visits. Each task had one session. The observer sampled one layer every third window. These measurements describe the older build only.

![Long fetch and final wait intervals in two historical sessions](img/maya-wait315.svg)

The long intervals occurred mainly during fetch. That stage includes host publication, waiting for data and transfer. An interval can be long because the GPU is doing useful work. The response wait covers only the delay still visible on the stream. CPU work overlaps earlier stages. The archive has no CPU assignment counts, so the reader marks them `unknown`.

| Task | Width | Sampled visits | Fetch ≥4 ms | Time in those fetches | Share of sampled session time |
|---|---:|---:|---:|---:|---:|
| A1 | 6 | 201 | 44 | 202.59 ms | 6.65% |
| B1 | 6 | 234 | 41 | 191.36 ms | 3.85% |
| B1 | 16 | 36 | 35 | 253.81 ms | 5.11% |

Width counts positions evaluated together in one session. Width 6 has coverage across all 40 layers in both sessions. A1 sampled only two visits at width 16. Compare the same widths, layers, CPU assignments and scheduled bytes before changing the planner. The percentages describe measured layer intervals. They cannot establish a speedup or a saving in joules.

```sh
python3 -B tools/maya_wait315.py | cmp - docs/data/maya-wait315.csv
python3 -B tools/maya_wait315.py --task A1 --log "$a1_sample150" --by-layer
python3 -B tools/maya_wait315.py --task B1 --log "$b1_ticks226" --clocks
```

The [reader](../tools/maya_wait315.py) accepts one complete serial capture per call. Supply its actual task and use `--clocks` only for 226. For either task it keeps width, distinct CPU expert count (0, 1–3, 4–6, 7+), pulls and scheduled bytes per visit separate. Add `--by-layer` to retain the layer. The archived `all` rows summarize the widths below them. The 226 poll rows are part of fetch. Do not add these overlapping rows.

Percentiles use nearest ranks. Small groups may have p99 equal to their maximum. Each cutoff includes the full duration of every qualifying interval. Visits at or above 4 ms also count toward 1 ms. The three percentage denominators for each cutoff are the interval total in that group, all measured stages in that group and all measured stages in the session. A blank percentage means its denominator was zero.

**Decision after migration.** Record host load and CPU pressure around each isolated run. Exclude interrupted runs and runs sharing real traffic from the comparison. If long response waits recur with zero CPU experts, check handoff and scheduling before changing expert placement. With sustained fetch delays, split publication from readiness using 226. Per-worker scheduling changes need repeated evidence from individual workers. Neither observer identifies workers. Keep the existing worker policy and test any later change between two controls with identical inputs. Separate concurrent traffic from serial runs. Verify each task, tools and files, then check decode speed, time to first token, task time, GPU Wh and whole-system joules per completed task where metered. CPU utilization alone cannot establish energy savings.

## Matching verification widths within a request

**Analysis 321 · 31 December 2026.** In the same historical sessions, fetching experts took longer at width 6 than at width 2 in every matched request and layer. The final CPU wait grew in fewer than half of those pairs. Check what happens inside fetch before adjusting the worker count on a quiet server.

![Layer time split by verification width, with cost per position](img/maya-width321.svg)

The [calculation](../tools/maya_width321.py) pairs widths within each request, turn and layer. It averages repeated observations at a given width first, then weights each pair equally. The [full table](data/maya-width321.csv) compares width 2, the shortest grouped path, with widths 3 through 6. Only widths 2, 3 and 6 reached all 40 layers in both sessions before matching. The single-position path has a different stage order. Wider windows were too sparse to match in A1.

| Task | Matched requests | Matched layers | Visits retained at width 2 / 6 | Longer fetch | Longer final wait | Extra fetch / extra layer time |
|---|---:|---:|---|---:|---:|---:|
| A1 | 6 | 37 | 100 of 261 / 66 of 201 | 58/58 | 25/58 | 2.124 / 3.043 ms (69.8%) |
| B1 | 6 | 38 | 209 of 437 / 123 of 234 | 83/83 | 39/83 | 2.157 / 3.100 ms (69.6%) |

Each pair is a different request and layer combination. Several pairs share a request. Giving each request equal weight still puts the increase in fetch above 2 ms in both tasks. At widths 3 and 4, the direction of the mean change in final wait can depend on the weighting. The two widths need separate observations, so the pairs can contain different tokens, routes and payloads. The archive cannot separate transfer time from host readiness.

**Cost per position.** Divide mean layer time by the number of positions evaluated together. At width 6 this cost fell by 24.8% in A1 and 21.5% in B1 relative to the width 2 matches. Rejected proposals still consume work. A draft choice needs the [measured cost per emitted token](maya-width156.md#experiment-156--measuring-serial-rounds), including draft and restore work. Compare long outputs and exact tools on fresh controls before crediting any gain.

**Room for a scheduling change.** Across all widths in [114](data/maya-wait315.csv), removing only the final CPU wait would shorten the measured layer intervals by 2.75% in A1 and 2.62% in B1 if all other work stayed fixed. This calculation excludes any changes inside fetch. It cannot predict end-to-end decode on rank131. Compare the separate publication and readiness counters in [226](#separating-two-waits-inside-fetch) under comparable [host pressure](host-pressure318.md). Keep zero CPU assignments and seven or more distinct CPU experts separate at each width.

```sh
python3 -B tools/maya_width321.py | cmp - docs/data/maya-width321.csv
python3 -B tools/maya_width321_test.py
```

## How to choose the next trial

Compare the same layer and width across runs. When a delay grows with scheduled bytes, check the [three-read kernel](maya-fetch-hip.md). Slow fetch with few or zero pulls warrants inspecting host readiness. When the exposed CPU wait dominates, check the [CPU path](maya-iq1-single.md) and expert assignment. A hot layer needs repeated evidence before changing the [cache budget](maya-policy.md). Scheduled bytes cannot establish actual bus traffic. Exposed wait measures only the part of CPU work that remains on the critical path.

## Offline validation

```sh
python3 -B tools/maya_sample150.py --maya "$maya"
python3 -B tools/maya_sample150.py --maya "$maya" --inputs "$inputs" --clang "$clang" --sanitize
```

The [CPU fixture](../tools/maya_sample150.cpp) uses extracted dispatch and sum code with synthetic event times. It checked 640 eligible forwards, 240 layer records and 1,200 evaluated positions across six grouping modes. Both paths covered all 40 layers. Seven injected failures invalidated their captures. [Additional tests](../tools/maya_sample150_test.py) check zero wait, distinct counts, legacy input and inconsistent records. Host address and undefined behavior sanitizers passed. Disabled host and device preprocessing matched the control with the switch omitted or zero. Enabled HIP and x86-64 syntax and exact patch reversal passed. Actual event cost and quality still require the Radeon VII.
