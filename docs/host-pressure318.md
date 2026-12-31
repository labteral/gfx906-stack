# Host load around one run

Use the [Linux reader](../tools/host_pressure318.py) to check whether the controls and a trial had comparable background load. It takes four point samples on the machine serving the model and does no polling. It never submits a request, changes affinity or stops a service. There are no new Radeon measurements here.

## Collect on a test host

Keep the same warm model state throughout all three intervals. At each boundary, take one snapshot outside the timed client code. Use comparable observation periods before and after the task. Avoid including model loading, power sensor setup or unrelated benchmarks in these periods. Use the same boundaries in each arm of control → trial → control. If a live request arrives, leave the service alone and exclude the affected comparison.

```sh
umask 077
run=$(mktemp -d)
reader=tools/host_pressure318.py
python3 -B "$reader" snapshot > "$run/before.json"
# Observe the loaded service with the test client idle.
python3 -B "$reader" snapshot > "$run/start.json"
# Run the existing task with its own client timers and continuous power readings.
python3 -B "$reader" snapshot > "$run/end.json"
# Observe the loaded service with the test client idle again.
python3 -B "$reader" snapshot > "$run/after.json"
```

For a long-lived engine, use `snapshot --pid "$engine_pid"` at all four boundaries to include its CPU time. Supply the process ID of the actual inference engine. For a one-shot command, omit this option at every boundary. The reader rejects an exited or replaced engine and inconsistent coverage.

Keep the snapshots private. They include system boot time, CPU indices, monotonic timestamps and optionally a process ID and start time. The report omits them. Set `task` to `A1`, `B1` or `Qwen4` and `sessions` to the number of simultaneous benchmark clients. Supply `outcome` from the independent quality checks and `other_requests` from independent service accounting over **all three intervals**. Include requests already in flight at the first boundary. Omit the corresponding flag when a value is unknown. Never infer zero requests from low CPU usage.

```sh
python3 -B "$reader" report "$run/before.json" "$run/start.json" \
  "$run/end.json" "$run/after.json" --task "$task" --sessions "$sessions" \
  --outcome "$outcome" --other-requests "$other_requests"
```

| Evidence | Decision | Exit |
|---|---|---|
| Failed or interrupted task, or any outside request | `exclude` | 1 |
| Outcome or request count missing and no known failure | `unknown` | 1 |
| Passed task and zero outside requests | `review` | 0 |
| Invalid counters, changed coverage or reversed samples | Input error | 2 |

A single client is `serial`. Several clients are `aggregate`. Keep tasks and client counts separate. A `review` result still requires matching inputs, output quality, sensor coverage and comparable controls. If the two idle periods or controls differ materially, retain the evidence as a diagnostic and defer the comparison. Do not divide tokens per second by CPU utilization to correct for contention.

## What the counters mean

* The [kernel CPU counters](https://docs.kernel.org/filesystems/proc.html) give the share of total CPU ticks spent in user, nice, system and interrupt work. `busy_cpus` scales that fraction by the number of online logical CPUs. Guest time is already counted. The report separates I/O wait and virtual CPU steal. A decrease in any field, including I/O wait, invalidates the interval.
* Optional `engine_cpu_s` sums [user and system ticks](https://man7.org/linux/man-pages/man5/proc_pid_stat.5.html) across the named process's threads and converts them to seconds using the host tick rate. It excludes child processes. `engine_cpus` divides that time by the elapsed interval. Both fields are `null` without a PID. Engine CPU time includes spinning, inference and other work within the process. A reduction can accompany slower responses. Compare both idle intervals and the complete task alongside measured energy.
* [Pressure stall information](https://docs.kernel.org/accounting/psi.html) reports elapsed microseconds with at least one task waiting (`some`) or all active tasks stalled (`full`). System-wide CPU `full` is undefined and omitted. Compare `stalls_us` to `wall_us` for each resource independently. Stalls can overlap. Unavailable series stay `null`. The clock estimate uses the midpoints of the two reads. `read_error_us` bounds uncertainty from their duration alone.
* The host counters cover the whole running Linux instance, including the test itself. They cannot identify which worker lost time, determine how much energy was used, attribute interference to a process or rule out a brief external burst. Use the [Maya worker observations](maya-workers317.md) or [Qwen 4 verifier stages](qwen4-wait316.md) separately. Keep the client's own TTFT, decode time, whole-task duration and metered energy as the outcome measures.

Run `python3 -B tools/host_pressure318_test.py` offline to check the arithmetic, missing inputs, resets and filtering. On Linux this also reads one real snapshot. To stop using the reader, omit the four reads and the report. Nothing is installed.

## 319 · Actual CPU pool size

On a shared CPU, fewer threads can leave more time for the workers that already hold jobs. Restricting the tickets a worker can take may still leave it spinning. First check whether workers lose execution time and whether that delays the GPU. Keep the scheduling policy unchanged. No model speed or energy gain has been measured for this trial.

| Engine | Count at startup | Total CPU participants |
|---|---|---:|
| [Maya](https://github.com/mw00/project-maya/blob/51748ca0ee993e970e7dd15f06bbac624531e102/src/ds4/ds4_model.cu#L14340-L14361) | `--cpu-threads 15`, including the service thread | 15 |
| Maya candidate | `--cpu-threads 12`, including the service thread | 12 |
| [Qwen 4 on Strata](https://github.com/Niko1221/Strata/blob/53f58154dc32c889d34be7ccd2a0985fc4fa97c7/engine/src/program/generate.cpp#L11489-L11494) | 14 pool workers plus the host thread | 15 |

Maya treats a positive count as a cap and skips the measured lane choice. Give **both** controls an explicit count. Keep the same physical core set available, NUMA layout, reader count, spin interval, initial expert profile and fixed planning costs. The three stored [rank131 startup summaries](maya-startup155.md) all reported 15 participants. The earlier [28-thread run](report-maya-gfx906.md) used SMT and short prompts without tools. Its outputs do not establish A1 or B1 quality with fewer physical cores.

For Qwen 4 the [earlier Radeon Pro VII test](report-qwen4-gfx906.md#ab-of-switches-and-options-without-code-changes) already found 7 and 10 workers neutral against 14. Skip an idle rerun. Only revisit pool size if comparable load recurs alongside material [response waits](qwen4-wait316.md). Hold the PCIe share, cache allocation, draft and accepted work fixed for the diagnostic. Verify window hashes and then free output. Keep the existing HIP start policy.

### Read-only checks during a future trial

For a persistent engine, add `--scheduler` to `snapshot --pid "$engine_pid"` at all four boundaries. The reader counts [scheduling policies](https://man7.org/linux/man-pages/man7/sched.7.html) from field 41 of [each thread's stat record](https://man7.org/linux/man-pages/man5/proc_pid_stat.5.html). The histogram includes driver and service threads. It cannot identify the pool by itself. A changed histogram or inconsistent coverage invalidates this diagnostic. Equal histograms cannot rule out changes between samples. No thread names or IDs are retained in the histogram.

Pass the private startup log and **expected total including the caller** for each arm. The engine summary can be checked even when a one-shot command has no persistent PID.

```sh
python3 -B tools/host_pressure318.py report "$run/before.json" "$run/start.json" \
  "$run/end.json" "$run/after.json" --task "$task" --sessions 1 \
  --outcome "$outcome" --other-requests "$other_requests" \
  --pool-log "$engine_log" --expect-total "$expected"
```

Use the [worker observer](maya-workers317.md) only for the 15-participant diagnosis. Its guard intentionally skips smaller pools. For a live 15 → 12 → 15 comparison remove all observers, use three fresh isolated processes and check [startup parity](maya-startup155.md) independently. Use identical input sequences, check every answer, tool result and file, and compare each input against both controls. Run A1 and B1 separately. A short win still needs a complete task and a repeat. Reject failed tasks even if a control also fails. Report engine CPU seconds per generated token, TTFT, decode rate, task seconds and metered GPU and host energy separately. The process counter includes prefill and any gaps within the task. Revert by restoring the original launch arguments.

### CPU correctness before testing on Radeon VII

```sh
python3 -B tools/maya_quant312.py --maya "$maya" --llama "$llama" --pool-check
```

The [native harness](../tools/maya_quant312.py) starts fresh processes with 14, 11 and 14 background workers plus the caller. It checks the constructed pool, the stock Q8_K path, row reader, ticket counts and complete scratch buffers. The [pinned 131 function](maya-quant312.md) runs with one NUMA partition and synthetic weights. The trial uses 12 because the [36 gate jobs for one expert](maya-bands313.md) divide evenly across 12 participants. The 80 down jobs still have an uneven final group. The fixture uses the pool constructor's 200 µs idle spin and no placement controls. Its purpose is output parity.

| M1 Max check per arm | Cases | Counted jobs | Buffer snapshots | Compared bytes |
|---|---:|---:|---:|---:|
| Five input patterns and a four-bank rotation, both down formats | 12 | 7,488 | 30 | 17,256,448 |

All bytes matched in each 15 → 12 → 15 comparison, including the repeated last bank and unused guard space. Job counts refer to one final pass across the banks. This synthetic check does not exercise live routing, tools, GPU kernels or the Xeon scheduler.

The [Linux x86-64 rerun](https://github.com/labteral/gfx906-stack/actions/runs/52891501764/job/163744350924) also matched 17,256,448 bytes across the 12 cases. Each host compared its own outputs across participant counts.
