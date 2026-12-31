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
