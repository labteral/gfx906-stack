"""Reconcile public rank-131 request gaps with experiment 142. No private inputs."""
import csv
import math
import sys

from maya_power import integrate, matched
from maya_resume import DATA, measure, requests

OUT = DATA / "maya-stream144.csv"


def audit(key, rows, ref):
    run, task, arm = key
    path = DATA / f"maya-power-{run}-{task.lower()}-{arm}.csv"
    _, samples, windows, power = matched(path)
    if len(power) != len(rows) or len(windows) != len(rows):
        raise ValueError("incomplete client or power coverage")
    gaps = [[], []]
    gap_j = tokens = client_tokens = 0
    elapsed = stream = stream_j = 0.0
    residuals = [[], []]
    for i, (row, window, reading) in enumerate(zip(rows, windows, power)):
        if i:
            a = float(windows[i - 1]["end_s"])
            b = float(window["start_s"])
            gaps[int(rows[i - 1]["turn"] != row["turn"])].append(b - a)
            if b > a:
                gap_j += integrate(samples, a, b)
        n, rate = measure(row)
        if n < 32:
            continue
        tokens += n
        elapsed += n / rate
        client_tokens += reading[5]
        stream += reading[2]
        stream_j += reading[4]
        raw_ms = row["decode_ms"] + row["prefill_ms2"] + row["decode_ms2"]
        residuals[int(row["generated2"] > 0)].append(1000 * reading[2] - raw_ms)

    single, resumed = residuals
    timed = len(single) + len(resumed)
    # Include short requests in the energy partition and omit the external task margins.
    total_j = gap_j + sum(p[3] + p[4] for p in power)
    checks = dict(requests=len(rows), timed=timed, spans=timed + len(resumed), tokens=tokens,
                  engine_tps=tokens / elapsed, client_tps=client_tokens / stream,
                  interval_s=sum(p[1] + p[2] for p in power) + sum(map(sum, gaps)),
                  gpu_wh=total_j / 3600, gpu_j_per_streamed_token=stream_j / client_tokens)
    if client_tokens != tokens - timed or not all(
            math.isclose(value, float(ref[field]), rel_tol=0, abs_tol=0.00000051)
            for field, value in checks.items()):
        raise ValueError("interval accounting differs from experiment 142")
    # The 30 tok/s scenario changes only eligible first-payload-to-exit intervals.
    # Preserve all TTFTs, short responses, inter-request gaps and task margins.
    task_s = float(ref["task_s"])
    first_s = sum(p[1] for p in power)
    short_s = sum(p[2] for p, r in zip(power, rows) if measure(r)[0] < 32)
    margins = task_s - checks["interval_s"]
    remaining = first_s + short_s + sum(map(sum, gaps)) + margins
    if margins < 0 or not math.isclose(remaining + stream, task_s, rel_tol=0, abs_tol=0.000001):
        raise ValueError("unaccounted task time")
    # The first prefill for each request is the one overlapping client TTFT.
    # A resumed prefill belongs to the later time interval.
    initial_read = sum(r['read'] for r in rows)
    first_prefill = sum(r['prefill_ms'] for r in rows) / 1000
    longest = sorted(range(len(rows)), key=lambda i: -power[i][1])[:3]
    if any(r['read'] + r['reused'] != r['prompt'] for r in rows):
        raise ValueError("first-span prompt count")
    valid = ref["quality"] == "pass"
    below = [x for x in single if x < -1000]
    return dict(run=run, task=task, arm=arm, quality=ref["quality"], requests=len(rows),
                timed=timed, resumed_timed=len(resumed),
                same_turn_gaps=len(gaps[0]), same_turn_s=sum(gaps[0]),
                turn_changes=len(gaps[1]), between_turn_s=sum(gaps[1]), gap_wh=gap_j / 3600,
                timed_first_to_end_s=stream, effective_engine_s=elapsed,
                timed_after_first_tokens=client_tokens, all_first_payload_s=first_s, short_after_first_s=short_s,
                first_span_read=initial_read, first_span_prefill_s=first_prefill,
                first_payload_wh=sum(p[3] for p in power)/3600,
                longest_three_first_s=sum(power[i][1] for i in longest),
                longest_three_read=sum(rows[i]["read"] for i in longest),
                task_margins_s=margins, task_s=task_s, scenario30_task_s=remaining + client_tokens / 30 if valid else "",
                single_residual_ms=sum(single), resumed_residual_ms=sum(resumed) if resumed else "",
                single_below_minus_1s=len(below), below_sum_ms=sum(below) if below else "")


def reference():
    with (DATA / "maya-rounds142.csv").open(newline="") as src:
        whole = [r for r in csv.DictReader(src) if r["run"] == "131" and r["turn"] == "0"]
    ledger = requests()
    result = []
    for task, arm in (("A1", "solo"), ("B1", "solo"), ("B1", "repeat")):
        ref, = (r for r in whole if (r["task"], r["arm"]) == (task, arm))
        key = ("131", task, arm)
        row = audit(key, ledger[key], ref)
        result.append({k: f"{v:.6f}" if isinstance(v, float) else str(v) for k, v in row.items()})
    return result


if __name__ == "__main__":
    rows = reference()
    if sys.argv[1:] == ["--csv"]:
        writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    elif len(sys.argv) == 1:
        with OUT.open(newline="") as src:
            if list(csv.DictReader(src)) != rows:
                raise SystemExit("stream144 reference mismatch")
        print("PASS  three serial sessions, request gaps, rates and energy partition")
    else:
        raise SystemExit("usage: maya_stream144_audit.py [--csv]")
