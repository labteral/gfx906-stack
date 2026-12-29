#!/usr/bin/env python3
"""Integrate GPU sensor readings over client intervals. No coverage extrapolation."""
import csv
import math
import sys
from pathlib import Path


def integrate(samples, start, end):
    """Trapezoids with linearly interpolated interval boundaries."""
    if not samples[0][0] <= start < end <= samples[-1][0]:
        raise ValueError("uncovered interval")
    joules = 0.0
    for (a, p), (b, q) in zip(samples, samples[1:]):
        l, r = max(a, start), min(b, end)
        if r <= l:
            continue
        if b - a > 0.5:
            raise ValueError("telemetry gap exceeds 0.5 s")
        joules += (r-l) * (p + (q-p) * ((l-a)+(r-a)) / (2*(b-a)))
    return joules


def intervals(path):
    with path.open() as f:
        samples = [(float(r["time_s"]), float(r["watts"])) for r in csv.DictReader(f)]
    if (len(samples) < 2 or any(not math.isfinite(t) or not 0 <= w <= 500 for t,w in samples)
            or any(t >= u for (t,_),(u,_) in zip(samples, samples[1:]))):
        raise ValueError("check power input")
    with path.with_name(path.stem + "-requests.csv").open() as f:
        requests = list(csv.DictReader(f))
    output = []
    prev = 0
    for i, row in enumerate(requests, 1):
        a,b,c = (float(row[k]) for k in ("start_s", "first_s", "end_s"))
        n = int(row["generated"])
        if int(row["request"]) != i or not prev <= a < b < c or not math.isfinite(c) or n <= 0:
            raise ValueError("invalid request interval")
        prev = c
        if a < samples[0][0] or c > samples[-1][0]:
            continue
        output.append((i, b-a, c-b, integrate(samples,a,b), integrate(samples,b,c), n-1))
    if not output:
        raise ValueError("no complete requests")
    return samples, requests, output


def matched(path):
    """Join sensor windows to the session before selecting complete intervals."""
    _, _, run, task, arm = path.stem.split("-")
    with path.with_name("maya-resume.csv").open() as f:
        rows = [r for r in csv.DictReader(f)
                if (r["run"], r["task"], r["arm"]) == (run, task.upper(), arm)]
    samples, requests, output = intervals(path)
    if len(rows) != len(requests):
        raise ValueError("unmatched power and session data")
    for r, w in zip(rows, requests):
        ttft = (float(w["first_s"]) - float(w["start_s"])) * 1000
        if (w["request"] != r["request"] or int(w["generated"]) != int(r["generated"]) + int(r["generated2"])
                or not math.isclose(ttft, float(r["ttft_ms"]), rel_tol=0, abs_tol=0.02)):
            raise ValueError(f"unmatched token count or timing for request {r['request']}")
    return rows, samples, requests, output


def turns(path):
    """Only compare complete turns, grouped using the published session ledger."""
    rows, _, _, output = matched(path)
    by_id = {r[0]: r for r in output}
    for turn in dict.fromkeys(r["turn"] for r in rows):
        ids = [int(r["request"]) for r in rows if r["turn"] == turn]
        if all(i in by_id for i in ids):
            _, _, durations, before, after, tokens = zip(*(by_id[i] for i in ids))
            yield turn, sum(tokens), sum(after)/sum(durations), sum(after)/sum(tokens), (sum(before)+sum(after))/3600


def report(path):
    samples, requests, output = intervals(path)
    prev = float(requests[-1]["end_s"])
    ids, waits, durations, before, after, tokens = zip(*output)
    print(f"{path.stem}: requests {ids[0]}–{ids[-1]} of {len(requests)}")
    print(f"To first token: {sum(before):.1f} J, {sum(before)/sum(waits):.1f} W")
    print(f"After first token: {sum(after):.1f} J, {sum(after)/sum(durations):.1f} W, "
          f"{sum(tokens)} tokens, {sum(tokens)/sum(after):.4f} tok/J")
    print(f"Requests only: {(sum(before)+sum(after))/3600:.3f} Wh")
    if len(output) == len(requests):
        print(f"First request through last response: "
              f"{integrate(samples,float(requests[0]['start_s']),prev)/3600:.3f} Wh")


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        report(Path(arg))
