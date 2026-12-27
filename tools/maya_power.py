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


def report(path):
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
        if int(row["request"]) != i or not prev <= a < b < c or n <= 0:
            raise ValueError("invalid request interval")
        prev = c
        if a < samples[0][0] or c > samples[-1][0]:
            continue
        output.append((i, b-a, c-b, integrate(samples,a,b), integrate(samples,b,c), n-1))
    if not output:
        raise ValueError("no complete requests")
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
