#!/usr/bin/env python3
"""Compare CPU work sizes on matched feeds from two opposite schedules."""
import csv
import sys
from pathlib import Path
from statistics import median

from maya_grid import JOBS, WIDTHS, load, require


def compare(left, right):
    pairs = []
    for a, b in zip(load(left, 0, jobs=True), load(right, 1, jobs=True), strict=True):
        require(a[:2] == b[:2] and (a[2] == 64) != (b[2] == 64), "unmatched feeds")
        if a[0] < 6:
            continue
        control, test = (a, b) if a[2] == 64 else (b, a)
        pairs.append((test[2], test[1], control[3], test[3], control[4], test[4], a[2] == 64))
    for job in JOBS[1::2]:
        for width in (0, *WIDTHS):
            rows = [r for r in pairs if r[0] == job and (not width or r[1] == width)]
            c = sum(r[2] for r in rows)
            t = sum(r[3] for r in rows)

            def gain(col, first=None):
                return round(100*median(r[col]/r[col+1]-1 for r in rows if first is None or r[-1] == first), 3)

            yield dict(job_rows=job, width=width, feeds=len(rows), control_ms=round(c, 3),
                       test_ms=round(t, 3), aggregate_pct=round(100*(c/t-1), 3),
                       median_pct=gain(2), cpu_median_pct=gain(4),
                       control_first_pct=gain(2, True), control_last_pct=gain(2, False))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: maya_jobs.py left_dir right_dir")
    results = list(compare(*map(Path, sys.argv[1:])))
    writer = csv.DictWriter(sys.stdout, fieldnames=results[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(results)
