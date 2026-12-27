#!/usr/bin/env python3
"""Compare interleaved HIP grids, with inverse order on the same fixed feeds."""
import csv
import re
import struct
import sys
from pathlib import Path
from statistics import median

from maya_fixed import DATA, N, WIDTHS, read_log, require, schedule
from maya_windows import LAYERS, routes, sha

GRID = (60, 32, 60, 16, 60, 8, 60, 4)
JOBS = (64, 16, 64, 24, 64, 32, 64, 48)
STAMP = struct.Struct("<6I2Q11d")


def load(path, shift, direct=False, jobs=False):
    log = (path / "engine.log").read_text()
    require(f"grid85: shift={shift}" in log and "stamp82: wrote 115440 records" in log, "markers")
    require("stamp82: clock_rc=0 reported_khz=25000 blocks=60" in log, "device clock")
    data = (DATA / "maya-fixed-ids.csv").read_bytes()
    require(sha(data) == "67a5745fbb00868b9f653d8992b44966b357646252362b7234655c23f1a997d9", "input")
    ids = [list(map(int, line.split(b","))) for line in data.splitlines()]
    scores = read_log(path / "scores", ids, windows=True)
    trace = routes((path / "route.bin").read_bytes(), True)
    with (DATA / "maya-windows.csv").open() as src:
        ref = [r for r in csv.DictReader(src) if r["arm"] == "mapped"]
    bounds = iter(s.split()[1:] for s in log.splitlines() if s.startswith("feed82 "))
    stamps = iter(STAMP.iter_unpack((path / "stamps.bin").read_bytes()))
    result = []
    seq = last = prev = 0
    for i, ((text, width), (t, scores_i), r, base) in enumerate(zip(schedule(), scores, trace, ref, strict=True)):
        require((text, width) == (base["text"], int(base["width"])), "schedule")
        require(all(r[k] == base[k] for k in ("header_sha", "route_sha", "plan_sha")), "placement")
        require(all(t[k] == r[k] for k in ("cpu", "stream")), "expert counts")
        require(sha(b"".join(bytes.fromhex(q[3]) for q in scores_i)) == base["fp_sha"], "logits")
        cost = 0
        for offset in range(0, N, width):
            a, b, start, mid, stop = map(float, next(bounds))
            require((a, b) == (i, offset) and prev <= start < mid <= stop, "host timing")
            cost += stop - start
            prev = stop
            mode = (len(result) + shift) % 2
            blocks = 60 if direct else GRID[(len(result) + shift) % len(GRID)]
            ticks = cpu_ms = 0
            job = JOBS[(len(result) + shift) % len(JOBS)]
            for layer in range(LAYERS):
                seq += 1
                q, l, w, groups, streamed, done, begin, end, arrival, *times = next(stamps)
                require(q == seq == done and l == layer and w == width, "completion")
                marker = blocks + int(direct and mode and streamed > 0)
                if jobs:
                    active = (groups & 0xffffff) != 0
                    marker = job if active else 0
                    compute, computed = times[5:7]
                    if active:
                        require(arrival <= compute <= computed <= mid, "CPU timing")
                        cpu_ms += computed - compute
                    else:
                        require(compute == computed == 0, "inactive CPU timestamp")
                require(groups >> 24 == marker and start <= arrival <= mid, "grid or timestamp")
                require(0 < begin <= end and begin >= last, "device timing")
                ticks += end - begin
                last = end
            if jobs:
                require(cpu_ms > 0, "missing CPU measurements")
                result.append((i, width, job, stop-start, cpu_ms))
            else:
                result.append((i, width, mode if direct else blocks, stop-start, ticks))
        require(abs(cost-t["feed_ms"]-t["read_ms"]) < .001, "elapsed")
    require(seq == 115440 and next(stamps, None) is None and next(bounds, None) is None, "trace length")
    return result


def compare(left, right, direct=False):
    baseline = 0 if direct else 60
    pairs = []
    for a, b in zip(load(left, 0, direct), load(right, 1, direct), strict=True):
        require(a[:2] == b[:2] and (a[2] == baseline) != (b[2] == baseline), "pair")
        control, test = (a, b) if a[2] == baseline else (b, a)
        if a[0] >= 6:
            pairs.append((*test[:3], control[3], test[3], control[4], test[4], a[2] == baseline))
    for grid in ((1,) if direct else GRID[1::2]):
        for width in (0, *WIDTHS):
            rows = [r for r in pairs if r[2] == grid and (not width or r[1] == width)]
            c = sum(r[3] for r in rows)
            t = sum(r[4] for r in rows)

            def gain(col, first=None):
                return round(100*median(r[col]/r[col+1]-1 for r in rows if first is None or r[-1] == first), 3)

            yield dict(blocks=60 if direct else grid, width=width, feeds=len(rows), control_ms=round(c, 3),
                       test_ms=round(t, 3), aggregate_pct=round(100*(c/t-1), 3),
                       median_pct=gain(3), device_median_pct=gain(5),
                       control_first_pct=gain(3, True), control_last_pct=gain(3, False))


if __name__ == "__main__":
    direct = sys.argv[1:2] == ["--direct"]
    args = sys.argv[1 + int(direct):]
    if len(args) != 2:
        raise SystemExit("usage: maya_grid.py [--direct] left_dir right_dir")
    results = list(compare(*map(Path, args), direct=direct))
    writer = csv.DictWriter(sys.stdout, fieldnames=results[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(results)
