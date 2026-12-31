#!/usr/bin/env python3
"""Summarize sparse layer events. Shares describe measured intervals only."""
import csv
import math
from pathlib import Path
from statistics import median

DATA = Path(__file__).resolve().parents[1] / "docs" / "data"
STAGES = ("entry", "query", "kv", "output", "router_shared", "resident",
          "transfer", "experts", "wait", "finish")


def samples(path, *, include_request=False):
    previous = None
    with path.open() as stream:
        for record in csv.DictReader(stream):
            request, turn, window, layer, width, branch = (
                int(record[k]) for k in ("request", "turn", "window", "layer", "width", "path"))
            times = [float(record[k + "_ms"]) for k in STAGES]
            if (not 1 <= width <= 16 or branch != (1 if width == 1 else 2)
                    or request < 1 or turn < 1 or window < 1 or window % 3 != 1
                    or layer != (window - 1) // 3 % 40
                    or any(not math.isfinite(t) or t < 0 for t in times) or sum(times) <= 0):
                raise ValueError(f"{path.name}: invalid sample at window {window}")
            if previous is not None:
                req, tr, win = previous
                if request < req or turn < tr or window != win + 3:
                    raise ValueError(f"{path.name}: sample order at window {window}")
            previous = request, turn, window
            if record["phase"] not in ("prefill", "decode"):
                raise ValueError(f"{path.name}: unknown phase")
            if record["phase"] == "decode":
                visit = (turn, layer, width, times)
                yield (request, *visit) if include_request else visit


def metrics(rows):
    if not rows:
        raise ValueError("empty stage sample")
    sums = [sum(col) for col in zip(*(row[-1] for row in rows))]
    total = sum(sums)
    groups = [sum(sums[:4]), sums[4], sums[6], sums[5] + sums[7], sums[8], sums[9]]
    return [100 * value / total for value in groups], median(row[-1][8] for row in rows)


def table():
    for path in sorted(DATA.glob("maya-stages-114-*.csv")):
        task, arm = path.stem.split("-")[-2:]
        rows = list(samples(path))
        if {r[1] for r in rows} != set(range(40)):
            raise ValueError(f"{path.name}: incomplete layer coverage")
        for group, subset in [("All", rows), ("1", [r for r in rows if r[2] == 1]),
                              ("2+", [r for r in rows if r[2] > 1])]:
            if not subset:
                continue
            shares, wait = metrics(subset)
            cells = " | ".join(f"{p:.1f}%" for p in shares)
            yield f"| {task.upper()} {arm} | {group} | {len(subset)} | {cells} | {wait * 1000:.1f} |"


if __name__ == "__main__":
    print("\n".join(table()))
