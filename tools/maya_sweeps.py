#!/usr/bin/env python3
"""Summarize short fixed-length generations and bracketed AVX2 timings."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

DATA = Path(__file__).resolve().parents[1] / "docs" / "data"


def sweeps():
    groups = defaultdict(list)
    with (DATA / "maya-draft.csv").open(newline="") as src:
        for record in csv.DictReader(src):
            key = int(record["run"]), float(record["cut"])
            groups[key].append(record)
    for (run, cut), group in groups.items():
        repeats = 1 if run == 96 else 2
        if sorted(int(r["case"]) for r in group) != sorted(list(range(12))*repeats):
            raise ValueError("unbalanced prompt set")
        def total(field):
            return sum(int(r[field]) for r in group)
        def rate(task):
            sample = [r for r in group if not task or r["task"] == task]
            return 1000*sum(int(r["tokens"]) for r in sample)/sum(int(r["ms"]) for r in sample)
        yield (run, cut, rate("code"), rate("plan"), rate(None), 100*total("accepted")/total("offered"))


def kernels():
    groups = defaultdict(list)
    with (DATA / "maya-iq1.csv").open(newline="") as src:
        for r in csv.DictReader(src):
            key = tuple(int(r[k]) for k in ("variant", "tokens", "blocks"))
            control = min(float(r["control1_us"]), float(r["control2_us"]))
            groups[key].append((int(r["round"]), control / float(r["variant_us"])))
    for key, group in sorted(groups.items()):
        if sorted(i for i, _ in group) != list(range(9)):
            raise ValueError("incomplete timing series")
        yield (*key, 100*(median(v for _, v in group)-1), sum(v > 1 for _, v in group))


if __name__ == "__main__":
    print("run cut code plan combined acceptance_pct")
    for row in sweeps():
        print("%d %.2f %.3f %.3f %.3f %.1f" % row)
    print("variant tokens blocks median_gain_pct wins")
    for row in kernels():
        print("%d %d %d %+.1f %d" % row)
