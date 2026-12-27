#!/usr/bin/env python3
"""Compare the first 11 A1 requests. Visible text and tool equality are audited separately."""
import csv
from maya_power import intervals
from maya_resume import DATA, measure, requests


def table():
    groups = requests()
    with (DATA / "maya-decode.csv").open() as f:
        counters = list(csv.DictReader(f))
    reference = None
    for run, arm in (("105", "solo"), ("105", "repeat"), ("108", "solo"), ("109", "solo")):
        key = run, "A1", arm
        rows = groups[key][:11]
        fields = ("turn", "prompt", "output", "tools", "generated", "generated2", "limit")
        shape = [tuple(r[k] for k in fields) for r in rows]
        if reference is None:
            reference = shape
        if len(rows) != 11 or shape != reference:
            raise ValueError(f"request mismatch in {key}")
        measured = [measure(r) for r in rows]
        tokens = sum(n for n, _ in measured)
        seconds = sum(n / rate for n, rate in measured)
        spans = [r for r in counters if (r["run"], r["task"], r["arm"]) == key and int(r["request"]) <= 11]
        verified = sum(int(r["verified"]) for r in spans)
        cpu = sum(int(r["verified"]) * float(r["cpu_ms"]) for r in spans) / verified
        energy = "—"
        if (run, arm) != ("105", "solo"):
            records = intervals(DATA / f"maya-power-{run}-a1-{arm}.csv")[2]
            subset = [r for r in records if 3 <= r[0] <= 11]
            if len(subset) != 9:
                raise ValueError(f"incomplete power coverage in {key}")
            energy = f"{sum(r[3] + r[4] for r in subset) / 3600:.3f}"
        yield (f"| {run} {arm} | {tokens} | {verified} | {cpu:.2f} | {seconds:.2f} | "
               f"{tokens/seconds:.3f} | {energy} |")


if __name__ == "__main__":
    print("\n".join(table()))
