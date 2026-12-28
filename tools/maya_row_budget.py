#!/usr/bin/env python3
"""Compute verified-row budgets at unchanged speculative efficiency."""
import csv
from collections import defaultdict

from maya_resume import DATA, measure


def budgets():
    groups = defaultdict(list)
    with (DATA / "maya-decode.csv").open() as counters, (DATA / "maya-resume.csv").open() as requests:
        spans = csv.DictReader(counters)
        for r in csv.DictReader(requests):
            key = tuple(r.pop(k) for k in ("run", "task", "arm"))
            row = {k: int(v) for k, v in r.items() if k not in ("wall_ms", "ttft_ms")}
            n, rate = measure(row)
            for j, count in enumerate((row["generated"], row["generated2"]), 1):
                if not count:
                    continue
                q = next(spans)
                if (tuple(q[k] for k in ("run", "task", "arm")) != key or
                        (int(q["request"]), int(q["span"]), int(q["generated"])) != (row["request"], j, count)
                        or not 0 <= int(q["kept"]) <= int(q["offered"]) or int(q["verified"]) < 1):
                    raise ValueError(f"invalid span in {key}")
                if n >= 32:
                    groups[key].append((count, count/rate, q))
        if next(spans, None):
            raise ValueError("unmatched span")
    for key, records in groups.items():
        def total(field):
            return sum(int(q[field]) for _, _, q in records)

        def weighted(field):
            return sum(int(q["verified"])*float(q[field]) for _, _, q in records)/verified

        verified = total("verified")
        ratio = verified / sum(n for n, _, _ in records)
        yield dict(name=" ".join(key), rows=verified, ratio=ratio, accept=100*total("kept")/total("offered"),
                   cpu=weighted("cpu_ms"), wait=weighted("wait_ms"),
                   actual=1000*sum(t for _, t, _ in records)/verified,
                   target25=1000/(25*ratio), target30=1000/(30*ratio), target50=1000/(50*ratio))


if __name__ == "__main__":
    for r in budgets():
        print(("| {name} | {rows} | {ratio:.3f} | {accept:.1f}% | {cpu:.2f} | {wait:.2f} | "
               "{actual:.2f} | {target25:.2f} | {target30:.2f} | {target50:.2f} |").format(**r))
