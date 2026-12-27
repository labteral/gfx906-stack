#!/usr/bin/env python3
"""Check the portable package independently of instrumented development builds."""
import csv
from maya_resume import DATA, sessions, measure, requests
from maya_power import intervals, integrate

ROOT = DATA / "maya-public"


def memory():
    counts = {}
    with (DATA / "maya-memory.csv").open() as source:
        for record in csv.DictReader(source):
            key = tuple(record.pop(k) for k in ("run", "task", "arm"))
            values = {k: int(v) for k, v in record.items()}
            if (key in counts or min(values.values()) < 0 or
                    values["gate_oom"] + values["down_oom"] > values["total_oom"]):
                raise ValueError(f"invalid memory counts for {key}")
            counts[key] = max(values["total_oom"], values["scratch_failures"])
    expected = {(r["run"], r["task"], r["arm"]) for base in (DATA, ROOT)
                for r in sessions(base) if int(r["run"]) >= 105}
    if set(counts) != expected:
        raise ValueError("unmatched memory audit")
    return counts


def results():
    counts = memory()
    groups = requests(ROOT / "maya-resume.csv")
    for row in sessions(ROOT):
        run, task, arm = (row[k] for k in ("run", "task", "arm"))
        rows = groups[run, task, arm]
        samples, times, out = intervals(ROOT / f"maya-power-{run}-{task.lower()}-{arm}.csv")
        if len(out) != len(rows) or len(times) != len(rows):
            raise ValueError(f"incomplete energy coverage for {task} {arm}")
        for r, t in zip(rows, times):
            if r["request"] != int(t["request"]) or measure(r)[0] != int(t["generated"]):
                raise ValueError("power request mismatch")
        start, end = float(times[0]["start_s"]), float(times[-1]["end_s"])
        wh = integrate(samples, start, end) / 3600
        rates = []
        for turn in sorted({r["turn"] for r in rows}):
            pairs = [measure(r) for r in rows if r["turn"] == turn]
            rates.append(sum(n for n, _ in pairs) / sum(n / v for n, v in pairs))
        yield dict(row, wh=wh, rates=rates, oom=counts[run, task, arm])


def table():
    for r in results():
        values = ", ".join(f"{v:.2f}" for v in r["rates"])
        yield (f"| {r['run']} {r['task']} {r['arm']} | {r['desc']} | {r['oom']} | {r['rate']:.3f} | {values} | "
               f"{r['ttft']:.2f} | {r['wall']:.1f} | {r['tools']} | {r['wh']:.2f} |")


if __name__ == "__main__":
    print("\n".join(table()))
