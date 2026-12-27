#!/usr/bin/env python3
"""Check published live-session tables and headline numbers against counters."""
import csv
import subprocess
import sys
from pathlib import Path
from statistics import median

from maya_resume import DATA, sessions

ROOT = Path(__file__).resolve().parents[1]
report = (ROOT / "docs/report-maya-gfx906.md").read_text()
front = (ROOT / "README.md").read_text()
index = (ROOT / "docs/README.md").read_text()
history = (ROOT / "docs/decode-table.md").read_text()


def require(block, sources):
    for name, source in sources.items():
        if block not in source:
            raise SystemExit(f"stale DeepSeek results in {name}, expected {block.splitlines()[0]}")


for tool in ("maya_public.py", "maya_stages.py", "maya_resume.py", "maya_row_budget.py", "maya_prefix.py", "maya_dates.py"):
    output = subprocess.check_output([sys.executable, str(ROOT / "tools" / tool)], text=True)
    require(output.rstrip() + "\n\n", {"Maya report": report})

attention = subprocess.check_output(
    [sys.executable, str(ROOT / "tools/maya_prefix.py"), "--attention"], text=True)
require(attention.rstrip() + "\n\n", {"Maya report": report})

placement = subprocess.check_output(
    [sys.executable, str(ROOT / "tools/maya_dates.py"), "--placement"], text=True)
require(placement.rstrip() + "\n\n", {"Maya report": report})

runs = list(sessions())
with (DATA / "maya-resume.csv").open() as f:
    count = sum(1 for _ in csv.DictReader(f))
require(f"{count} requests in {len(runs)} sessions", {"Maya report": report})
for task, name in (("A1", "agent"), ("B1", "coding")):
    group = [r for r in runs if r["task"] == task]
    passed = [r for r in group if r["status"] == "pass"]
    best = max(passed, key=lambda r: r["rate"])
    fraction = f"{sum(r['rate'] >= 20 for r in passed)} of {len(group)}"
    require(fraction, {"README": front, "index": index, "Maya report": report, "history": history})
    row = ("| {task} " + name + " · {run} {arm} | {rate:.2f} | {hits}/{count} | "
           "{ttft:.2f} s | {wall:.1f} s | {wall_rate:.2f} |")
    require(row.format(**best, wall_rate=best["tokens"] / best["wall"]), {"README": front})
    require(f"{task} {best['rate']:.2f}", {"history": history, "README": front})
print(f"DeepSeek tables checked against {count} requests and {len(runs)} sessions")

# Each historical point comes from a distinct arm, sometimes in another batch.
arms = [
    ("b2", "base", 3), ("b2", "rows", 3), ("b2", "fast", 3), ("b5", "adapt", 3),
    (None, "0003-0007 + HSA_USERPTR_FOR_PAGED_MEM=0 HSA_USE_SVM=0", 6),
    (None, "0003-0008 as built (second batch)", 3),
]
with (DATA / "milestones.tsv").open() as f:
    points = [row for row in csv.reader(f, delimiter="\t") if row and row[0] == "deepseek-decode"]
if len(points) < len(arms):
    raise SystemExit("missing historical Strata batches")
for point, (batch, arm, size) in zip(points, arms):
    with (ROOT / point[5]).open() as f:
        samples = [r for r in csv.DictReader(f, delimiter="\t")
                   if r.get("batch") == batch and r["arm"] == arm]
    if len(samples) != size or abs(median(float(r["tok_s"]) for r in samples) - float(point[4])) > 0.005001:
        raise SystemExit(f"check Strata median for {point[2]}")
    if batch is None and any(int(r["evicted_ms_run"]) for r in samples):
        raise SystemExit(f"unexpected queue eviction for {arm}")


# Verify power integration independently of the reported decode rates.
from maya_power import integrate, report

if abs(integrate([(0, 2), (0.3, 5), (0.7, 9)], 0.1, 0.6) - 2.75) > 1e-10:
    raise SystemExit("incorrect interpolated power integral")
for start, stop in [(-1, 0.1), (0.1, 2), (0.1, 0.8)]:
    try:
        integrate([(0, 1), (1, 3)], start, stop)
    except ValueError:
        continue
    raise SystemExit("accepted uncovered or sparse power data")

for path in sorted(DATA.glob("maya-power-*-requests.csv")):
    _, _, run, task, arm, _ = path.stem.split("-")
    with (DATA / "maya-resume.csv").open() as f:
        counters = [r for r in csv.DictReader(f) if (r["run"], r["task"], r["arm"]) == (run, task.upper(), arm)]
    with path.open() as f:
        windows = list(csv.DictReader(f))
    if not windows or len(windows) != len(counters):
        raise SystemExit(f"unmatched energy windows in {path.name}")
    for w, c in zip(windows, counters):
        if (w["request"] != c["request"] or int(w["generated"]) != int(c["generated"]) + int(c["generated2"])
                or abs((float(w["first_s"]) - float(w["start_s"])) * 1000 - float(c["ttft_ms"])) > 0.02):
            raise SystemExit(f"bad timing join for {path.name} request {w['request']}")
    report(path.with_name(path.name.replace("-requests.csv", ".csv")))
