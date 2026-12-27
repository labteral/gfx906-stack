#!/usr/bin/env python3
"""Regenerate the Maya live-session table, accounting for resumed generation."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

DATA = Path(__file__).resolve().parents[1] / "docs" / "data"


def measure(row):
    """Return generated tokens and effective decode seconds for one request."""
    n = row["generated"] + row["generated2"]
    split = int(row["generated2"] > 0)
    if row["output"] != n + split or row["generated"] < 1:
        raise ValueError("unaccounted output or missing first span")
    if row["prompt"] != row["read"] + row["reused"] or row["decode_ms"] <= 0:
        raise ValueError("invalid first span")
    if split:
        if (row["prompt2"] != row["prompt"] + row["generated"] + 1
                or row["reused2"] != row["prompt2"] - 1
                or row["read2"] != 1 or row["decode_ms2"] <= 0):
            raise ValueError("broken continuation")
    elif any(v for k, v in row.items() if k.endswith("2")):
        raise ValueError("orphaned second span")
    # Keep the original harness convention of omitting the first token of
    # each generation from its rate. Charge the continuation's prefill too.
    ms = row["decode_ms"] + row["prefill_ms2"] + row["decode_ms2"]
    return n, (n - 1 - split) * 1000 / ms


def requests(path=DATA / "maya-resume.csv"):
    groups = defaultdict(list)
    with path.open(newline="") as src:
        for record in csv.DictReader(src):
            key = tuple(record.pop(k) for k in ("run", "task", "arm"))
            row = {k: (float(v) if k in ("wall_ms", "ttft_ms") else int(v))
                   for k, v in record.items()}
            if any(v < 0 for v in row.values()) or row["request"] != len(groups[key]) + 1:
                raise ValueError(f"invalid or missing request in {key}")
            groups[key].append(row)
    return groups


def summaries(path=DATA / "maya-resume.csv"):
    groups = requests(path)
    for (run, task, arm), rows in groups.items():
        if ({r["turn"] for r in rows} != set(range(1, {"A1": 5, "B1": 6}[task]))
                or not rows[0]["wall_ms"] or any(r["wall_ms"] for r in rows[1:])):
            raise ValueError("incomplete session")
        timed = [(n, v) for n, v in map(measure, rows) if n >= 32]
        total = sum(n for n, _ in timed)
        yield dict(run=run, task=task, arm=arm, tokens=total,
                   rate=total / sum(n / v for n, v in timed),
                   median=median(v for _, v in timed),
                   hits=sum(v >= 20 for _, v in timed), count=len(timed),
                   ttft=median(r["ttft_ms"] for r in rows) / 1000,
                   wall=rows[0]["wall_ms"] / 1000, tools=sum(r["tools"] for r in rows),
                   limits=sum(r["limit"] for r in rows))


def sessions(directory=DATA):
    """Join task checks to the exact session that produced the counters."""
    with (directory / "maya-outcomes.tsv").open() as f:
        checks = {}
        for run, task, arm, status, desc in csv.reader(f, delimiter="\t"):
            if run.startswith("#"):
                continue
            key = run, task, arm
            if key in checks or status not in {"pass", "fail", "recount"}:
                raise ValueError(f"duplicate or invalid outcome for {key}")
            checks[key] = status, desc
    for r in summaries(directory / "maya-resume.csv"):
        key = r["run"], r["task"], r["arm"]
        status, desc = checks.pop(key)
        yield dict(r, status=status, desc=desc)
    if checks:
        raise ValueError("unmatched outcomes")


if __name__ == "__main__":
    for r in sessions():
        print(("| {run} {task} {arm} | {desc} | {tokens} | {rate:.3f} | {median:.2f} | "
               "{hits}/{count} | {ttft:.2f} | {wall:.1f} | {tools} | {limits} |").format(**r))
