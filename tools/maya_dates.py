#!/usr/bin/env python3
"""Check the frozen A1 date replay and emit the report table. No tool execution."""
import csv
import sys
from pathlib import Path
from statistics import median

DATA = Path(__file__).resolve().parents[1] / "docs" / "data"
ARMS = {"left": "Staged first", "mapped": "Mapped", "right": "Staged repeat"}


def read(path=DATA / "maya-date-replay.csv"):
    with open(path, newline="") as src:
        data = list(csv.DictReader(src))
    if len(data) != 30:
        raise ValueError("expected three ten-request passes")
    years = {}
    for offset, r in enumerate(data):
        j, i = divmod(offset, 10)
        greedy = i in (0, 9)
        if (r["arm"] != list(ARMS)[j] or int(r["index"]) != i
                or int(r["seed"]) != (1214 if greedy else 1213+i)
                or float(r["temp"]) != (0 if greedy else 0.6)
                or int(r["prompt"]) != 11694 or int(r["reused"]) != (11693 if i else 0)):
            raise ValueError(f"unexpected replay conditions at {offset}")
        if (int(r["calls"]) < 1 or int(r["spans"]) not in (1, 2)
                or int(r["generated"]) <= int(r["spans"]) or int(r["decode_ms"]) <= 0
                or not 0 < float(r["ttft_ms"]) < float(r["wall_ms"])):
            raise ValueError(f"invalid counters at {offset}")
        if years.setdefault(r["action_group"], r["year"]) != r["year"]:
            raise ValueError("same tool action given inconsistent labels")
    return data


def summary(data):
    for arm, label in ARMS.items():
        rows = [r for r in data if r["arm"] == arm and float(r["temp"])]
        n = sum(int(r["generated"]) for r in rows)
        seconds = sum(int(r["generated"]) * int(r["decode_ms"]) /
                      (int(r["generated"]) - int(r["spans"])) for r in rows) / 1000
        wall = sum(float(r["wall_ms"]) for r in rows) / 1000
        wait = median(float(r["ttft_ms"]) for r in rows)
        correct = sum(r["year"] == "2027" for r in rows)
        yield f"| {label} | {correct}/8 | {n} | {n/seconds:.2f} | {wait:.1f} | {wall:.1f} |"


def placement(data):
    for arm, label in ARMS.items():
        rows = [r for r in data if r["arm"] == arm and float(r["temp"])]
        count = sum(int(r["verified"]) for r in rows)
        tokens = sum(int(r["generated"]) for r in rows)
        elapsed = sum(int(r["decode_ms"]) for r in rows)

        def average(key):
            return sum(int(r["verified"]) * float(r[key]) for r in rows) / count

        yield (f"| {label} | {count} | {count/tokens:.3f} | {elapsed/count:.2f} | "
               f"{average('cpu_experts'):.2f} | {average('streamed'):.2f} | "
               f"{average('cpu_ms'):.2f} | {average('wait_ms'):.2f} |")


if __name__ == "__main__":
    table = placement if "--placement" in sys.argv else summary
    print(*table(read()), sep="\n")
