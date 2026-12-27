#!/usr/bin/env python3
"""Compare each build to the faster of its two adjacent generic GCC controls."""
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

DATA = Path(__file__).resolve().parents[1] / "docs" / "data" / "maya-compilers.csv"
LABELS = ["GCC tune", "GCC arch", "Clang", "Clang arch"]


def results():
    groups = defaultdict(list)
    with DATA.open() as f:
        rows = csv.DictReader(f)
        for nb in (9, 20):
            for nt in (1, 2, 4):
                for i in range(12):
                    for j in range(4):
                        k = (i+j) % 4
                        r = next(rows)
                        if (nb, nt, i, k+1) != tuple(int(r[q]) for q in ("nb", "nt", "round", "compiler")):
                            raise ValueError("unexpected trial order")
                        a, b, c = (float(r[q]) for q in ("before_us", "test_us", "after_us"))
                        if not all(math.isfinite(x) and x > 0 for x in (a, b, c)):
                            raise ValueError("invalid elapsed time")
                        groups[k, nb, nt].append(100*(min(a, c)/b-1))
        if next(rows, None) is not None:
            raise ValueError("extra trials")
    for k, label in enumerate(LABELS):
        yield label, [median(groups[k, nb, nt]) for nb in (9, 20) for nt in (1, 2, 4)]


if __name__ == "__main__":
    for name, rates in results():
        print("| " + name + " | " + " | ".join(f"{r:+.2f}%" for r in rates) + " |")
