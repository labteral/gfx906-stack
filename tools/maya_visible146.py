"""Audit rank-131 first payload and first text-or-tool waits using public data by default."""
import csv
from decimal import Decimal as D
import hashlib
import io
import json
import math
from pathlib import Path
import re
from statistics import median
import sys

from maya_power import integrate, matched

DATA = Path(__file__).resolve().parents[1] / "docs" / "data"
OUT = DATA / "maya-visible146.csv"
GROUPS = (("A1", "solo", 17), ("B1", "solo", 19), ("B1", "repeat", 24))
FIELDS = ("wait_s", "wait_text_s", "total_s")
# This pins only the public three-column table. A swapped middle mark can still fit its window.
PUBLIC_SHA = "0911423d7b59e203a9bfe28c4db008f14fc17cd0e4f54af25ba4115da220fa11"
US = D("0.000001")
HALF = US / 2


def require(ok):
    if not ok:
        raise ValueError("invalid or unaligned timing data")


def project(pairs):
    """Discard unrelated JSON members and reject duplicate timing keys."""
    kept = {}
    for key, value in pairs:
        if key == "req":
            require(key not in kept)
            kept[key] = value if type(value) is list else None
        elif key in FIELDS or key in ("user_turn", "prompt", "out"):
            require(key not in kept)
            kept[key] = value if type(value) in (int, D) else None
    return kept


def check(mark, row, window, rounded):
    wait, visible, total = mark
    require(all(v.is_finite() for v in mark))
    # Equality with exit can be the harness fallback. A simultaneous payload is valid.
    require(0 <= wait <= visible < total)
    require(abs(wait - D(row["ttft_ms"]) / 1000) <= HALF)
    # All three power boundaries are independently rounded to five decimal places.
    # Require ONE possible request start consistent with all three readings.
    start = D(window["start_s"])
    first_origin = D(window["first_s"]) - wait
    end_origin = D(window["end_s"]) - total
    radius = 5 * US
    other = radius + (HALF if rounded else 0)
    require(max(start - radius, first_origin - other, end_origin - other) <=
            min(start + radius, first_origin + other, end_origin + other))


def extract(stream, rows, windows):
    """Only numeric marks survive the local join. No client reuse field is needed."""
    records = json.load(stream, parse_float=D, object_pairs_hook=project)["req"]
    require(type(records) is list and len(records) == len(rows) == len(windows))
    marks = []
    for record, row, window in zip(records, rows, windows):
        require(type(record) is dict)
        expected = (int(row["turn"]) - 1, int(row["prompt"]), int(row["output"]))
        require(all(type(record.get(k)) is int and record[k] == value
                    for k, value in zip(("user_turn", "prompt", "out"), expected)))
        require(all(type(record.get(k)) in (int, D) for k in FIELDS))
        mark = tuple(D(record[k]) for k in FIELDS)
        check(mark, row, window, rounded=False)
        # At a half-microsecond tie use the ledger's equally close rounded payload.
        ref = D(row["ttft_ms"]) / 1000
        payload = ref if abs(mark[0] - ref) == HALF else mark[0].quantize(US)
        visible = payload if mark[1] == mark[0] else mark[1].quantize(US)
        rounded = (payload, visible, mark[2].quantize(US))
        check(rounded, row, window, rounded=True)
        marks.append(rounded)
    return marks


def encode(marks):
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(FIELDS)
    writer.writerows(tuple(f"{v:.6f}" for v in mark) for mark in marks)
    return out.getvalue()


def read_public(stream):
    reader = csv.reader(stream, strict=True)
    require(next(reader, None) == list(FIELDS))
    marks = []
    for fields in reader:
        require(len(fields) == 3 and all(re.fullmatch(r"[0-9]+\.[0-9]{6}", f) for f in fields))
        marks.append(tuple(map(D, fields)))
    require(len(marks) == sum(n for _, _, n in GROUPS))
    return marks


def partition(samples, window, mark):
    """Keep the original sensor boundaries, splitting only the after-payload interval."""
    first, end = float(window["first_s"]), float(window["end_s"])
    visible = first + float(mark[1] - mark[0])
    require(first <= visible < end)
    middle = integrate(samples, first, visible) if first < visible else 0.0
    return middle, integrate(samples, visible, end)


def reference(filename, task, arm):
    with (DATA / filename).open(newline="") as src:
        ref, = (r for r in csv.DictReader(src) if (r["run"], r["task"], r["arm"], r.get("turn", "0"))
                == ("131", task, arm, "0"))
    return ref


def summarize(group, data, marks):
    task, arm, count = group
    rows, samples, windows, power = data
    require(len(rows) == len(windows) == len(power) == len(marks) == count)
    rounds = reference("maya-rounds142.csv", task, arm)
    gaps = reference("maya-stream144.csv", task, arm)
    require(int(rounds["requests"]) == int(gaps["requests"]) == count)
    require(rounds["quality"] == gaps["quality"] == ("fail" if arm == "repeat" else "pass"))
    before = middle = tail = gap = 0.0
    for i, (row, w, p, mark) in enumerate(zip(rows, windows, power, marks)):
        check(mark, row, w, rounded=True)
        inserted = 1 if int(row["generated2"]) > 0 else 0
        require(int(row["output"]) == int(w["generated"]) + inserted)
        mid, rest = partition(samples, w, mark)
        require(math.isclose(mid + rest, p[4], rel_tol=0, abs_tol=1e-6))
        before += p[3]
        middle += mid
        tail += rest
        if i:
            a, b = float(windows[i-1]["end_s"]), float(w["start_s"])
            if b > a:
                gap += integrate(samples, a, b)
    for value, expected in ((before / 3600, gaps["first_payload_wh"]), (gap / 3600, gaps["gap_wh"]),
                            ((before + middle + tail + gap) / 3600, rounds["gpu_wh"])):
        require(math.isclose(value, float(expected), rel_tol=0, abs_tol=0.00000051))
    waits, visible, totals = zip(*marks)
    extra = [v - a for a, v, _ in marks]
    after_payload = sum(totals) - sum(waits)
    return dict(task=task, arm=arm, quality=rounds["quality"], requests=count,
                same=sum(x == 0 for x in extra), median_payload_s=median(waits),
                median_text_or_tool_s=median(visible), median_extra_s=median(extra),
                payload_s=sum(waits), extra_s=sum(extra), text_or_tool_s=sum(visible),
                remaining_s=sum(totals) - sum(visible), extra_pct_of_after_payload=100 * sum(extra) / after_payload,
                payload_wh=before / 3600, extra_wh=middle / 3600, text_or_tool_wh=(before + middle) / 3600,
                remaining_wh=tail / 3600, gap_wh=gap / 3600)


def audit(paths=()):
    require(len(paths) in (0, len(GROUPS)))
    marks = []
    if not paths:
        with OUT.open(newline="") as src:
            marks = read_public(src)
    summaries = []
    offset = 0
    for i, group in enumerate(GROUPS):
        task, arm, count = group
        data = matched(DATA / f"maya-power-131-{task.lower()}-{arm}.csv")
        if paths:
            with Path(paths[i]).open(encoding="utf-8") as src:
                marks.extend(extract(src, data[0], data[2]))
        summaries.append(summarize(group, data, marks[offset:offset + count]))
        offset += count
    table = encode(marks)
    require(hashlib.sha256(table.encode("ascii")).hexdigest() == PUBLIC_SHA)
    return table, summaries


def main(args):
    importing = len(args) == 4 and args[0] == "--import-json"
    if args and not importing:
        raise SystemExit("usage: maya_visible146.py [--import-json A_SOLO B_SOLO B_REPEAT]")
    try:
        table, summaries = audit(args[1:])
    except (OSError, ValueError, TypeError, ArithmeticError, KeyError, IndexError, csv.Error, RecursionError):
        raise SystemExit("Timing validation failed. Check input order, numeric fields and coverage.") from None
    if importing:
        # Never publish a partial import, diagnostic details or caller-supplied labels.
        sys.stdout.write(table)
    else:
        writer = csv.writer(sys.stdout, lineterminator="\n")
        writer.writerow(summaries[0])
        for summary in summaries:
            writer.writerow(f"{v:.6f}" if isinstance(v, (D, float)) else v for v in summary.values())


if __name__ == "__main__":
    main(sys.argv[1:])
