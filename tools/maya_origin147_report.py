#!/usr/bin/env python3
"""Check serial 147 counters against 142 and the engine's own lookup summary.

--log is one process and one session, excluding warmup. --spans counts both
parts of resumed requests. Output contains totals only, never raw log lines.
No arguments runs the offline reconciliation tests.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
from maya_origin147 import PREFIX, expected, require
from maya_rounds142 import MARKER, parse

LOOKUP = "maya ds4 serve: prompt lookup: "
SUMMARY = re.compile(r"(\d+) rounds \((\d+) without a draft\), (\d+) of its (\d+) drafts kept \(in the above\)")
GROUPS = ("prompt", "generation", "cross")
KEYS = [f"{g}_{field}" for g in GROUPS for field in "wva"] + ["cross_prompt_v", "cross_prompt_a"]
RECORD = re.compile(r"valid=1 active=([01])" + "".join(" " + key + r"=(\d+)" for key in KEYS))


def origin(line):
    m = RECORD.fullmatch(line.removeprefix(PREFIX))
    require(line.startswith(PREFIX) and m, "missing or invalid origin counters")
    active = int(m[1])
    counts = dict(zip(KEYS, map(int, m.groups()[1:])))
    for group in GROUPS:
        w, v, a = (counts[group + "_" + f] for f in "wva")
        require((1 + (group == "cross")) * w <= v <= 15*w and a <= v, "bad group bounds")
    w, v, a, pv, pa = [counts["cross_" + k] for k in ("w", "v", "a", "prompt_v", "prompt_a")]
    require(w <= pv <= v-w and pa <= pv and pa <= a <= pa+v-pv, "bad split")
    require((a == pa or pa > 0) and (w != 1 or pa == min(pv, a)), "invalid accepted prefix")
    require(active or not any(counts.values()), "inactive lookup with work")
    return active, counts


def report(lines, spans):
    total = Counter()
    direct = summary = None
    for line in lines:
        line = line.rstrip("\r\n")
        if line.startswith(MARKER):
            require(direct is None, "missing previous origin counters")
            direct = parse(line)
        elif line.startswith(LOOKUP):
            m = SUMMARY.fullmatch(line[len(LOOKUP):])
            require(direct and summary is None and m, "unexpected lookup summary")
            w, skipped, a, v = map(int, m.groups())
            require(0 < w and skipped <= w, "invalid trusted window count")
            summary = w, v, a
        elif line.startswith(PREFIX):
            require(direct, "orphan origin counters")
            active, counts = origin(line)
            w, v, a = (sum(counts[g + "_" + f] for g in GROUPS) for f in "wva")
            require((summary or (0, 0, 0)) == (w, v, a), "lookup summary mismatch")
            dw, dv, da = direct["windows"]-w, direct["offered"]-v, direct["kept"]-a
            require(0 <= dw <= dv <= 15*dw and 0 <= da <= dv, "inconsistent residual draft counters")
            total.update(spans=1, active=active, lookup_windows=w, dspark_verified=dv, dspark_accepted=da,
                         crossing_windows=counts["cross_w"])
            for field, label in (("v", "verified"), ("a", "accepted")):
                p = counts["prompt_" + field] + counts["cross_prompt_" + field]
                total["prompt_" + label] += p
                total["generation_" + label] += (v if field == "v" else a) - p
            direct = summary = None
    require(direct is None and total["spans"] == spans > 0, "missing or extra serial spans")
    return dict(total)


def check():
    for anchor in (False, True):
        lines = list(expected(anchor))
        for line in lines[:-3]:
            origin(line.strip())
        require(len(lines) == 1513, "fixture size")
    record = (PREFIX + "valid=1 active=1 prompt_w=1 prompt_v=3 prompt_a=2 generation_w=1 generation_v=4 "
              "generation_a=1 cross_w=1 cross_v=5 cross_a=4 cross_prompt_v=2 cross_prompt_a=2")
    direct = (MARKER + "calls=5 windows=4 generated=15 offered=15 kept=10 decode_ms=5.000 "
              "draft_calls=4 draft_ms=1.000 verify_ms=2.000")
    summary = LOOKUP + "3 rounds (1 without a draft), 7 of its 12 drafts kept (in the above)"
    triple = [direct, summary, record]
    result = report(triple + ["irrelevant", direct, lines[-6]], 2)
    require(result == dict(spans=2, active=2, lookup_windows=3, crossing_windows=1, dspark_verified=18,
                           dspark_accepted=13, prompt_verified=5, prompt_accepted=4,
                           generation_verified=7, generation_accepted=3), "split totals")
    for bad in (triple*2, triple[:-1], triple[1:], [direct, record], [direct, direct, summary, record],
                [direct, summary, summary, record], [direct, summary.replace("7 of", "8 of"), record],
                [direct.replace("offered=15", "offered=13"), summary, record],
                [direct, summary, record.replace("active=1", "active=0")],
                [direct, summary, record.replace("prompt_a=2", "prompt_a=1")],
                [direct, summary, record + " extra=0"], [direct, lines[-1]]):
        try:
            report(bad, 1)
        except ValueError:
            continue
        raise AssertionError("invalid input accepted")
    print("PASS  origin counters, crossing splits, serial totals and malformed logs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path)
    parser.add_argument("--spans", type=int)
    args = parser.parse_args()
    if bool(args.log) != (args.spans is not None):
        parser.error("--log and --spans required together")
    if args.log:
        with args.log.open(errors="replace") as stream:
            print(json.dumps(report(stream, args.spans), sort_keys=True))
    else:
        check()
