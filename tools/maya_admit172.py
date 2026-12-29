#!/usr/bin/env python3
"""Check bounded expert admission on vote138 using a CPU-only service fixture."""
import argparse
from contextlib import redirect_stdout
import csv
import io
import os
from pathlib import Path
import statistics
import struct
import subprocess as sp
import sys
import tempfile

sys.dont_write_bytecode = True
import maya_vote138 as vote
from maya_cache_replay import IQ1, IQ2, LAYERS, read_trace, require
from maya_policy import balance, size
from maya_policy_replay import BLOCKS_CSV, FOLDS
from maya_static171 import PUBLIC, shipped_profile

DATA = BLOCKS_CSV.parent
WORK = "maya-admit172.csv"
EVENTS = "maya-admit172-labels.csv"
TIME = "maya-admit172-cpu.csv"
COUNTS = "rows host pulls cpu_picks".split()
CELLS = "policy block widths blob rows host pulls cpu_picks landed bypass contested split_us".split()
LABELS = "decisive correct admit_correct bypass_decisive bypass_correct neither tied censored".split()
CLOCK = "round position policy wall_ns cpu_ns".split()
POLICIES = ("votes", "admit")


def select(r, keys):
    return {k: r[k] for k in keys}


def load(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def payload(fixed, slots, routes, lo, hi):
    data = io.BytesIO()
    data.write(struct.pack("<H", hi-lo))
    for i, expert in enumerate(fixed):
        data.write(struct.pack("<3H", slots[i], expert, size(i) == IQ2))
    data.write(b"\x00\x00")  # no rank table
    for t in range(lo, hi):
        width = routes[0][t][0]
        data.write(struct.pack("<H", width))
        for layer in routes:
            n, picks, _ = layer[t]
            require(n == width and len(picks) == 6*n, "row count")
            data.write(struct.pack(f"<{6*n}H", *picks))
    return data.getvalue()


def invoke(exe, env, data, timing):
    args = [exe, "timing"] if timing else [exe]
    result = sp.run(args, cwd=exe.parent, env=env, input=data, capture_output=True, timeout=180)
    require(result.returncode == 0, "native admission replay failed")
    rows = list(csv.DictReader(io.StringIO(result.stdout.decode("ascii"))))
    cells, labels, times = [], [], []
    for rep in range(12 if timing else 1):
        for pos in range(2):
            group = [r for r in rows if (int(r["round"]), int(r["position"])) == (rep, pos)]
            name = POLICIES[(rep+pos) % 2]
            require(group and all(r["policy"] == name for r in group), "unbalanced order")
            one = group[0]
            require(all(select(r, CLOCK+LABELS) == select(one, CLOCK+LABELS) for r in group), "fold counters")
            work = [select(r, CELLS) for r in group]
            stats = select(one, LABELS)
            if rep == 0:
                cells.extend(work)
                if name == "admit":
                    labels.append(stats)
            else:
                require(work == [r for r in cells if r["policy"] == name], "placement drift")
                require(name == "votes" or labels == [stats], "label drift")
            if timing:
                times.append(select(one, CLOCK))
    require(len(rows) == len(cells)*(12 if timing else 1), "unexpected extra rows")
    return cells, labels, times


def replay(tmp, maya, trace, sanitize, timing):
    env = {k: v for k,v in os.environ.items() if not k.startswith(("MAYA_", "DS4_", "GIT_"))}
    env.update(TMPDIR=str(tmp), GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1",
               GIT_CEILING_DIRECTORIES=str(tmp.parent), GIT_NO_LAZY_FETCH="1",
               GIT_ALLOW_PROTOCOL="file", LC_ALL="C", DS4_TEST_VOTE138="1")
    source, headers = vote.public_tree(tmp, maya, env, False)
    exe = vote.extract(tmp, source, headers, env, sanitize, False, admission=True)
    if not trace:
        initial, groups = vote.synthetic()
        data = vote.payload(initial, groups, [len(row)-1 for row in initial], b"")
        work, labels, _ = invoke(exe, env, data, False)
        require(len(work) == 8 and int(labels[0]["decisive"]) > 0, "synthetic coverage")
        print("PASS  admission delay, expiry, 72 synthetic windows, 40 layers and both widths")
        return
    initial, routes, _ = read_trace(trace.read_bytes(), ordered=True)
    slots = [len(row)-1 for row in initial]
    original = [row[0] for row in initial]
    require(sum(slots) == 767 and sum(size(i)*n for i,n in enumerate(slots)) == 5453383680, "capacity")
    result = {WORK: [], EVENTS: [], TIME: []}
    for fold, lo, hi in FOLDS:
        profiles = [("header", original, slots)]
        if fold == "held":
            profiles += [("shipped", shipped_profile(maya), slots), ("even", original, balance(slots))]
        for profile, fixed, cap in profiles:
            measure = timing and fold == "held" and profile == "header"
            values = invoke(exe, env, payload(fixed, cap, routes, lo, hi), measure)
            for name, rows in zip(result, values):
                result[name].extend(dict(fold=fold, profile=profile, **r) for r in rows)
    return result


def check_clock(times):
    require(len(times) == 24, "timing count")
    for j, r in enumerate(times):
        rep, pos = divmod(j, 2)
        require((r["fold"], r["profile"], int(r["round"]), int(r["position"]), r["policy"]) ==
                ("held", "header", rep, pos, POLICIES[(rep+pos) % 2]), "timing order")
    for clock in ("wall_ns", "cpu_ns"):
        a, b = [[int(r[clock])/1_815_000 for r in times if r["policy"] == name] for name in POLICIES]
        require(min(a+b) > 0, "invalid clock")
        delta = [y-x for x,y in zip(a,b)]
        print(clock, "us/window medians %.2f %.2f, paired delta %+.2f, slower %d/12" %
              (statistics.median(a), statistics.median(b), statistics.median(delta), sum(x > 0 for x in delta)))


def total(rows, key):
    return sum(int(r[key]) for r in rows)


def traffic(rows):
    return sum(int(r["blob"])*int(r["pulls"]) for r in rows)


def check(work, events):
    ref = load(BLOCKS_CSV)
    shipped = [r for r in load(PUBLIC) if r["profile"] == "shipped"]
    scenarios = [("dev1", "header"), ("dev2", "header"), ("held", "header"),
                 ("held", "shipped"), ("held", "even")]
    require([(r["fold"], r["profile"]) for r in events] == scenarios, "missing or repeated labels")
    require(len(work) == 76, "work count")
    for (fold, profile), event in zip(scenarios, events, strict=True):
        group = [r for r in work if (r["fold"],r["profile"]) == (fold,profile)]
        pools = shipped if profile == "shipped" else [r for r in ref if r["fold"] == fold]
        suffix = "_even" if profile == "even" else ""
        ctrl, rank = [[r for r in pools if r["policy"] == p+suffix] for p in ("votes", "rank131")]
        base, trial = [[r for r in group if r["policy"] == name] for name in POLICIES]
        require(len(group) == 2*len(ctrl) and len(base) == len(trial) == len(ctrl), "incomplete work")
        key = lambda r: (r["block"], r["widths"], r["blob"])
        by_cell = {key(r): r for r in ctrl}
        for items in (base, trial):
            require({key(r) for r in items} == by_cell.keys(), "missing or repeated cell")
            for r in items:
                old = by_cell[key(r)]
                n, h, p, c = [int(r[k]) for k in COUNTS]
                a, b, d = (int(r[k]) for k in ("landed","bypass","contested"))
                layers = 28 if int(r["blob"]) == IQ1 else 12
                require(n == int(old["rows"]) and 0 <= p <= h <= 6*n*layers and
                        h-p <= c <= 6*n*layers-p and int(r["split_us"]) > 0, "work bounds")
                require(0 <= b <= d <= a+b <= p, "admission accounting")
                if items is base:
                    require(not b and select(r, COUNTS) == select(old, COUNTS), "changed vote control")
            require(total(items,"landed")+total(items,"bypass")-total(items,"contested") == 767,
                    "free slot count")
        decisive, right, all_in, k, won, never, same, pending = (int(event[j]) for j in LABELS)
        require(min(never,same,pending) >= 0 and
                decisive+never+same+pending == total(trial,"contested"), "label sum")
        require(0 <= won <= k <= min(decisive,total(trial,"bypass")) and
                0 <= all_in <= decisive and 0 <= right == all_in+2*won-k <= decisive, "label accuracy")
        for control in (base, rank):
            require(total(trial,"host") <= total(control,"host") and traffic(trial) < traffic(control)
                    and all(total(trial,k) < total(control,k) for k in ("pulls", "cpu_picks")), "policy screen")
        print(fold, profile, "delta vs votes", traffic(trial)-traffic(base), "bytes",
              total(trial,"cpu_picks")-total(base,"cpu_picks"), "CPU picks",
              total(trial,"split_us")-total(base,"split_us"), "modeled us")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--maya", type=Path, help="local Maya Git checkout at pinned revision")
    parser.add_argument("--trace", type=Path, help="private archive, in memory only")
    parser.add_argument("--sanitize", action="store_true")
    parser.add_argument("--timing", action="store_true", help="print new CPU timing CSV on stdout")
    opt = parser.parse_args()
    require(not opt.timing or opt.trace and not opt.sanitize, "timing requires unsanitized trace replay")
    require(opt.maya or not (opt.sanitize or opt.trace), "specify --maya")
    if not opt.timing:
        check(load(DATA/WORK), load(DATA/EVENTS))
        check_clock(load(DATA/TIME))
    if not opt.maya:
        return
    with tempfile.TemporaryDirectory(prefix="admit172-") as name:
        tmp = Path(name).resolve()
        require(vote.TOOLS.parent not in tmp.parents, "set TMPDIR outside checkout")
        results = replay(tmp, opt.maya.resolve(), opt.trace, opt.sanitize, opt.timing)
    if results:
        for name in (WORK, EVENTS):
            require(results[name] == load(DATA/name), "private replay does not match " + name)
        print("PASS  original slots, upstream profile and redistributed slots", file=sys.stderr)
        if opt.timing:
            with redirect_stdout(sys.stderr):
                check_clock(results[TIME])
            writer = csv.DictWriter(sys.stdout, fieldnames=results[TIME][0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(results[TIME])


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, sp.SubprocessError) as error:
        sys.exit(str(error) if isinstance(error, ValueError) else type(error).__name__)
