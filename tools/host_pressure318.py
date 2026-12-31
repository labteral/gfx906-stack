#!/usr/bin/env python3
"""Read Linux host counters at four boundaries around one isolated inference run."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import time

# CPU full has no system-wide meaning. Never substitute zero for missing PSI.
STALLS = ("cpu_some", "memory_some", "memory_full", "io_some", "io_full")
POLICIES = {0: "OTHER", 1: "FIFO", 2: "RR", 3: "BATCH", 5: "IDLE", 6: "DEADLINE", 7: "EXT"}


def stat_fields(directory):
    data = (directory / "stat").read_bytes()
    # comm can contain spaces, newlines, closing parentheses and non-UTF8 bytes.
    prefix, sep, rest = data.rpartition(b")")
    fields = rest.split()  # Starts at field 3 (state).
    if not sep or not prefix.startswith(f"{directory.name} (".encode()) or len(fields) < 20:
        raise ValueError("invalid process counters")
    if fields[0] in (b"Z", b"X", b"x"):
        raise ValueError("engine has exited")
    return fields


def process_counters(proc, pid, scheduler=False):
    """Fields 14, 15 and 22 of the named process. Omit the command and children."""
    if type(pid) is not int or pid < 1:
        raise ValueError("need a positive engine PID")
    root = proc / str(pid)
    fields = stat_fields(root)
    result = dict(pid=pid, start=int(fields[19]), hz=os.sysconf("SC_CLK_TCK"),
                  user=int(fields[11]), system=int(fields[12]))
    if scheduler:
        # Report all threads of the named process together. Thread IDs stay local.
        tasks = root / "task"
        ids = set(tasks.iterdir())
        counts = Counter()
        for directory in ids:
            row = stat_fields(directory)
            if len(row) < 39 or int(row[38]) not in POLICIES:
                raise ValueError("missing or unsupported scheduler policy")
            counts[POLICIES[int(row[38])]] += 1
        after = stat_fields(root)
        if (fields[19] != after[19] or len(ids) != int(fields[17]) or len(ids) != int(after[17])
                or tasks / str(pid) not in ids or ids != set(tasks.iterdir())):
            raise ValueError("thread set changed while reading scheduler policies")
        result["policies"] = dict(sorted(counts.items()))
    return result


def snapshot(proc=Path("/proc"), pid=None, scheduler=False):
    if scheduler and pid is None:
        raise ValueError("scheduler check requires an engine PID")
    begin = time.monotonic_ns()
    engine = None if pid is None else process_counters(proc, pid, scheduler)
    rows = [line.split() for line in (proc / "stat").read_text().splitlines() if line.strip()]
    ticks, = (row[1:9] for row in rows if row[0] == "cpu")
    boot, = (row[1:] for row in rows if row[0] == "btime")
    boot_s, = boot
    cpus = sorted(int(r[0][3:]) for r in rows if r[0].startswith("cpu") and r[0][3:].isdigit())
    stalls = dict.fromkeys(STALLS)
    for resource in ("cpu", "memory", "io"):
        try:
            lines = (proc / "pressure" / resource).read_text().splitlines()
        except (FileNotFoundError, PermissionError):
            continue
        for line in lines:
            kind, *fields = line.split()
            key = f"{resource}_{kind}"
            if key not in stalls:
                continue
            if stalls[key] is not None:
                raise ValueError(f"duplicate {key}")
            total, = (k[6:] for k in fields if k.startswith("total="))
            stalls[key] = int(total)
        if stalls[f"{resource}_some"] is None:
            raise ValueError(f"missing {resource} some")
    result = dict(begin_ns=begin, end_ns=time.monotonic_ns(), boot_s=int(boot_s),
                  cpus=cpus, ticks=list(map(int, ticks)), stalls_us=stalls, engine=engine)
    validate(result)
    return result


def validate(s):
    if not isinstance(s, dict) or set(s) != {"begin_ns", "end_ns", "boot_s", "cpus", "ticks", "stalls_us", "engine"}:
        raise ValueError("invalid host snapshot")
    cpus, ticks, stalls = s["cpus"], s["ticks"], s["stalls_us"]
    if not isinstance(cpus, list) or not cpus or not isinstance(ticks, list) or len(ticks) != 8:
        raise ValueError("missing CPU set or counters")
    if not isinstance(stalls, dict) or set(stalls) != set(STALLS):
        raise ValueError("invalid pressure fields")
    counters = [s["begin_ns"], s["end_ns"], s["boot_s"], *cpus, *ticks,
                *(v for v in stalls.values() if v is not None)]
    engine = s["engine"]
    if engine is not None:
        required = {"pid", "start", "hz", "user", "system"}
        if not isinstance(engine, dict) or set(engine) - {"policies"} != required:
            raise ValueError("invalid engine fields")
        counters.extend(engine[k] for k in required)
        if "policies" in engine:
            counts = engine["policies"]
            if not isinstance(counts, dict) or not counts or any(
                    k not in POLICIES.values() or type(n) is not int or n < 1 for k, n in counts.items()):
                raise ValueError("invalid policy counts")
    if any(type(n) is not int or n < 0 for n in counters):
        raise ValueError("invalid host counter")
    if engine is not None and (not engine["hz"] or not engine["pid"]):
        raise ValueError("invalid process identity or tick rate")
    if cpus != sorted(set(cpus)) or s["begin_ns"] > s["end_ns"] or s["boot_s"] == 0:
        raise ValueError("invalid CPU set, clock or boot time")
    for resource in ("memory", "io"):
        some, full = stalls[resource + "_some"], stalls[resource + "_full"]
        if full is not None and (some is None or full > some):
            raise ValueError(f"invalid {resource} pressure")


def interval(a, b):
    if a["boot_s"] != b["boot_s"] or a["cpus"] != b["cpus"]:
        raise ValueError("boot time or online CPU set changed")
    lower = b["begin_ns"] - a["end_ns"]
    upper = b["end_ns"] - a["begin_ns"]
    if lower <= 0:
        raise ValueError("overlapping or reversed samples")
    delta = [y - x for x, y in zip(a["ticks"], b["ticks"])]
    total = sum(delta)
    if min(delta) < 0 or total == 0:
        raise ValueError("CPU counter decreased or no ticks elapsed")
    # user and nice already include guest and guest_nice respectively.
    busy = sum(delta[:3]) + delta[5] + delta[6]
    stalls = {}
    for key in STALLS:
        x, y = a["stalls_us"][key], b["stalls_us"][key]
        if (x is None) != (y is None):
            raise ValueError(f"{key} coverage changed")
        if x is not None and y < x:
            raise ValueError(f"{key} counter decreased")
        stalls[key] = None if x is None else y - x
    wall_us = (lower + upper) / 2000
    first, last = a["engine"], b["engine"]
    engine_s = engine_cpus = None
    if (first is None) != (last is None):
        raise ValueError("engine coverage changed")
    if first is not None:
        if any(first[k] != last[k] for k in ("pid", "start", "hz")):
            raise ValueError("process identity or clock changed")
        ticks = [last[k] - first[k] for k in ("user", "system")]
        if min(ticks) < 0:
            raise ValueError("engine counter decreased")
        engine_s = sum(ticks) / first["hz"]
        engine_cpus = round(engine_s * 1_000_000 / wall_us, 3)
    return dict(wall_us=wall_us, read_error_us=(upper - lower) / 2000,
                engine_cpu_s=engine_s, engine_cpus=engine_cpus,
                busy_pct=round(100 * busy / total, 3), busy_cpus=round(len(a["cpus"]) * busy / total, 3),
                iowait_pct=round(100 * delta[4] / total, 3), steal_pct=round(100 * delta[7] / total, 3),
                stalls_us=stalls)


def pool_size(lines, task, expected):
    """Extract the actual CPU participants from one pinned engine's startup summary."""
    found = []
    for line in lines:
        if line.startswith("ds4: ") and "routed experts on the CPU lane" in line:
            match = re.fullmatch(
                r"ds4: [1-9]\d* routed experts on the CPU lane \(\d+\.\d GB"
                r"(?:\): \d+ copied into RAM \(1 NUMA parts\), the rest in place in the model's files;"
                r"|, in place in the model's files\),| of RAM, 1 NUMA parts\),) ([1-9]\d*) threads", line)
            if task not in ("A1", "B1") or not match:
                raise ValueError("unexpected Maya CPU pool summary")
            found.append(int(match[1]))  # Maya includes the caller.
        elif line.startswith("ds4: CPU lane: ") and "threads (measured," in line:
            raise ValueError("fixed pool check requires an explicit Maya thread count")
        elif line.startswith("strata generate: ") and "expert-pool workers" in line:
            match = re.fullmatch(r"strata generate: ([1-9]\d*) expert-pool workers \+ the host thread", line)
            if task != "Qwen4" or not match:
                raise ValueError("expected an active Qwen 4 CPU pool with host participation")
            found.append(int(match[1]) + 1)
    if found != [expected]:
        raise ValueError("missing, repeated or unexpected CPU pool size")
    return expected


def report(samples, task, sessions, outcome="unknown", other_requests=None):
    if len(samples) != 4 or sessions < 1 or (other_requests is not None and other_requests < 0):
        raise ValueError("need four snapshots, positive sessions and non-negative request counts")
    for sample in samples:
        validate(sample)
    phases = {name: interval(a, b) for name, a, b in
              zip(("before", "during", "after"), samples, samples[1:])}
    policies = [(s["engine"] or {}).get("policies") for s in samples]
    if any(p != policies[0] for p in policies):
        raise ValueError("thread policy counts or scheduler coverage changed")
    if outcome in ("failed", "interrupted") or other_requests:
        decision = "exclude"
    elif outcome != "passed" or other_requests is None:
        decision = "unknown"
    else:
        decision = "review"
    return dict(task=task, sessions=sessions, scope="serial" if sessions == 1 else "aggregate",
                outcome=outcome, other_requests=other_requests, decision=decision,
                online_cpus=len(samples[0]["cpus"]), policies=policies[0], phases=phases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action", required=True)
    read = modes.add_parser("snapshot", help="read local /proc once, keep the output private")
    read.add_argument("--pid", type=int, help="optionally include the named engine process")
    read.add_argument("--scheduler", action="store_true", help="count scheduling policies for that PID")
    compare = modes.add_parser("report", help="summarize the three intervals")
    compare.add_argument("samples", type=Path, nargs=4, metavar="FILE")
    compare.add_argument("--task", required=True, choices=["A1", "B1", "Qwen4"])
    compare.add_argument("--sessions", required=True, type=int)
    compare.add_argument("--outcome", choices=["unknown", "passed", "failed", "interrupted"], default="unknown")
    compare.add_argument("--other-requests", type=int, help="independently verified external request count")
    compare.add_argument("--pool-log", type=Path, help="private engine startup log for this arm")
    compare.add_argument("--expect-total", type=int, help="CPU pool participants including the caller")
    args = parser.parse_args()
    try:
        if args.action == "snapshot":
            result = snapshot(pid=args.pid, scheduler=args.scheduler)
        else:
            if (args.pool_log is None) != (args.expect_total is None):
                parser.error("supply both --pool-log and --expect-total")
            samples = [json.loads(path.read_text()) for path in args.samples]
            result = report(samples, args.task, args.sessions, args.outcome, args.other_requests)
            if args.pool_log is not None:
                with args.pool_log.open(errors="replace") as stream:
                    n = pool_size((s.rstrip("\r\n") for s in stream), args.task, args.expect_total)
                if result["policies"] and sum(result["policies"].values()) < n:
                    raise ValueError("fewer process threads than reported pool participants")
                result["pool_participants"] = n
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))
    return 0 if result.get("decision", "review") == "review" else 1


if __name__ == "__main__":
    raise SystemExit(main())
