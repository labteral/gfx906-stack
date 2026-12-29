#!/usr/bin/env python3
"""Exercise the single-pool IQ ready queue on synthetic loads or actual CPU projections."""
import argparse
import csv
import io
import os
from pathlib import Path
import re
import subprocess as sp
import sys
import tempfile

sys.dont_write_bytecode = True
from maya_cpu_offline import DATA, TOOLS, native_check, prepare, public_tree, require

PATCH = TOOLS / "maya-queue169.patch"
HELD = DATA / "maya-queue169.csv"
MARKER = re.compile(r"ds4: queue169 on=([01]) batches=(\d+) entries=(\d+) changed=(\d+) moved=(\d+) first=(\d+)")


def coverage(lines, active, flow=False):
    """Return the last complete aggregate. There may be up to 255 unreported batches."""
    previous = (0, 0, 0, 0, 0)
    parity = 0
    for line in lines:
        if "ds4: CPU flow check (iq)" in line:
            m = re.fullmatch(r"ds4: CPU flow check \(iq\): (\d+) calls, 0 differed", line.rstrip("\n"))
            require(m and int(m[1]) == parity + 256, "failed, missing or malformed CPU parity result")
            parity += 256
        if "ds4: queue169" not in line:
            continue
        m = MARKER.fullmatch(line.rstrip("\n"))
        require(m and int(m[1]) == active, "wrong or malformed queue marker")
        now = tuple(map(int, m.groups()[1:]))
        batches, entries, changed, moved, first = (b-a for a, b in zip(previous, now))
        require(now[0] == (1 if not previous[0] else 256 if previous[0] == 1 else previous[0]+256),
                "incomplete or duplicate queue history")
        require(2*batches <= entries <= 128*batches and 0 <= first <= changed <= batches and
                2*changed <= moved and moved + (changed-first) <= min(128*changed, entries - 2*(batches-changed)) and
                (active or not changed), "impossible queue counters")
        previous = now
    require(previous[0], "no eligible queue batches")
    require(not flow or parity >= max(256, previous[0]), "insufficient independent flow parity checks")
    return previous


def host(tmp, run, args):
    old, new = [(tmp / (name + ".inc")).read_text() for name in ("original", "variant")]
    require(old[:old.index("        alignas(64) FlowCnt fc")] == new[:new.index("        // Public XS,")] and
            old[old.index("        if (flow_check)"):] == new[new.index("        if (flow_check)"):],
            "changed arithmetic or independent flow checks")
    fixture = (TOOLS / "maya_cpu_offline.cpp").read_text().split("struct Original : Host {", 1)[0]
    for name in ("gate_up", "quant", "down"):
        fn = "void iq_cpu_" + name + "("
        require(fixture.count(fn) == 1, "operator hook")
        fixture = fixture.replace(fn, "void synthetic_" + name + "(")
    # Intercept dependency waits after importing the actual worker pool.
    require(fixture.count("struct Engine {") == 1, "missing dependency hook")
    fixture = fixture.replace("struct Engine {",
                              "void observing_relax();\n#define cpu_relax observing_relax\nstruct Engine {")
    (tmp / "host.inc").write_text(fixture)
    flags = ["-O1", "-fno-omit-frame-pointer", "-fsanitize=" + args.sanitize,
             "-fno-sanitize-recover=all"] if args.sanitize else ["-O2"]
    exe = tmp / "probe"
    run([args.cxx, "-std=c++20", "-pthread", "-Wall", "-Wextra", "-Werror", *flags, "-I", tmp,
         TOOLS / "maya_queue169.cpp", "-o", exe])
    on = {"DS4_TEST_QUEUE169": "1"}
    configs = [
        ("held", on), ("stress", on), ("stress", {**on, "DS4_LANE_XQ": "1"}),
        ("stress", {**on, "DS4_LANE_PAR_QUANT": "1", "DS4_LANE_LPT": "0"}),
        ("flow_check", {**on, "DS4_CPU_FLOW_CHECK": "1", "DS4_LANE_XQ": "1"}),
        ("fallback", {}), ("fallback", {"DS4_TEST_QUEUE169": "01"}),
        ("fallback", {"DS4_TEST_QUEUE169": "1 "}), ("fallback", {"DS4_TEST_QUEUE169": "0"}),
        ("fallback", {**on, "DS4_CPU_FLOW": "0"}), ("fallback", {**on, "DS4_LANE_JOBS": "64"}),
        ("guards", on),
    ]
    text = io.StringIO()
    writer = csv.writer(text, lineterminator="\n")
    writer.writerow(["entries", "held_index", "control_bands", "ready_bands"])
    totals = [0, 0]
    for mode, extra in configs:
        lines = run([exe, mode], extra).splitlines()
        m = re.fullmatch(r"cases=(\d+) entries=(\d+) slots=(\d+) tickets_removed=(\d+)", lines.pop())
        require(m, "incomplete probe")
        cases, entries, slots, saved = map(int, m.groups())
        active = mode not in ("fallback", "guards")
        require(0 < cases <= entries <= slots and saved == (entries if active else 0), "ticket counts")
        totals[int(active)] += cases
        require(len(lines) == (5 if mode == "held" else 0), "case count")
        for line in lines:
            m = re.fullmatch(r"entries=(\d+) held_index=(\d+) completed_down_before_release=(\d+)/(\d+)", line)
            require(m, "missing delayed producer")
            n, held, left, right = map(int, m.groups())
            require(0 <= held < n and left == 80*held and right == 80*(n-1), "progress during hold")
            writer.writerow([n, held, left, right])
    require(totals == [13, 112], "incomplete coverage")
    for active, mode, expected in ((1, "held", (1, 2, 1, 2, 1)), (0, "fallback", (1, 5, 0, 0, 0))):
        diag = {"DS4_TEST_QUEUE169": str(active), "DS4_TEST_QUEUE169_AUDIT": "1"}
        stderr = run([exe, mode], diag, diagnostic=True)
        require(coverage(stderr.splitlines(), active) == expected, "diagnostic marker mismatch")
        run([exe, mode], {**diag, "DS4_TEST_QUEUE169_AUDIT": "01"})
    if not args.emit:
        require(text.getvalue() == HELD.read_text(), "different delayed producer results")
    print("PASS  112 active and 13 fallback cases, collision and delayed producer checks", file=sys.stderr)
    print(text.getvalue(), end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--maya", type=Path)
    mode.add_argument("--log", type=Path, help="audit a single diagnostic process, including startup")
    parser.add_argument("--active", type=int, choices=(0, 1))
    parser.add_argument("--check-flow", action="store_true", help="require the independent IQ flow counters")
    opt = parser.add_mutually_exclusive_group()
    opt.add_argument("--native", type=Path, help="local llama.cpp repository for real IQ and ggml checks")
    opt.add_argument("--sanitize", choices=["thread", "address,undefined"])
    parser.add_argument("--cxx", default=os.environ.get("CXX", "c++"), help="synthetic host compiler")
    parser.add_argument("--emit", action="store_true", help="print a new table without comparing to the published one")
    args = parser.parse_args()
    if args.log:
        require(args.active is not None and not (args.sanitize or args.native or args.emit),
                "--log needs --active and no build options")
        with args.log.open() as stream:
            n, entries, changed, moved, first = coverage(stream, args.active, args.check_flow)
        print(f"batches={n} entries={entries} changed={changed} moved={moved} first={first}")
        return
    require(args.active is None and not args.check_flow, "log switches require --log")
    with tempfile.TemporaryDirectory(prefix="queue169-") as name:
        tmp = Path(name).resolve()
        require(TOOLS.parent not in tmp.parents, "use a temporary directory outside the checkout")
        env = {k: v for k, v in os.environ.items() if not k.startswith(("DS4_", "MAYA_", "GIT_"))}
        env.update(TMPDIR=str(tmp), HOME=str(tmp), CLANG_MODULE_CACHE_PATH=str(tmp / "cache"),
                   GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1", GIT_CEILING_DIRECTORIES=str(tmp.parent),
                   GIT_NO_LAZY_FETCH="1", GIT_ALLOW_PROTOCOL="file", LC_ALL="C")

        def run(command, extra=None, diagnostic=False):
            p = sp.run(command, cwd=tmp, env={**env, **(extra or {})}, capture_output=True, text=True, timeout=180)
            if diagnostic and not p.returncode and MARKER.fullmatch(p.stderr.rstrip("\n")):
                return p.stderr
            if p.returncode or p.stderr:
                print(p.stderr[-2000:], file=sys.stderr)
                raise ValueError(f"{Path(command[0]).name} exit {p.returncode} or unexpected diagnostics")
            return p.stdout

        base, headers = public_tree(tmp, args.maya.resolve(), env, bool(args.native))
        prepare(tmp, base, headers, run, args.sanitize == "thread", PATCH)
        if args.native:
            native_check(tmp, args.native.resolve(), run, env, args.emit, queue=True)
        else:
            host(tmp, run, args)


if __name__ == "__main__":
    main()
