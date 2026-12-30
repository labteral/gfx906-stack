#!/usr/bin/env python3
"""Check or explicitly time the pinned single-token IQ1_S patch. No downloads."""
import argparse
import csv
import os
from pathlib import Path
import platform
import shlex
import shutil
from statistics import median
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
from maya_iq1_single import PIN, TOOLS, add_planes, prepare, require

SHAPES = [(nb, rows, rotate) for nb, rows in ((9, 5120), (20, 2304)) for rotate in (0, 1)]


def summary(samples):
    require(len(samples) == 9 and all(len(s) == 3 and min(s) > 0 for s in samples), "invalid timing series")
    controls = [v for a, _, b in samples for v in (a, b)]
    tests = [v for _, v, _ in samples]
    spread = max((max(values) - min(values)) / min(values) for values in (controls, tests))
    wins = sum(v < min(a, b) for a, v, b in samples)
    gain = median((min(a, b) - v) / v for a, v, b in samples)
    if spread > 0.03:
        return "inconclusive_noise", wins, spread, ""
    verdict = "faster" if wins >= 7 and gain > 0.03 else "no_clear_win"
    return verdict, wins, spread, f"{100 * gain:.3f}"


def report(rows, workers, simd_delta=False, planes232=False):
    # Buffer the whole report until every bracket, shape and output has passed.
    require(len(rows) == 9 * len(SHAPES), "incomplete run")
    records = []
    for i, shape in enumerate(SHAPES):
        group = rows[9*i:9*i+9]
        nb, height, rotate = shape
        for r, row in enumerate(group, 1):
            require(row[:5] == (*shape, 32, r), "wrong shape, order or pass count")
        verdict, wins, spread, gain = summary([row[5:] for row in group])
        for row in group:
            records.append((workers, nb, height, "rotating" if rotate else "hot", *row[3:],
                            f"{100 * spread:.3f}", wins, gain, verdict))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    legs = "scaled_before_ns scaled_simd_delta_ns scaled_after_ns" if simd_delta else "before_ns scaled_ns after_ns"
    if planes232:
        legs = "before_ns planes232_ns after_ns"
    writer.writerow(f"workers nb rows buffers passes round {legs} spread_pct wins median_gain_pct verdict".split())
    writer.writerows(records)


def add_simd_delta(tmp, untimed):
    # Both sides start with the same verified experiment 139 source.
    control = tmp / "patched.inc"
    src = control.read_text()
    scalar = "(float) _mm_cvtsi128_si32(ps)"
    vector = "_mm_cvtss_f32(_mm_cvtepi32_ps(ps))"
    require(src.count(scalar) == 1, "unexpected IQ1_S delta conversion")
    if untimed:
        # Count the actual <1, 1> conversions per worker, never in the timed build.
        control.write_text(src.replace(scalar, f"(delta_hits[0] += (PairFma == 1), {scalar})"))
        vector = f"(delta_hits[1] += (PairFma == 1), {vector})"
    (tmp / "simd.inc").write_text(src.replace(scalar, f"scaled ? {vector} : {scalar}"))


def main(args, tmp):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GIT_", "MAYA_", "DS4_"))}
    env.update(TMPDIR=str(tmp), CLANG_MODULE_CACHE_PATH=str(tmp / "cache"), LC_ALL="C",
               GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1", GIT_NO_LAZY_FETCH="1",
               GIT_ALLOW_PROTOCOL="", GIT_CEILING_DIRECTORIES=str(tmp.parent))

    def run(cmd):
        return subprocess.run(cmd, check=True, stdout=subprocess.PIPE, cwd=tmp, env=env, timeout=180)

    if args.run_native:
        require(platform.machine().lower() in ("amd64", "x86_64"), "native timing requires x86-64")
    prepare(args.maya.resolve(), tmp, run)
    # Share the CPUID guard, actual dispatchers, deterministic generator and scalar oracle.
    support = (tmp / "maya_iq1_single.cpp").read_text()
    marker = "void check(const Case& c) {"
    require(support.count(marker) == 1, "unexpected single-token fixture")
    (tmp / "support.inc").write_text(support.partition(marker)[0] + "}  // namespace\n")
    src = "maya_iq1_bench.cpp"
    shutil.copyfile(TOOLS / src, tmp / src)
    cxx = shlex.split(args.cross or os.environ.get("CXX", "c++"))
    flags = ["-std=c++20", "-pthread", "-O3", "-fno-fast-math", "-ffp-contract=off"]
    if args.planes232:
        add_planes(tmp)
        flags.append("-DMAYA_PLANES232")
        print("Control = original IQ1_S, candidate = precomputed two-bit planes",file=sys.stderr)
    if args.simd_delta:
        add_simd_delta(tmp, not args.run_native and args.cross is None)
        flags.append("-DMAYA_SIMD_DELTA")
        print("Control = 139 scaled pairs, candidate = 139 + SIMD delta", file=sys.stderr)
    if args.cross is not None:
        run([*cxx, *flags, "-c", src, "-o", "native.o"])
        print("Native x86 benchmark compiled only", file=sys.stderr)
        return
    if not args.run_native:
        flags += ["-DMAYA_UNTIMED", "-DMAYA_EMULATE"]
    if args.sanitize:
        flags += ["-O1", "-fno-omit-frame-pointer", "-fsanitize=address,undefined", "-fno-sanitize-recover=all"]
    run([*cxx, *flags, src, "-o", "bench"])
    mode = "--run-native" if args.run_native else "--check"
    raw = run([tmp / "bench", mode, str(args.workers)]).stdout.decode("ascii")
    rows = [tuple(map(int, line.split(","))) for line in raw.splitlines()]
    if args.run_native:
        print(f"Maya {PIN}, FMA mode 3, {run([*cxx, '--version']).stdout.decode().splitlines()[0]}", file=sys.stderr)
        report(rows, args.workers, args.simd_delta, args.planes232)
    else:
        require(rows == [(*shape, 2) for shape in SHAPES], "incomplete emulation")
        if platform.machine().lower() in ("amd64", "x86_64"):
            run([*cxx, *[flag for flag in flags if flag != "-DMAYA_EMULATE"], src, "-o", "native"])
            check = subprocess.run([tmp / "native", "--check", str(args.workers)], cwd=tmp, env=env,
                                   stdout=subprocess.PIPE, timeout=180)
            if check.returncode == 77:
                print("SKIP native worker check on this CPU", file=sys.stderr)
            else:
                check.check_returncode()
                require(check.stdout == raw.encode("ascii"), "native worker check differs")
                print(f"Native AVX2 worker parity passed (workers={args.workers}, no timing)", file=sys.stderr)
        # Synthetic triples exercise the verdict rules without timing the emulator.
        stable = [(100, 95, 101)] * 9
        require(summary(stable)[0] == "faster", "stable sample failed")
        require(summary([(100, 99, 101)] * 9)[0] == "no_clear_win", "small difference passed")
        for outlier in ((100, 95, 104), (100, 105, 101)):
            require(summary(stable[1:] + [outlier])[0] == "inconclusive_noise", "noise passed")
        print(f"Emulated parity and verdict checks passed (workers={args.workers}, no timing)", file=sys.stderr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--maya", required=True, type=Path, help="local pinned Git repository or source export")
    parser.add_argument("--workers", type=int, choices=(1, 15), default=1)
    candidate = parser.add_mutually_exclusive_group()
    candidate.add_argument("--simd-delta", action="store_true", help="compare 139 against 139 with SIMD delta conversion")
    candidate.add_argument("--planes232", action="store_true", help="compare original rows against static IQ1_S copies")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check", action="store_true", help="untimed emulation and native x86 check where available (default)")
    modes.add_argument("--sanitize", action="store_true", help="untimed checks with address and undefined behavior sanitizers")
    modes.add_argument("--run-native", action="store_true", help="opt in to native x86-64 timing")
    modes.add_argument("--cross", metavar="CXX", help="compile native object only, e.g. 'clang++ -arch x86_64'")
    opts = parser.parse_args()
    require(not Path(tempfile.gettempdir()).resolve().is_relative_to(TOOLS.parent), "set TMPDIR outside checkout")
    with tempfile.TemporaryDirectory(prefix="maya-iq1-bench-") as directory:
        main(opts, Path(directory).resolve())
