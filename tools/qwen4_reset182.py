#!/usr/bin/env python3
"""Check optional lazy resets against Strata and time the CPU indexes in isolation."""
import argparse
from collections import defaultdict
import csv
import os
from pathlib import Path
from statistics import median
import subprocess as sp
import sys
import tempfile

sys.dont_write_bytecode = True
import qwen4_suffix181 as suffix
from qwen4_suffix181 import corpus, restore, require, tokenizer_bytes, TOOLS, ROOT

PATCH = TOOLS / "qwen4-reset182.patch"
CPP = TOOLS / "qwen4_reset182.cpp"
REPORT = ROOT / "docs/data/qwen4-reset182.csv"
FLAG = "STRATA_GFX906_RESET182"
FIELDS = ["input", "version", "tokens", "pair", "full_reset_ns", "lazy_reset_ns", "full_total_ns", "lazy_total_ns"]


def summarize(rows, output, with_code=True):
    groups = defaultdict(list)
    for row in rows:
        v, n, pair, before, after, baseline, trial = map(int, row[1:])
        group = groups[row[0], v, n]
        require(pair == len(group) and 0 <= before <= baseline and 0 <= after <= trial
                and min(baseline, trial) > 0, "invalid sample")
        group.append((before, after, baseline, trial))
    inputs = ("random", "code") if with_code else ("random",)
    require(list(groups) == [(key, v, n) for key in inputs for v in (1, 2) for n in (16, 512, 4096, 32768, 131072, 262144)]
            and all(len(g) == 16 for g in groups.values()), "incomplete bracket")
    if output:
        print("input version tokens full_reset_us lazy_reset_us full_total_us lazy_total_us median_paired_change_pct wins")
        for (key, v, n), group in groups.items():
            totals = [median(col) / 1000 for col in zip(*group)]
            gains = [100 * (t / b - 1) for _, _, b, t in group]
            print(key, v, n, *(f"{x:.3f}" for x in totals), f"{median(gains):+.2f}", sum(x < 0 for x in gains))


def build(repo, work, sanitize, bench, stream="", replay=None):
    restore(repo, work)
    inc = work / "engine/include/strata/spec/suffix_drafter.hpp"
    src = work / "engine/src/spec/suffix_drafter.cpp"
    original = inc.read_bytes(), src.read_bytes()
    (work / "reference.hpp").write_text(inc.read_text().replace("namespace strata::", "namespace reference::"))
    (work / "reference.cpp").write_text(src.read_text().replace("namespace strata::", "namespace reference::")
                                       .replace("strata/spec/suffix_drafter.hpp", "reference.hpp"))
    sp.run(["git", "apply", "--no-index", PATCH], cwd=work, check=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith("STRATA_")}
    cxx = [os.environ.get("CXX", "c++"), "-std=c++20", "-O3", "-I.", "-Iengine/include", "-pthread"]
    if sanitize:
        cxx += ["-fsanitize=address,undefined", "-fno-omit-frame-pointer", "-fno-sanitize-recover=all"]
    gfx = ["-DSTRATA_HIP_GFX906=1"]
    sp.run([*cxx, *gfx, "engine/src/spec/suffix_drafter_test.cpp", "engine/src/spec/pack_bpe_codec.cpp",
            src, "-o", "unit"], cwd=work, check=True)
    for enabled in ("0", "1"):
        sp.run(["./unit"], cwd=work, env=dict(env, **{FLAG: enabled}), stdout=sp.DEVNULL, check=True)
    if replay:
        maya, path = replay
        raw = tokenizer_bytes(path)
        (work / "original").mkdir()
        (work / "original/tokenizer.json").write_bytes(raw)
        suffix.expand(raw, work / "expanded")
        sp.run([*cxx, *gfx, "-DREUSE_182=1", TOOLS / "qwen4_suffix181.cpp",
                "engine/src/spec/pack_bpe_codec.cpp", src, "-o", "replay"], cwd=work, check=True)
        payload = suffix.encode(maya, work / "original/tokenizer.json")
        result = sp.check_output(["./replay", "original", "expanded"], env=dict(env, **{FLAG: "1"}),
                                 cwd=work, input=payload)
        require(suffix.collect(result) == suffix.REPORT.read_text(), "reused drafter changed replay")
        print("9500 cases match the original fresh-index table")

    # Limit access to the disposable test copy. Use the same class definition in both units.
    header = inc.read_text()
    require(header.count("private:") == 1, "unexpected access markers")
    inc.write_text(header.replace("private:", "private:\n    friend struct ResetProbe;"))
    sp.run([*cxx, "-c", "reference.cpp", "-o", "reference.o"], cwd=work, check=True)
    for flags in ([], gfx):
        sp.run([*cxx, *flags, src, CPP, "reference.o", "-o", "check"], cwd=work, check=True)
        result = sp.check_output(["./check"], cwd=work, env=env, text=True)
        require(result.strip() == "98304 proposals checked", "unexpected comparison count")
    rows = []
    if bench:
        result = sp.check_output(["./check", "--bench"], cwd=work, env=env, input=stream, text=True)
        rows = list(csv.reader(result.splitlines()))
        summarize(rows, False, bool(stream))
    inc.write_text(header)
    sp.run(["git", "apply", "--no-index", "-R", PATCH], cwd=work, check=True)
    require((inc.read_bytes(), src.read_bytes()) == original, "patch reversal")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strata", type=Path)
    parser.add_argument("--maya", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--sanitize", action="store_true")
    parser.add_argument("--bench", action="store_true", help="emit paired CPU timings in CSV")
    parser.add_argument("--summary", type=Path)
    args = parser.parse_args()
    require(not (args.bench and args.sanitize) and (args.strata or not (args.bench or args.sanitize))
            and not (args.summary and args.strata), "use a separate source, benchmark or summary run")
    require(bool(args.maya) == bool(args.tokenizer) and (not args.tokenizer or args.strata),
            "code replay needs --strata, --maya and --tokenizer")
    if not args.bench:
        with (args.summary or REPORT).open() as f:
            reader = csv.reader(f)
            require(next(reader) == FIELDS, "header")
            rows = list(reader)
            summarize(rows, bool(args.summary), not args.summary or any(r[0] == "code" for r in rows))
    if args.strata:
        stream = ""
        if args.maya and args.bench:
            from tokenizers import Tokenizer
            tok = Tokenizer.from_str(tokenizer_bytes(args.tokenizer).decode())
            tok.encode_special_tokens = True
            stream = " ".join(str(i) for kind, _, text in corpus(args.maya) if kind == "copy"
                              for i in tok.encode(text, add_special_tokens=False).ids)
        with tempfile.TemporaryDirectory() as td:
            replay = (args.maya, args.tokenizer) if args.maya and not args.bench else None
            rows = build(args.strata, Path(td), args.sanitize, args.bench, stream, replay)
        if args.bench:
            out = csv.writer(sys.stdout, lineterminator="\n")
            out.writerow(FIELDS)
            out.writerows(rows)
            return
    if not args.summary:
        print("Qwen4 reset 182 OK", "2 builds x 98304 proposal checks, upstream tests and reversal"
              if args.strata else "384 timing pairs checked")


if __name__ == "__main__":
    main()
