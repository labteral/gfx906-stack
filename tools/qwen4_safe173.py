#!/usr/bin/env python3
"""Check the Q6_K wide reader's source addresses using the real HIP int4 on CPU."""

import argparse
from pathlib import Path
import re
import shutil
import subprocess as sp
import sys
import tempfile

sys.dont_write_bytecode = True
import qwen4_pair163 as pair
from qwen4_offline import ROOT, TOOLS, require

DATA = ROOT / "docs/data/qwen4-safe173.csv"


def reference():
    # 16 lanes x four passes, two weight rows and T activation columns.
    # Eight legal weight starts and four activation starts, as whole records.
    rows = ["columns,field,base0_reads,base0_unaligned,all_reads,all_unaligned"]
    for t in range(1, 7):
        for name in ("ql", "qh"):
            rows.append(f"{t},{name},512,448,4096,3584")
        # From a 16-byte base, u1 starts at 12 or 0, u0 starts at 4 or 8.
        for name, count in (("u1", 256), ("u0", 512)):
            rows.append(f"{t},{name},{512*t},{count*t},{2048*t},{1536*t}")
    return "\n".join(rows) + "\n"


def extract(tmp, control, trial):
    # pair.kernels has already checked all six addresses against 0012.
    offsets = []
    for field in ("iqs0", "bq8", "qh_int"):
        line, = re.findall(r"^ *const int " + field + r" = .*;", trial, re.M)
        require(line in control, "lane expression changed")
        offsets.append(line.strip())
    (tmp / "lane-offsets.inc").write_text("\n".join(offsets) + "\n")
    copies = re.findall(r"^ *(__builtin_memcpy\(&\w+, [^;]+;)", trial, re.M)
    require(len(copies) == 6 and copies[4:] == copies[3:1:-1], "activation read mismatch")
    for group, lines in (("q6", copies[:2]), ("q8", copies[2:4])):
        (tmp / ("safe-" + group + ".inc")).write_text("\n".join(lines) + "\n")


def exercise(tmp, cc, strata, inputs):
    env = pair.environment(tmp, cc)
    work = tmp / "project"
    work.mkdir()
    pair.head.restore(strata, work, env)
    before = pair.head.snapshot(work)
    pair.apply(work)
    extract(tmp, *pair.kernels(before, pair.head.snapshot(work)))
    inc = pair.hip.headers(tmp, inputs, env) / "opt/rocm-7.2.4/include"
    env.update(ASAN_OPTIONS="detect_leaks=0", UBSAN_OPTIONS="halt_on_error=1")
    sp.run([cc, "-std=c++17", "-O1", "-fno-omit-frame-pointer", "-D__HIP_PLATFORM_AMD__=1",
            "-fsanitize=address,undefined,alignment", "-fno-sanitize-recover=all",
            "-I.", "-I", TOOLS, "-isystem", inc, Path(__file__).resolve().with_suffix(".cpp"),
            "-o", "loads"], check=True, env=env, cwd=tmp)
    test = sp.run(["./loads"], check=True, cwd=tmp, env=env, capture_output=True, text=True)
    require(not test.stderr and test.stdout == reference(), "copy or histogram mismatch")
    return test.stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strata", type=Path)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--clang", default="clang++")
    parser.add_argument("--csv", action="store_true")
    opt = parser.parse_args()
    if bool(opt.strata) != bool(opt.inputs) or (opt.csv and not opt.inputs):
        parser.error("supply both --strata and --inputs to run CPU checks or emit CSV")
    if opt.strata:
        cc = Path(shutil.which(opt.clang) or opt.clang).absolute()
        with tempfile.TemporaryDirectory(prefix="qwen4-safe173-") as name:
            data = exercise(Path(name), cc, opt.strata.resolve(), opt.inputs.resolve())
        print("PASS  HIP int4 byte copies, 135,168 reads under ASan and UBSan", file=sys.stderr)
        if opt.csv:
            sys.stdout.write(data)
            return
    require(DATA.read_text() == reference(), "review Q6_K and Q8_1 alignment table")
    print("PASS  24 field/width counts including all legal record alignments", file=sys.stderr)


if __name__ == "__main__":
    main()
