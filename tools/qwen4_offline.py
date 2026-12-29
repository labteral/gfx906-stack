#!/usr/bin/env python3
"""Rebuild two Strata source snapshots in a temporary directory and test on CPU."""

import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
SERIES = ROOT / "engines/strata/patches"
CUDA = Path("engine/src/kernels/cuda")
PATCH = TOOLS / "qwen4_narrow_rows.patch"
REPORT = ROOT / "docs/data/qwen4-offline.csv"
BLOBS = {
    "gfx906_narrow.cu": "cf18c29961e74c60592396cef763ab644aabc52a",
    "gfx906_narrow_dense.cuh": "3be2f00e22469b06b6a78b904bc2751f50f1048e",
    "gfx906_narrow_hc.cuh": "997af577c42f4de80579fe7e5438c78a49b0b994",
}
FLAG = "STRATA_GFX906_NARROW_"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def run(directory, args, *, data=None, switches=None, stage):
    # Do not inherit Strata settings, Git configuration, compiler options or log paths.
    env = dict(PATH=os.environ["PATH"], TMPDIR=str(directory), LC_ALL="C",
               GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull,
               GIT_CEILING_DIRECTORIES=str(directory.parent),
               GIT_OPTIONAL_LOCKS="0", GIT_TERMINAL_PROMPT="0")
    env.update({FLAG + k: v for k, v in (switches or {}).items()})
    result = subprocess.run(args, cwd=directory, input=data, capture_output=True, env=env)
    require(result.returncode == 0, stage + " failed")
    return result.stdout


def snapshot(directory):
    return {f.name: f.read_bytes() for f in (directory / CUDA).iterdir()}


def restore(directory):
    for number in ("0065", "0066"):
        patches = list(SERIES.glob(number + "-*.patch"))
        require(len(patches) == 1, "expected one patch " + number)
        run(directory, ["git", "apply", "--include=" + str(CUDA / "gfx906_narrow*"), "-"],
            data=patches[0].read_bytes(), stage="reconstruct " + number)
    source = snapshot(directory)
    blobs = {k: hashlib.sha1(b"blob %d\0" % len(v) + v).hexdigest() for k, v in source.items()}
    require(blobs == BLOBS, "unexpected Strata source revision")
    return source


def between(text, first, last):
    start = text.index(first)
    return text[start:text.index(last, start)]


def replace(text, old, new, n=1):
    require(text.count(old) == n, "unexpected source structure")
    return text.replace(old, new)


def adapt(directory, source, name):
    """Keep the original dispatch, dot products, loads, reduction and stores."""
    cu = source["gfx906_narrow.cu"].decode()
    dense = source["gfx906_narrow_dense.cuh"].decode()
    hc = source["gfx906_narrow_hc.cuh"].decode()
    if name == "base":
        helpers = between(hc, "template <int BIT>", "__device__ __forceinline__ float dot8")
        (directory / "wave.inc").write_text("namespace nhc {\n" + helpers + "}\n")
    dense = dense[dense.index("namespace nd {"):]
    # Give a sequential emulator one shared tile per loop iteration. Count
    # actual fetches and validate each writer before indexing the output.
    dense = replace(dense, "__shared__ float part[2][32 * 2];", "Scratch part;")
    dense = replace(dense, "D::load(", "++counts.loads; D::load(")
    dense = replace(dense, "y[(size_t) t * n_out + row] =", "store(y, t, row, T, n_out) =", 2)
    launch = between(cu, "template <class D, int TP,", "}  // namespace")
    for wk in ("1", "2"):
        params = "D, TP, " + wk + ", PR, DP, LB"
        kernel = "nd::kernel<" + params + ">"
        launch = replace(launch, kernel + "<<<blocks, 256, 0, st>>>(w, x, y, n_in, n_out, T);",
                         "record<" + params + ", nd::Q81, " + kernel + ">(blocks);")
    dispatch = between(cu, "bool gfx906_narrow_mmvq(", "}  // namespace strata::kernels")
    enabled = between(cu, "bool on(", "void check_launch(")
    (directory / (name + ".inc")).write_text(
        "namespace " + name + " {\n" + dense + "\n"
        + enabled + launch + dispatch + "}\n")


def check(directory, sanitize, compiler):
    base = restore(directory)
    adapt(directory, base, "base")
    patch = PATCH.read_bytes()
    apply = ["git", "apply", "--whitespace=error"]
    for options in (["--check"], []):
        run(directory, apply + options + ["-"], data=patch, stage="candidate application")
    candidate = snapshot(directory)
    require(set(candidate) == set(base) and
            {k for k in base if candidate[k] != base[k]} ==
            {"gfx906_narrow.cu", "gfx906_narrow_dense.cuh"}, "unexpected candidate scope")
    adapt(directory, candidate, "trial")
    run(directory, apply + ["--reverse", "-"], data=patch, stage="reverse application")
    require(snapshot(directory) == base, "round trip mismatch")

    flags = ["-O2"]
    if sanitize:
        flags = ["-O1", "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
                 "-fno-omit-frame-pointer"]
    command = [compiler, "-std=c++17", *flags, "-fno-fast-math", "-ffp-contract=off",
               "-fno-strict-aliasing", "-I.", "-o", "check", str(TOOLS / "qwen4_narrow_check.cpp")]
    run(directory, command, stage="host compilation")
    run(directory, ["./check", "default"], stage="default layout and numeric control")
    for value in ("", "0", "01", "10", "true"):
        run(directory, ["./check", "off"], switches={"ROWS": value, "DEPTH": value}, stage="disabled layout")
    for mode, settings in (("disabled", {"DENSE": "0"}), ("filter", {"TYPES": "12,23"})):
        run(directory, ["./check", mode], switches={"ROWS": "1", **settings}, stage=mode)
    for mode, value in (("depth", "0"), ("both", "1")):
        run(directory, ["./check", mode], switches={"ROWS": value, "DEPTH": "1"}, stage=mode)
    return run(directory, ["./check", "on"], switches={"ROWS": "1"}, stage="host equivalence")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sanitize", action="store_true", help="use AddressSanitizer and UBSan")
    parser.add_argument("--cxx", help="C++17 compiler executable")
    parser.add_argument("--csv", action="store_true", help="print deterministic aggregate CSV")
    args = parser.parse_args()
    # Older Apple Clang ASan runtimes can abort before main on recent macOS.
    llvm = Path("/opt/homebrew/opt/llvm/bin/clang++")
    compiler = args.cxx or (str(llvm) if args.sanitize and llvm.is_file() else "c++")
    temporary = Path(tempfile.gettempdir()).resolve()
    require(temporary != ROOT and ROOT not in temporary.parents, "use a temporary directory outside the repo")
    with tempfile.TemporaryDirectory(dir=temporary) as work:
        result = check(Path(work), args.sanitize, compiler)
    if args.csv:
        sys.stdout.buffer.write(result)
    else:
        require(result == REPORT.read_bytes(), "aggregate results differ from the reference CSV")
        print("PASS  Strata blobs, patch round trip, dispatch, host barrier counts, output bits and work counts")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as exc:
        # Keep machine-specific paths, compiler output and diagnostics out of reports.
        print("FAIL  " + (str(exc) if isinstance(exc, ValueError) else "local file or tool unavailable"),
              file=sys.stderr)
        sys.exit(1)
