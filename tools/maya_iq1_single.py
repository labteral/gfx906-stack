#!/usr/bin/env python3
"""Offline Maya IQ1_S parity check. Use a pinned local Git object or a verified export."""
import argparse
import hashlib
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import subprocess
import sys
import tempfile

TOOLS = Path(__file__).resolve().parent
DATA = TOOLS.parent / "docs/data/maya-iq1-single.csv"
PIN = "51748ca0ee993e970e7dd15f06bbac624531e102"
SOURCE = "src/ds4/ds4_iq_cpu.cpp"
HEADER = "third_party/ggml/ggml-common.h"
BEFORE = "8d0f3fe00f768929979133ff8deca4c24454b7efcaafb511e37071e07a4ddcd5"
AFTER = "f298dbe16345742357cc1a3e5f0f5e372b709b8cc98e9ac7b45c0185de8a1e4f"
COMMON = "0061131b615c5721fc88a78feeb22c1f8c450f1c2646a317d80796a653bf595c"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def extract(raw):
    text = raw.decode()

    def part(start, end):
        lo = text.index(start)
        return text[lo:text.index(end, lo)]

    return (part("IQ_AVX2 inline float hsum_ggml", "// IQ2_S / IQ3_S: 32")
            + part("int g_iq1_fma =", "// ---- the same rows in 512-bit")
            + part("void iq1s_rows_n(", "#endif  // IQ_X86"))


def prepare(root, tmp, run):
    def read(path, digest):
        if (root / ".git").exists() or (root / "objects").is_dir():
            data = run(["git", "-C", root, "cat-file", "blob", f"{PIN}:{path}"]).stdout
        else:
            data = (root / path).read_bytes()
        require(hashlib.sha256(data).hexdigest() == digest, f"unexpected {path} at {PIN}")
        return data

    raw = read(SOURCE, BEFORE)
    (tmp / "ggml-common.h").write_bytes(read(HEADER, COMMON))
    source = tmp / SOURCE
    source.parent.mkdir(parents=True)
    source.write_bytes(raw)
    (tmp / "original.inc").write_text(extract(raw))
    patch = TOOLS / "maya_iq1_single.patch"
    apply = ["git", "apply", "--no-index", "--whitespace=error"]
    run([*apply, "--check", patch])
    run([*apply, patch])
    changed = source.read_bytes()
    require(hashlib.sha256(changed).hexdigest() == AFTER, "unexpected patched source")
    (tmp / "patched.inc").write_text(extract(changed))
    run([*apply, "--reverse", "--check", patch])
    run([*apply, "--reverse", patch])
    require(source.read_bytes() == raw, "patch reversal changed the source")
    for name in ("maya_iq1_single.cpp", "maya_iq1_single_emu.hpp"):
        shutil.copyfile(TOOLS / name, tmp / name)
    print("Maya source, ggml header and patch round trip OK", file=sys.stderr)


def layouts(group, *, stage=True):
    if stage:
        group.add_argument('--stage251',dest='layout',action='store_const',const='stage251',
                           help='preserve the paired scale shuffle in a register')
        group.add_argument('--index259',dest='layout',action='store_const',const='index259',
                           help='form the 11-bit indices directly from shuffled high fields')
    for kind, help_text in (("planes232", "two-bit copies"), ("tile236", "transposed two-bit copies"),
                            ("pack237", "transposed seven-bit groups of four trits"),
                            ("line246", "one cache line including the eight scales and FP16 factor"),
                            ("trit281", "58 bytes including scales and FP16 factor"),
                            ("pair248", "share a scale vector across Q8 halves with original IQ1_S weights")):
        group.add_argument("--"+kind, dest="layout", action="store_const", const=kind, help=help_text)


def add_planes(tmp, kind="planes232", run=None):
    if kind in ('stage251','index259'):
        path=tmp/'src/ds4/maya_pair248.hpp'
        original=TOOLS/path.name
        shutil.copyfile(original,path)
        patch=['git','apply','--no-index','--whitespace=error','--include=src/ds4/maya_pair248.hpp']
        series=[TOOLS/'maya-stage251.patch']
        if kind=='index259':
            series.append(TOOLS/'maya-index259.patch')
        for change in series:
            before=path.read_bytes()
            run([*patch,change])
            require(path.read_bytes()!=before,'missing '+change.name+' change')
        shutil.copyfile(path,tmp/path.name)
        for change in reversed(series):
            run([*patch,'-R',change])
        require(path.read_bytes()==original.read_bytes(),'paired scale reversal failed')
        return ['-DMAYA_PAIR248','-DDS4_TEST_'+kind.upper()+'=1']
    if kind == "pair248":
        shutil.copyfile(TOOLS / "maya_pair248.hpp", tmp / "maya_pair248.hpp")
        return ["-DMAYA_PAIR248"]
    require(kind in ("planes232","tile236","pack237","line246","trit281"), "invalid IQ1_S layout")
    for name in ("maya_planes232.hpp", "maya_planes232_test.hpp"):
        shutil.copyfile(TOOLS / name, tmp / name)
    flags = ["-DMAYA_PLANES232"]
    if kind != "planes232":
        shutil.copyfile(TOOLS / "maya_tile236.hpp", tmp / "maya_tile236.hpp")
        flags.append("-DMAYA_TILE236")
    if kind == "pack237":
        flags.append("-DMAYA_PACK237")
    if kind == "line246":
        flags.append("-DMAYA_LINE246")
    if kind == "trit281":
        shutil.copyfile(TOOLS / "maya_trit281.hpp", tmp / "maya_trit281.hpp")
        flags.append("-DMAYA_TRIT281")
    return flags


def inspect_asm(asm):
    """Report compiler-specific static counts only when the corresponding labels are present."""
    functions = re.findall(r"^_+ZN\d+(original|disabled|enabled)14iq1s_rows_avx2ILi1E(Li[n01]+E)?\w+:"
                           r"[^\n]*\n(.*?)(?:\.seh_endproc|\.cfi_endproc)", asm, re.M | re.S)
    for name, specialization, body in functions:
        tag = {"Li1E": "fused", "Li0E": "unfused", "Lin1E": "fallback"}.get(specialization, "")
        wide = len(re.findall(r"\bvpmaddwd\b.*%ymm", body))
        label = f"{name} {tag}".rstrip()
        print(f"  {label} YMM vpmaddwd={wide} vpmaddubsw={body.count('vpmaddubsw')}", file=sys.stderr)
        # GCC can emit separate straight-line loops for the two scalar accumulation modes.
        for loop in re.finditer(r"^(\.L\d+):\n((?:\t[^\n]+\n)+)", body, re.M):
            block, backedge, _ = loop[2].partition("jne\t" + loop[1] + "\n")
            if backedge and block.count("vpsignb") == 8:
                ops = [s for s in (block + backedge).splitlines() if not s.startswith("\t.")]
                mode = "unfused" if "vaddss" in block else "fused"
                print(f"    {mode} loop: {len(ops)} instructions, "
                      f"{sum('(' in s for s in ops)} with a memory operand", file=sys.stderr)


def check(args, tmp):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GIT_", "MAYA_", "DS4_"))}
    env.update(TMPDIR=str(tmp), CLANG_MODULE_CACHE_PATH=str(tmp / "cache"), LC_ALL="C",
               GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1", GIT_NO_LAZY_FETCH="1",
               GIT_ALLOW_PROTOCOL="", GIT_CEILING_DIRECTORIES=str(tmp.parent))

    def run(cmd, strict=True):
        return subprocess.run(cmd, check=strict, cwd=tmp, env=env, stdout=subprocess.PIPE, timeout=180)

    prepare(args.maya.resolve(), tmp, run)
    flags = ["-std=c++20", "-O3", "-fno-fast-math", "-ffp-contract=off"]
    source = "maya_iq1_single.cpp"
    if args.layout:
        flags += [*add_planes(tmp, args.layout, run), "-DMAYA_PLANES_CHECK"]
    for command in args.cross:
        cxx = shlex.split(command)
        run([*cxx, *flags, "-march=broadwell", "-S", source, "-o", "probe.s"])
        run([*cxx, "-c", "probe.s", "-o", "probe.o"])
        print(f"{command} x86-64 object built (compile only)", file=sys.stderr)
        inspect_asm((tmp / "probe.s").read_text())

    cxx = shlex.split(env.get("CXX", "c++"))
    if args.sanitize:
        flags += ["-O1", "-fno-omit-frame-pointer", "-fsanitize=address,undefined", "-fno-sanitize-recover=all"]
    run([*cxx, *flags, "-DMAYA_EMULATE", source, "-o", "emulated"])
    result = run([tmp / "emulated"]).stdout
    require(result == DATA.read_bytes(), "emulated result differs from the checked CSV")
    if args.layout in ("pair248","stage251","index259"):
        print(f"IQ1_S {args.layout}, original weights, one-position and fallback dispatch checked", file=sys.stderr)
    elif args.layout:
        print(f"IQ1_S {args.layout}, all copied codes, partial-copy and multi-position fallbacks checked",file=sys.stderr)
    print("Emulated kernels, integer lanes, dispatch counts, scalar reference and CSV OK", file=sys.stderr)
    native = False
    if platform.machine().lower() in ("amd64", "x86_64"):
        # No global -mavx flags. The executable checks CPUID and XCR0 before calling Maya.
        run([*cxx, *flags, source, "-o", "native"])
        test = run([tmp / "native"], strict=False)
        if test.returncode != 77:
            test.check_returncode()
            require(test.stdout == result, "native result differs from emulation")
            print("Native AVX2 kernels and scalar reference OK", file=sys.stderr)
            native = True
    else:
        print("SKIP native AVX2 execution on non-x86 host", file=sys.stderr)
    require(native or not args.require_native, "native AVX2 execution was required")
    sys.stdout.buffer.write(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--maya", required=True, type=Path, help="local Maya Git repository or pinned source tree")
    parser.add_argument("--require-native", action="store_true", help="fail if native AVX2 execution is skipped")
    layouts(parser.add_mutually_exclusive_group())
    parser.add_argument("--sanitize", action="store_true", help="enable address and undefined behavior sanitizers")
    parser.add_argument("--cross", action="append", default=[], metavar="CXX",
                        help="also build a Broadwell object, e.g. 'clang++ -arch x86_64' (repeatable)")
    args = parser.parse_args()
    temp_base = Path(tempfile.gettempdir()).resolve()
    require(not temp_base.is_relative_to(TOOLS.parent), "set TMPDIR outside the checkout")
    with tempfile.TemporaryDirectory(prefix="maya-iq1-single-") as directory:
        check(args, Path(directory).resolve())
