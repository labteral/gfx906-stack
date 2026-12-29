#!/usr/bin/env python3
"""Compare the original and optional Q6_K row layouts offline, outside Strata."""
import argparse
import csv
import hashlib
import io
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
import qwen4_offline as q
from qwen4_offline import between, replace, require

HERE = Path(__file__).resolve().parent
REPORT = HERE.parent / "docs/data/qwen4-q6.csv"
KERNEL = "3cd8bc5371bf295fb15b640158d5064c6f48369bee7f4d36d1497f3f0d2e882f"


def additions(number):
    patch, = q.SERIES.glob(number + "-*.patch")
    return "\n".join(line[1:] for line in patch.read_text().splitlines()
                     if line.startswith("+") and not line.startswith("+++"))


def sources(work):
    narrow = q.restore(work)["gfx906_narrow.cu"].decode()
    dispatch = between(narrow, "bool gfx906_narrow_mmvq(", "#undef GO")
    require(re.findall(r"case (\d+):", dispatch) == ["8", "12", "13", "23"] and
            "default: return false;" in dispatch, "review 0066 dispatch")
    wide = additions("0046")
    require("case 14: dense_launch<DQ6>" in wide and "? std::atoi(e) : 9;" in wide,
            "review 0046 dispatch")
    patch = additions("0012")
    require("std::is_same<F, Q6KTraits>" in patch and "if (q6k_wide_on())" in patch
            and "q6k_wide_kernel<NCOLS, 2>" in patch, "review 0012 selection")
    body = between(patch, "template<int NCOLS, int RR>", "bool q6k_wide_on()")
    require(hashlib.sha256(body.encode()).hexdigest() == KERNEL, "review 0012 kernel")
    # Both sides know the same row width. The packed stride depends on it.
    body = replace(body, "    const int lane =", "    if (n_in != 2048) return;\n    const int lane =")
    # Model packed vector reads without overclaiming alignment. Use unsigned
    # intermediates for the bit shifts and wraparound in the byte subtraction.
    body = replace(body, "*reinterpret_cast<const int4*>(", "load4(", 4)
    body = replace(body, "((vh[k] >> (4 * i)) << 4)", "(unsigned(vh[k] >> (4 * i)) << 4)")
    body = replace(body, "int(0x80808080)", "0x80808080u", 2)
    trial = replace(body, "const Q6KBlock* __restrict__ w", "const Q6Row* __restrict__ w")
    reads = between(trial, "const Q6KBlock* b =", "// q6_q8_dot_sc's weight bytes")
    trial = replace(trial, reads, """int vl[4]; unsigned vh[4];
                load_q6(w[row], 8*kbx + (g & 7), vl, vh, sc0[r], sc1[r], d[r]);
                """)
    for decl in ("const int so =", "const int vh_shift =", "const int qh_int ="):
        trial = replace(trial, between(trial, decl, "\n"), "")
    return {"control": body, "packed": trial}


def cpu(work, kernels, clang, sanitize, repack):
    for name, body in kernels.items():
        body = body.replace("#pragma unroll\n", "")  # limit host code size
        store = "y[std::size_t(j) * n_out + row0 + r]"
        body = replace(body, store, "output(y, std::size_t(j) * n_out + row0 + r)")
        (work / (name + ".inc")).write_text("namespace " + name + " {\n" + body + "}\n")
    flags = (["-O1", "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
              "-fno-omit-frame-pointer"] if sanitize else ["-O2"])
    cmd = [clang, "-std=c++17", *flags, "-fno-fast-math", "-ffp-contract=off", "-fno-unroll-loops", "-I.",
           HERE / "qwen4_q6.cpp", "-o", "check"]
    subprocess.run(cmd, check=True, cwd=work, env=dict(os.environ, TMPDIR=str(work)))
    args = ["./check", "--repack"] if repack else ["./check"]
    result = subprocess.check_output(args, cwd=work, text=True)
    rows = list(csv.DictReader(io.StringIO(result)))
    require([(int(r["columns"]), int(r["rr"])) for r in rows] ==
            [(n, rr) for n in range(1, 9) for rr in (1, 2, 4)], "CPU coverage")
    return rows


DEVICE = """
namespace std { using size_t = __SIZE_TYPE__; }
using int4 = int __attribute__((ext_vector_type(4)));
using uint2 = unsigned __attribute__((ext_vector_type(2)));
#include "qwen4_q6.hpp"
#define STRATA_DP4A(a,b,c) __builtin_amdgcn_sdot4(a,b,c,false)
#define __low2float(ds) float(__builtin_bit_cast(_Float16, (unsigned short)(ds)))
// All XOR offsets are < 16, so the partner stays in the same 16-lane group.
__device__ __forceinline__ float __shfl_xor(float v, int off, int) {
    unsigned lane = __builtin_amdgcn_workitem_id_x() & 63;
    int r = __builtin_amdgcn_ds_bpermute(4*(lane ^ off), __builtin_bit_cast(int, v));
    return __builtin_bit_cast(float, r);
}
"""


def assembly(work, clang, body, name, columns, rr):
    from qwen4_isa import TARGET
    typ = "Q6KBlock" if name == "control" else "Q6Row"
    inst = (f"template __global__ void q6k_wide_kernel<{columns},{rr}>"
            f"(const {typ}*, const Q81Block*, float*, int, int);\n")
    cmd = [clang, "-std=c++17", "-O3", "-fno-fast-math", "-ffp-contract=off", "-x", "hip",
           "--offload-arch=" + TARGET, "--cuda-device-only", "-nogpuinc", "-nogpulib",
           "-nostdinc", "-I", HERE, "-include", q.TOOLS / "maya_fetch_probe.hpp", "-S", "-", "-o", "-"]
    return subprocess.check_output(cmd, cwd=work, input=DEVICE + body + inst, text=True,
                                   env=dict(os.environ, TMPDIR=str(work)))


def probe(work, kernels, clang, rows):
    from qwen4_isa import measure
    version = subprocess.check_output([clang, "--version"], cwd=work, text=True).splitlines()[0]
    for row in rows:
        t, rr = int(row["columns"]), int(row["rr"])
        row["compiler"] = version
        for name, body in kernels.items():
            asm = assembly(work, clang, body, name, t, rr)
            metrics = measure(asm)
            require(metrics["v_dot4_i32_i8"] == 8*t*rr, "static dot count")
            require(metrics["ds_bpermute_b32"] == 16*t*rr, "static shuffle count")
            row["dots"] = metrics["v_dot4_i32_i8"]
            row["shuffles"] = metrics["ds_bpermute_b32"]
            fields = ("vgpr_count", "sgpr_count", "vgpr_spill_count", "sgpr_spill_count",
                      "private_segment_fixed_size", "code_bytes", "vm_waits")
            for key in fields:
                row[name + "_" + key] = metrics[key]
            loads = re.findall(r"^\s*(?:global|flat)_load_(\w+)\b", asm, re.MULTILINE)
            require(loads, "no global load instructions")
            for op in ("dwordx4", "dwordx2", "dword", "ushort", "sbyte"):
                row[name + "_" + op] = loads.count(op)
            row[name + "_loads"] = len(loads)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clang", default="clang++", help="C++17 Clang++ executable")
    parser.add_argument("--repack", action="store_true", help="also pack rows and compare every bit")
    parser.add_argument("--sanitize", action="store_true", help="build the CPU test with ASan and UBSan")
    parser.add_argument("--probe", action="store_true", help="include --repack and compile static gfx906 assembly")
    parser.add_argument("--csv", action="store_true", help="include --probe and print a new table")
    args = parser.parse_args()
    repack = args.repack or args.probe or args.csv
    parent = Path(tempfile.gettempdir()).resolve()
    require(parent != q.ROOT and q.ROOT not in parent.parents, "set TMPDIR outside checkout")
    with tempfile.TemporaryDirectory(dir=parent) as tmp:
        work = Path(tmp)
        kernels = sources(work)
        rows = cpu(work, kernels, args.clang, args.sanitize, repack)
        if args.probe or args.csv:
            probe(work, kernels, args.clang, rows)
    if args.csv:
        writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        return
    with REPORT.open() as f:
        expected = list(csv.DictReader(f))
    require(len(rows) == len(expected), "reference CSV length")
    for row, ref in zip(rows, expected):
        for key, value in row.items():
            require(str(value) == ref.get(key), f"CSV mismatch for {key}, T={row['columns']} RR={row['rr']}")
    total = sum(int(r["outputs"]) for r in rows)
    variants = "0012, packed and scalar" if repack else "0012 and scalar"
    print(f"PASS  {total:,} bitwise FP32 checks ({variants}), {len(rows)} cases")
    if args.probe:
        print("PASS  static gfx906 compiler results match the reference")


if __name__ == "__main__":
    main()
