"""Static gfx906 comparison of Strata narrow layouts. No GPU runtime."""
import argparse
import csv
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from maya_fetch_isa import TARGET, metric
from qwen4_offline import PATCH, ROOT, TOOLS, between, require, restore, run, snapshot

REPORT = ROOT / "docs/data/qwen4-isa.csv"
# Dense dispatcher layouts. Q5_K uses the eight-row pass for ordinary output widths.
LAYOUTS = (("Q8_0", "Q80", 4, 2, 2), ("Q4_K", "Kq<false>", 4, 4, 2),
           ("Q5_K", "Kq<true>", 8, 4, 1), ("IQ4_XS", "Iq4xs", 4, 2, 2))
HEADER = """
#undef __launch_bounds__
#define __launch_bounds__(x,y) __attribute__((amdgpu_flat_work_group_size(1,x),amdgpu_waves_per_eu(y)))
#define __lane_id() (__builtin_amdgcn_workitem_id_x() & 63)
#define __float_as_int(x) __builtin_bit_cast(int,x)
#define __int_as_float(x) __builtin_bit_cast(float,x)
#define __ushort_as_half(x) __builtin_bit_cast(_Float16,x)
#define __half2float(x) static_cast<float>(x)
#define fmaf __builtin_fmaf
using uint32_t = unsigned;
using uint2 = unsigned __attribute__((ext_vector_type(2)));
namespace std {
template<bool X, class A, class B> struct If {using type=A;};
template<class A, class B> struct If<false,A,B> {using type=B;};
template<bool X, class A, class B> using conditional_t = typename If<X,A,B>::type;
}
"""


def source_code(files, kind, columns, waves, pr, dp, lb):
    hc = files["gfx906_narrow_hc.cuh"].decode()
    fold = between(hc, "template <int BIT>", "__device__ __forceinline__ float dot8")
    dense = files["gfx906_narrow_dense.cuh"].decode()
    inst = (f"template __global__ void nd::kernel<nd::{kind},{columns},{waves},{pr},{dp},{lb}>"
            "(const uint8_t*, const nd::Q81*, float*, int,int,int);")
    return HEADER + "namespace nhc {\n" + fold + "}\n" + dense[dense.index("namespace nd {"):] + "\n" + inst + "\n"


def measure(asm):
    require(TARGET in asm and metric(r"^\s*\.wavefront_size:", asm) == 64, "target or wave size")
    values = {k: metric(r"^\s*\." + k + ":", asm) for k in (
        "vgpr_count", "sgpr_count", "vgpr_spill_count", "sgpr_spill_count",
        "private_segment_fixed_size", "group_segment_fixed_size")}
    values["code_bytes"] = metric(r"^; codeLenInByte =", asm)
    values["occupancy"] = metric(r"^; Occupancy:", asm)
    for k in ("v_dot4_i32_i8", "ds_swizzle_b32", "ds_bpermute_b32", "s_barrier"):
        values[k] = len(re.findall(r"^\s*" + k + r"\b", asm, re.MULTILINE))
    values["vm_waits"] = len(re.findall(r"^\s*s_waitcnt.*vmcnt", asm, re.MULTILINE))
    return values


def layouts():
    for fmt, kind, pr, dp, lb in LAYOUTS:
        for waves in (1, 2):
            for name, columns in (("base", 4), ("trial", 3)):
                yield "three", fmt, kind, waves, name, columns, pr, dp, lb
    for name, dp in (("base", 4), ("trial", 2)):
        yield "four", "Q4_K", "Kq<false>", 2, name, 4, 4, dp, 2
    # Compare two even-pass layouts. Both use the same grid and PR, only depth varies.
    for columns in (2, 3, 4):
        for name, dp in (("alternative", 4), ("trial", 1)):
            yield "tail", "Q5_K", "Kq<true>", 2, name, columns, 4, dp, 2


def probe(clang):
    version = subprocess.check_output([clang, "--version"], text=True).splitlines()[0]
    with tempfile.TemporaryDirectory() as work:
        tmp = Path(work).resolve()
        require(ROOT not in tmp.parents, "set TMPDIR outside checkout")
        base = restore(tmp)
        run(tmp, ["git", "apply", "--whitespace=error", "-"], data=PATCH.read_bytes(), stage="apply")
        trial = snapshot(tmp)
        run(tmp, ["git", "apply", "-R", "-"], data=PATCH.read_bytes(), stage="reverse")
        require(snapshot(tmp) == base, "round trip mismatch")
        for case, fmt, kind, waves, name, columns, pr, dp, lb in layouts():
            files = base if name == "base" else trial
            source = source_code(files, kind, columns, waves, pr, dp, lb)
            cmd = [clang, "-O3", "-std=c++17", "-x", "hip", "--offload-arch=" + TARGET,
                   "--cuda-device-only", "-nogpuinc", "-nogpulib", "-nostdinc", "-include",
                   TOOLS/"maya_fetch_probe.hpp", "-S", "-", "-o", "-"]
            asm = subprocess.check_output(cmd, cwd=tmp, input=source, text=True)
            yield dict(case=case, format=fmt, n_in=2048*waves, variant=name, tp=columns, pr=pr, dp=dp,
                       compiler=version, **measure(asm))


def check(rows):
    require(len({r["compiler"] for r in rows}) == 1, "compiler consistency")
    require([(r["case"], r["format"], int(r["n_in"]), r["variant"], int(r["tp"]),
              int(r["pr"]), int(r["dp"])) for r in rows] ==
            [(case, fmt, 2048*waves, name, tp, pr, dp)
             for case, fmt, _, waves, name, tp, pr, dp, _ in layouts()], "layout coverage")
    for r in rows:
        for field in ("vgpr_count", "sgpr_count", "code_bytes", "occupancy", "ds_swizzle_b32", "ds_bpermute_b32"):
            require(int(r[field]) > 0, field)
        for field in ("vgpr_spill_count", "sgpr_spill_count", "private_segment_fixed_size"):
            require(int(r[field]) >= 0, field)
        joint = int(r["n_in"]) == 4096
        require(int(r["group_segment_fixed_size"]) == 512 * joint, "shared storage")
        require(int(r["s_barrier"]) == 2 * joint, "barrier sites")
        require(int(r["v_dot4_i32_i8"]) == int(r["tp"]) * (8*int(r["pr"]) +
                (8 if r["format"] in ("Q4_K", "Q5_K") else 0)), "dot product sites")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clang", help="Clang++ with AMDGPU backend, omit to check published data")
    args = parser.parse_args()
    if args.clang:
        data = list(probe(args.clang))
    else:
        with REPORT.open() as f:
            data = list(csv.DictReader(f))
    check(data)
    writer = csv.DictWriter(sys.stdout, fieldnames=data[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(data)
