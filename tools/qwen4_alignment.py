#!/usr/bin/env python3
"""Check packed Strata narrow GEMV reads on CPU and optionally cross-compile for gfx906."""

import argparse
import csv
import io
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
import qwen4_offline as q
from qwen4_offline import require

DENSE = "gfx906_narrow_dense.cuh"
REPORT = q.ROOT / "docs/data/qwen4-alignment.csv"
LLVM = Path("/opt/homebrew/opt/llvm/bin/clang++")
FORMATS = {"Q8_0": "Q80", "Q4_K": "Kq<false>", "Q5_K": "Kq<true>", "IQ4_XS": "Iq4xs"}


def snapshots(work, compose):
    base = q.restore(work)
    patch = (q.TOOLS / "qwen4_alignment.patch").read_bytes()

    def apply(data, reverse=False):
        cmd = ["git", "apply", "--whitespace=error"] + (["-R"] if reverse else [])
        for flags in (["--check"], []):
            q.run(work, cmd + flags + ["-"], data=data, stage="patch reversal" if reverse else "patch application")
        return q.snapshot(work)

    fixed = apply(patch)
    require(fixed.keys() == base.keys() and {f for f in base if base[f] != fixed[f]} == {DENSE},
            "expected a dense header change only")
    require(apply(patch, True) == base, "alignment round trip")
    together = None
    if compose:
        rows = q.PATCH.read_bytes()
        rows_only = apply(rows)
        together = apply(patch)
        require(apply(patch, True) == rows_only and apply(rows, True) == base, "rows-first reversal")
        require(apply(patch) == fixed and apply(rows) == together, "different combined sources")
        require(apply(rows, True) == fixed and apply(patch, True) == base, "alignment-first reversal")
    return base, fixed, together


# Compile the actual format loaders and the activation portion of the kernel.
# Return the low half's bits as an exact integer-valued float, skipping conversion.
HOST = r"""
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <type_traits>
#include <vector>
#define __device__
#define __forceinline__ inline
using uint4 = unsigned __attribute__((ext_vector_type(4)));
using uint2 = unsigned __attribute__((ext_vector_type(2)));
static_assert(sizeof(uint4) == 16 && alignof(uint4) == 16);
static_assert(sizeof(uint2) == 8 && alignof(uint2) == 8);
static float __half2float(uint16_t h) { return h; }
static uint16_t __ushort_as_half(uint16_t h) { return h; }
uint32_t perm(uint32_t, uint32_t, uint32_t);  // decoders are never called
// LOADERS
static_assert(sizeof(Q81) == 36 && alignof(Q81) == 4 && offsetof(Q81, q) == 4);
// Do not let the optimizer fold a copied field and its reference together.
template <class D>
__attribute__((noinline)) void read_w(const uint8_t* row, int u, typename D::Raw& r) {
    D::load(row, u, r);
}

template <int NS>
__attribute__((noinline)) void read_x(const Q81* x, int xb, int u, int t, int T, uint32_t a[][8], float d[][NS]) {
// ACTIVATIONS
}

static void check(bool ok) { if (!ok) std::exit(1); }
struct Audit {
    int units = 0, bytes = 0, misses = 0, vectors = 0, off16 = 0;
    void compare(const void* got, const void* ref, int size, int offset) {
        bytes += size;
        misses += std::memcmp(got, ref, size) != 0;
        // Count original uint4 addresses only for a 16-byte aligned base.
        if (offset == 0 && size == 16) {
            ++vectors;
            off16 += uintptr_t(ref) % 16 != 0;
        }
    }
};

template <class D>
void test(const char* name, int n, int tp) {
    constexpr int id = D::ID, ns = D::NS;
    constexpr int stride = id == 8 ? 272 : id == 12 ? 144 : id == 13 ? 176 : 136;
    static_assert(D::SB == stride && ns == (id == 12 || id == 13 ? 2 : 1));
    std::mt19937 gen(0x906u + 65536 * id + n + tp);
    const int units = n / 32;
    Audit w, x;
    for (int offset = 0; offset < 16; ++offset) {
        std::vector<uint8_t> data(offset + n / 256 * stride);
        for (auto& b : data) b = uint8_t(gen());
        const auto* row = data.data() + offset;
        check(uintptr_t(row) % 16 == offset);
        for (int u = 0; u < units; ++u) {
            typename D::Raw r{};
            read_w<D>(row, u, r);
            ++w.units;
            if constexpr (id == 8) {
                const auto* block = row + 34 * u;
                check(r.h <= 65535);
                w.compare(&r.h, block, 2, offset);
                w.compare(&r.a, block + 2, 16, offset);
                w.compare(&r.b, block + 18, 16, offset);
            } else {
                const auto* block = row + stride * (u / 8);
                w.compare(&r.h, block, id == 23 ? 8 : 16, offset);
                // The last 128 bytes are eight consecutive low-bit slices.
                w.compare(&r.a, block + stride - 128 + (u % 8) * 16, 16, offset);
                if constexpr (id == 13) w.compare(&r.b, block + 16 * (1 + u % 2), 16, offset);
            }
        }
    }
    for (int T = tp == 4 ? 3 : tp; T <= tp; ++T) {
        for (int offset = 0; offset < 16; offset += 4) {
            // Advance by whole records so all Q81 objects really exist.
            std::vector<Q81> data(T * units + offset / 4);
            for (auto& b : data) {
                b.ds = gen();
                for (auto& word : b.q) word = gen();
            }
            const auto* first = data.data() + offset / 4;
            check(uintptr_t(first) % 16 == offset);
            for (int u = 0; u < units; ++u) for (int t = 0; t < tp; ++t) {
                uint32_t a[4][8]{};
                float d[4][ns]{};
                read_x<ns>(first, units, u, t, T, a, d);
                ++x.units;
                const auto* col = first + (t == T ? T - 1 : t) * units;
                for (int i = 0; i < 2; ++i) {
                    const Q81& b = col[ns == 1 ? u : 2 * (u / 2) + i];
                    const int half = ns == 1 ? i : u % 2;
                    x.compare(a[t] + 4 * i, b.q + 4 * half, 16, offset);
                    if (i < ns) {
                        const uint16_t scale = uint16_t(d[t][i]);
                        x.compare(&scale, &b.ds, 2, offset);
                    }
                }
            }
        }
    }
    check(w.misses == 0 && x.misses == 0);
    std::printf("%s,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d\n", name, n, tp, w.units, x.units,
                w.bytes + x.bytes, w.misses + x.misses, w.off16, w.vectors, x.off16, x.vectors);
}

int main(int argc, char** argv) {
    uint32_t one = 1;
    check(*reinterpret_cast<unsigned char*>(&one) == 1);
    // Negative controls run only in separate UBSan processes. No control
    // value is ever used as a byte oracle.
    if (argc == 2) {
        alignas(16) uint8_t w[272]{};
        alignas(16) Q81 x[2]{};
        uint32_t a[1][8]{};
        float d1[1][1]{}, d2[1][2]{};
        Q80::Raw q{};
        Iq4xs::Raw i{};
        switch (*argv[1]) {
            case '8': read_w<Q80>(w, 0, q); break;
            case 'i': read_w<Iq4xs>(w, 0, i); break;
            case '1': read_x<1>(x, 2, 0, 0, 1, a, d1); break;
            case '2': read_x<2>(x, 2, 0, 0, 1, a, d2); break;
            default: return 1;
        }
        volatile uint32_t sink = q.a.x + i.a.x + a[0][0] + a[0][4];
        return sink != 0;
    }
    std::puts("format,n_in,tp,weight_units,activation_units,bytes_checked,mismatches,"
              "weight_off16,weight_vecs,activation_off16,activation_vecs");
    for (int n : {2048, 4096}) for (int tp : {1, 2, 4}) {
        test<Q80>("Q8_0", n, tp);
        test<Kq<false>>("Q4_K", n, tp);
        test<Kq<true>>("Q5_K", n, tp);
        test<Iq4xs>("IQ4_XS", n, tp);
    }
}
"""


def host_source(source):
    text = source[DENSE].decode()
    weights = q.between(text, "__device__ __forceinline__ float h2f", "__device__ __forceinline__ int dot4")
    activations = q.between(text, "        const Q81* q = x +", "        if constexpr (D::KM)")
    return HOST.replace("// LOADERS", weights).replace("// ACTIVATIONS", activations).encode()


def controls(work, clang, base):
    cmd = [clang, "-std=c++17", "-O1", "-fsanitize=alignment", "-fno-sanitize-recover=all",
           "-x", "c++", "-", "-o", "control"]
    q.run(work, cmd, data=host_source(base), stage="UBSan control compilation")
    env = dict(PATH=os.environ["PATH"], LC_ALL="C", TMPDIR=str(work), UBSAN_OPTIONS="symbolize=0")
    for mode, name in (("8", "Q8_0"), ("i", "IQ4_XS"), ("1", "Q8_1 NS=1"), ("2", "Q8_1 NS=2")):
        result = subprocess.run(["./control", mode], cwd=work, env=env, capture_output=True)
        hit = (result.returncode != 0 and b"load of misaligned address" in result.stderr
               and b"requires 16 byte alignment" in result.stderr)
        require(hit or (mode in "12" and result.returncode == 0 and not result.stderr),
                "unexpected UBSan control result for " + name)
        print("UBSan control", name, "misaligned load" if hit else "no diagnostic", file=sys.stderr)


def host(work, clang, base, fixed, sanitize, together):
    flags = ["-O2"]
    if sanitize:
        controls(work, clang, base)
        flags = ["-O1", "-fsanitize=address,undefined,alignment", "-fno-sanitize-recover=all",
                 "-fno-omit-frame-pointer"]
    cmd = [clang, "-std=c++17", *flags, "-x", "c++", "-", "-o", "check"]
    q.run(work, cmd, data=host_source(fixed), stage="host compilation")
    result = q.run(work, ["./check"], stage="byte comparison")
    rows = list(csv.DictReader(io.StringIO(result.decode())))
    expected = [(kind, n, tp) for n in (2048, 4096) for tp in (1, 2, 4) for kind in FORMATS]
    require([(r["format"], int(r["n_in"]), int(r["tp"])) for r in rows] == expected, "coverage")
    if together is not None:
        wave(work, clang, flags, base, together)
    return rows


def wave(work, clang, flags, base, together):
    # Keep the existing emulator's packed stand-ins for the control only.
    q.adapt(work, base, "base")
    q.adapt(work, together, "trial")
    types = b"""namespace trial {
using uint4 = unsigned __attribute__((ext_vector_type(4)));
using uint2 = unsigned __attribute__((ext_vector_type(2)));
}
"""
    code = types + (q.TOOLS / "qwen4_narrow_check.cpp").read_bytes()
    cmd = [clang, "-std=c++17", *flags, "-fno-fast-math", "-ffp-contract=off",
           "-fno-strict-aliasing", "-I.", "-x", "c++", "-", "-o", "wave"]
    q.run(work, cmd, data=code, stage="combined wave compilation")
    q.run(work, ["./wave", "default"], stage="default wave comparison")
    for mode, value in (("depth", "0"), ("both", "1")):
        q.run(work, ["./wave", mode], switches={"DEPTH": "1", "ROWS": value}, stage=mode + " comparison")
    result = q.run(work, ["./wave", "on"], switches={"ROWS": "1"}, stage="combined wave comparison")
    require(result == q.REPORT.read_bytes(), "combined wave counts or outputs changed")


def measure(work, clang, files, params):
    # Reuse the public source builder and metadata parser with our own snapshots.
    import qwen4_isa as isa

    source = isa.source_code(files, *params) + """
static_assert(alignof(uint4) == 16 && alignof(uint2) == 8);
static_assert(sizeof(nd::Q81) == 36 && alignof(nd::Q81) == 4);
"""
    cmd = [clang, "-std=c++17", "-O3", "-x", "hip", "--offload-arch=" + isa.TARGET,
           "--cuda-device-only", "-nogpuinc", "-nogpulib", "-nostdinc", "-include",
           q.TOOLS / "maya_fetch_probe.hpp", "-S", "-", "-o", "-"]
    ir = q.run(work, cmd + ["-emit-llvm"], data=source.encode(), stage="device IR").decode()
    asm = q.run(work, cmd, data=source.encode(), stage="device assembly").decode()
    metrics = isa.measure(asm)

    def alignments(typ):
        return re.findall(r"load " + typ + r", ptr addrspace\(1\) [^,]+, align (\d+)", ir)

    aligns = alignments("<4 x i32>")
    require(aligns and set(aligns) <= {"1", "4", "16"}, "unexpected vector IR")
    body = q.between(asm, ".cfi_startproc", ".Lfunc_end0:")
    loads = re.findall(r"^\s*(?:global|flat|buffer)_load_(\w+)", body, re.M)
    require("dwordx4" in loads and "memcpy" not in asm, "unexpected device lowering")
    stats = {f"ir_v4_align{a}": aligns.count(a) for a in ("1", "4", "16")}
    # The other formats use a full uint4 for the header, already included above.
    header = {"Q80": "i16", "Iq4xs": "<2 x i32>"}.get(params[0])
    small = set(alignments(header)) if header else {""}
    require(len(small) == 1, "unexpected small header alignment")
    x2, x4 = loads.count("dwordx2"), loads.count("dwordx4")
    stats.update(small_header_align=small.pop(), load_x4=x4, load_x2=x2,
                 other_vmem_loads=len(loads) - x2 - x4, dot4=metrics["v_dot4_i32_i8"])
    for name in ("code_bytes", "vgpr_count", "sgpr_count", "vgpr_spill_count",
                 "sgpr_spill_count", "private_segment_fixed_size"):
        stats[name] = metrics[name]
    return body, stats


def probe(work, clang, base, fixed, rows):
    version = q.run(work, [clang, "--version"], stage="Clang version").decode()
    match = re.search(r"clang version (\d+\.\d+\.\d+)", version)
    require(match, "expected Clang")
    for row in rows:
        kind, tp = row["format"], int(row["tp"])
        wk = int(row["n_in"]) // 2048
        pr, lb = (8, 1) if kind == "Q5_K" and tp > 1 else (4, 2)
        dp = 4 if kind in ("Q4_K", "Q5_K") else 2
        params = (FORMATS[kind], tp, wk, pr, dp, lb)
        before, a = measure(work, clang, base, params)
        after, b = measure(work, clang, fixed, params)
        row.update(clang=match[1], same_asm=int(before == after))
        for key in a:
            row["base_" + key] = a[key]
            row["copy_" + key] = b[key]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clang", default=str(LLVM) if LLVM.is_file() else "clang++",
                        help="Clang++ executable for CPU and optional AMDGPU compilation")
    parser.add_argument("--sanitize", action="store_true", help="run UBSan controls and ASan/UBSan regressions")
    parser.add_argument("--compose", action="store_true", help="also check both patch orders and the wave emulator")
    parser.add_argument("--probe", action="store_true", help="also compare gfx906 LLVM IR and assembly metrics")
    parser.add_argument("--csv", action="store_true", help="regenerate the full CSV on stdout (includes --probe)")
    args = parser.parse_args()
    temporary = Path(tempfile.gettempdir()).resolve()
    require(temporary != q.ROOT and q.ROOT not in temporary.parents, "use a temporary directory outside the repo")
    with tempfile.TemporaryDirectory(dir=temporary) as tmp:
        work = Path(tmp)
        base, fixed, together = snapshots(work, args.compose)
        rows = host(work, args.clang, base, fixed, args.sanitize, together)
        if args.probe or args.csv:
            probe(work, args.clang, base, fixed, rows)

    if args.csv:
        writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        return
    with REPORT.open(newline="") as stream:
        expected = list(csv.DictReader(stream))
    require(len(rows) == len(expected), "reference row count")
    for row, ref in zip(rows, expected):
        case = f"{row['format']} n_in={row['n_in']} tp={row['tp']}"
        for field, value in row.items():
            require(str(value) == ref.get(field), f"{case} reference mismatch in {field}")
    checked = sum(int(row["bytes_checked"]) for row in rows)
    print(f"PASS  pinned source, alignment round trip, {checked:,} bytes in {len(rows)} cases")
    if args.compose:
        print("PASS  both patch orders, restoration, wave comparisons with all rows/depth combinations")
    if args.probe:
        same = sum(row["same_asm"] for row in rows)
        print(f"PASS  gfx906 reference metrics, {same}/{len(rows)} identical assembly bodies")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, ImportError) as exc:
        print("FAIL  " + (str(exc) if isinstance(exc, ValueError) else "local file or tool unavailable"),
              file=sys.stderr)
        sys.exit(1)
