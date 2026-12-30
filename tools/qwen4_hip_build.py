#!/usr/bin/env python3
"""Offline HIP host + device builds for Strata 0066. Never launches a kernel."""
import argparse
import csv
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess as sp
import sys
import tempfile

sys.dont_write_bytecode = True
import maya_hip_build as hip
import qwen4_offline as q
from qwen4_offline import require

PIN = "53f58154dc32c889d34be7ccd2a0985fc4fa97c7"
INCLUDE = Path("engine/include/strata")
COMPAT = INCLUDE / "platform/hip_compat"
FUSED = INCLUDE / "kernels/fused_gr.hpp"
WINDOW = INCLUDE / "kernels/window_limits.hpp"
SHIM = COMPAT / "strata_hip.h"
UPSTREAM = {
    FUSED: "caae71f3a5df0b3b6b6fdd8ac7e2cd0dc4ac2701",
    WINDOW: "8826446079aff457c57faff894a1da62e8201e89",
    SHIM: "ee9b2259925ef7ef050f3e4c825934734fd3c94e",
    COMPAT / "cuda_runtime.h": "4cd2d3c6a5ec9cd2e62e432ab94d4e00dc0c2160",
    COMPAT / "cuda_fp16.h": "4cd2d3c6a5ec9cd2e62e432ab94d4e00dc0c2160",
}
PUBLIC = INCLUDE / "kernels/gfx906_narrow.hpp"
SOURCE = q.CUDA / "gfx906_narrow.cu"
ALIGN = q.TOOLS / "qwen4_alignment.patch"
REPORT = q.ROOT / "docs/data/qwen4-hip.csv"
TARGET = "hipv4-amdgcn-amd-amdhsa--gfx906"
FIELDS = ("vgpr_count", "sgpr_count", "vgpr_spill_count", "sgpr_spill_count",
          "private_segment_fixed_size", "group_segment_fixed_size")


def blob(path):
    data = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def apply_part(work, number, path):
    patch, = q.SERIES.glob(number + "-*.patch")
    q.run(work, ["git", "apply", "--no-index", "--include=" + str(path), "-"],
          data=patch.read_bytes(), stage="restore " + number)


def restore(work):
    q.restore(work)
    for n in ("0065", "0066"):
        apply_part(work, n, PUBLIC)
    require(blob(work / PUBLIC) == "9e3f9f661aec522097b8e15149bb298957cd05b6", "public header")


def project_headers(work, src, env):
    """Read only the base Strata headers, patch only their temporary copies."""
    for path, digest in UPSTREAM.items():
        dest = work / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        if (src / ".git").exists():
            cmd = ["git", "-C", src, "cat-file", "blob", f"{PIN}:{path}"]
            dest.write_bytes(sp.check_output(cmd, env=env))
        else:
            require((src / path).is_file(), f"missing {path} at {PIN}")
            shutil.copyfile(src / path, dest)
        require(blob(dest) == digest, f"wrong header {path}, expected Strata {PIN}")
    for number, path in (("0001", SHIM), ("0024", FUSED), ("0025", FUSED)):
        apply_part(work, number, path)
    require(blob(work / FUSED) == "849f12577bb977753975965fced9db6a2cebd94c" and
            blob(work / SHIM) == "2b7fd066b19b0bc2babcd5b7a6a4331a508d3e75",
            "patched Strata header mismatch")


def shape(symbol):
    if symbol.startswith("_ZN3nhc11read_kernel"):
        return ("HC", int(re.search(r"Li(\d+)E", symbol)[1]), 0, 0, 0, 0)
    kinds = {"3Q80": "Q8_0", "2KqILb0EE": "Q4_K", "2KqILb1EE": "Q5_K", "5Iq4xs": "IQ4_XS"}
    kind, = [v for k, v in kinds.items() if "kernelINS_" + k + "E" in symbol]
    tp, wk, pr, dp, lb = map(int, re.findall(r"Li(\d+)E", symbol))
    return kind, tp, wk, pr, dp, lb


def host_refs(tool, obj, patched, extra_hc=False):
    symbols = tool("llvm-nm", "-S", obj)
    for name in ("gfx906_narrow_init", "gfx906_narrow_mmvq", "gfx906_narrow_hc_read"):
        require(any(" T " in line and name in line for line in symbols.splitlines()), "missing " + name)
    for name in ("hipLaunchKernel", "__hipRegisterFunction", "getenv", "hipMalloc", "hipMemset",
                 "hipGetLastError", "hipGetErrorString"):
        require(" U " + name + "\n" in symbols, "missing HIP import " + name)
    data = obj.read_bytes()
    for flag in ("DENSE", "HC", "TYPES", "ROWS", "DEPTH"):
        require(((q.FLAG + flag).encode() + b"\0" in data) == (patched or flag not in ("ROWS", "DEPTH")),
                "host switch " + flag)
    # A registered template can have no launch site. Exclude the module
    # constructor's registrations. Follow only HIP wrappers called by .text.
    start, size = re.search(r"^(\w+) (\w+) t __hip_module_ctor$", symbols, re.M).groups()
    start, size = int(start, 16), int(size, 16)
    sections = dict(re.findall(r"^RELOCATION RECORDS FOR \[([^\]]+)\]:\n(.*?)(?:\n\n|\Z)",
                               tool("llvm-objdump", "-r", obj), re.M | re.S))
    reloc = sections[".text"]
    entry = r"_ZN(?:2nd6kernel|3nhc11read_kernel)\w+"
    registered, launched = set(), set()
    for offset, target in re.findall(r"^([0-9a-f]+)\s+\S+\s+(_ZN\w+)", reloc, re.M):
        if start <= int(offset, 16) < start + size:
            if re.fullmatch(entry, target):
                registered.add(target)
        elif re.fullmatch(entry, target):
            launched.add(target)
        elif "__device_stub__" in target:
            # Clang can outline the HIP launch, notably for the complete HC reader.
            wrapper = sections[".text." + target]
            require("hipLaunchKernel" in wrapper, "missing HIP launch in " + target)
            name, = re.findall(entry, wrapper)
            launched.add(name)
    require(len(registered) == reloc.count("__hipRegisterFunction") == (53 if patched else 33) + int(extra_hc),
            "unexpected registrations")
    require(launched <= registered and len(launched) == (39 if patched else 27) + int(extra_hc), "host launch references")
    return registered, launched


def inspect(tool, obj, label, patched, extra_hc=False):
    require("elf64-x86-64" in tool("llvm-readobj", "-h", obj), "host ELF")
    registered, launched = host_refs(tool, obj, patched, extra_hc)
    fat, co = obj.with_suffix(".fat"), obj.with_suffix(".co")
    tool("llvm-objcopy", "--dump-section", ".hip_fatbin=" + str(fat), obj, os.devnull)
    tool("clang-offload-bundler", "--type=o", "--unbundle", "--targets=" + TARGET,
         "--input=" + str(fat), "--output=" + str(co))
    require(not tool("llvm-nm", "-u", co).strip(), "unresolved device symbols")
    notes = tool("llvm-readobj", "--file-header", "--notes", co)
    for marker in ("AMDGPU_HSA", "AMDGCN_GFX906", "SharedObject", "amdhsa.kernels:"):
        require(marker in notes, "missing " + marker)
    meta = {}
    for chunk in notes.split("  - .args:")[1:]:
        fields = dict(re.findall(r"^    \.(\w+):\s+(\S+)", chunk, re.M))
        require(fields["wavefront_size"] == "64" and fields["max_flat_workgroup_size"] == "256", "kernel shape")
        meta[fields["name"]] = fields
    require(set(meta) == registered, "host and device name mismatch")
    text = tool("llvm-readelf", "-WS", co)
    addr, offset, length = re.search(r"\] \.text\s+PROGBITS\s+(\w+) (\w+) (\w+)", text).groups()
    addr, offset, length = (int(x, 16) for x in (addr, offset, length))
    code = co.read_bytes()[offset:offset+length]
    sizes = {n: (int(loc, 16)-addr, int(size, 16)) for loc, size, n in re.findall(
        r"^(\w+) (\w+) T (\w+)$", tool("llvm-nm", "-S", co), re.M)}
    require(set(sizes) == registered, "device symbols")
    dis = tool("llvm-objdump", "-d", "--no-show-raw-insn", co)
    parts = re.split(r"^[0-9a-f]+ <(\w+)>:\n", dis, flags=re.M)
    asm = dict(zip(parts[1::2], parts[2::2]))
    for name in sorted(registered, key=shape):
        fmt, tp, wk, pr, dp, lb = shape(name)
        start, n = sizes[name]
        require(0 <= start < start+n <= length, "symbol extent")
        body = asm[name]
        dots = len(re.findall(r"^\s*v_dot4_i32_i8\b", body, re.M))
        require(dots == tp * (8*pr + (8 if fmt in ("Q4_K", "Q5_K") else 0)), "dot count")
        yield dict(build=label, format=fmt, tp=tp, wk=wk, pr=pr, dp=dp, lb=lb,
                   host_ref=int(name in launched), code_bytes=n, dot4=dots,
                   waits=len(re.findall(r"^\s*s_waitcnt\b", body, re.M)),
                   loads16=len(re.findall(r"^\s*(?:global|flat)_load_dwordx4\b", body, re.M)),
                   vm_waits=len(re.findall(r"^\s*s_waitcnt.*vmcnt", body, re.M)),
                   **{key: int(meta[name][key]) for key in FIELDS},
                   sha256=hashlib.sha256(code[start:start+n]).hexdigest())


def dispatch_check(work, cc, base, trial, results):
    """Run only the existing CPU launch recorder, separately from the HIP builds."""
    q.adapt(work, base, "base")
    q.adapt(work, trial, "trial")
    check = (q.TOOLS / "qwen4_narrow_check.cpp").read_text()
    source = check[:check.index("// Exact integer reference")] + r"""
int main(int argc, char** argv) {
    check(argc == 2);
    schedules(argv[1]);
    for (bool candidate : {false, true})
        check(!dispatch(candidate, 14, 4096, 248320, 1).run);
    for (bool candidate : {false, true}) for (int type : formats)
        for (int k : {2048, 4096}) for (int n : {1024, 1032}) for (int t = 1; t <= 4; ++t) {
            const Plan p = dispatch(candidate, type, k, n, t);
            if (p.run) std::printf("%d %d %d %d %d %d %d\n", int(candidate), type, p.tp, p.wk, p.pr, p.dp, p.lb);
        }
}
"""
    q.run(work, [cc, "-std=c++17", "-O0", "-I.", "-x", "c++", "-", "-o", "selection"],
          data=source.encode(), stage="CPU launch recorder compilation")
    selected = {}
    formats = {8: "Q8_0", 12: "Q4_K", 13: "Q5_K", 23: "IQ4_XS"}
    for mode, flags in (("default", {}), ("on", {"ROWS": "1"}), ("depth", {"DEPTH": "1"}),
                        ("both", {"ROWS": "1", "DEPTH": "1"}), ("disabled", {"DENSE": "0"}),
                        ("filter", {"ROWS": "1", "TYPES": "12,23"}),
                        ("off", {"ROWS": "01", "DEPTH": "01"})):
        records = q.run(work, ["./selection", mode], switches=flags, stage="CPU dispatch " + mode)
        for line in records.splitlines():
            candidate, kind, *params = map(int, line.split())
            selected.setdefault((candidate, formats[kind], *params), set()).add(mode)
    for label, rows in results.items():
        candidate = int(label in ("rows_depth", "combined"))
        seen = set()
        for row in rows:
            if row["format"] == "HC":
                row["dense_modes"] = ""
                continue
            key = (candidate, *(row[k] for k in ("format", "tp", "wk", "pr", "dp", "lb")))
            if row["host_ref"]:
                seen.add(key)
            modes = selected.get(key, set())
            require(("off" in modes) == ("default" in modes), "malformed flag")
            row["dense_modes"] = "+".join("rows" if mode == "on" else mode
                                           for mode in ("default", "on", "depth", "both") if mode in modes)
        require(seen == {key for key in selected if key[0] == candidate}, "dispatch vs HIP references")
    print("PASS  CPU launch selection matches HIP host references", file=sys.stderr)


def builds(work, root, env, cc):
    def tool(name, *args):
        return sp.check_output([cc.with_name(name), *args], env=env, cwd=work, text=True)

    def invoke(*args):
        sp.run([cc, *flags, *args], cwd=work, env=env, check=True)

    def patch(path, reverse=False):
        args = ["git", "apply", "--no-index", "--whitespace=error"]
        q.run(work, args + (["-R"] if reverse else []) + ["-"], data=path.read_bytes(), stage=path.name)

    base = q.snapshot(work)
    flags = ["--target=x86_64-linux-gnu", f"--sysroot={root}", "-std=c++17", "-O3", "-DNDEBUG",
             "-fdebug-compilation-dir=.", "-fno-ident", "-nostdinc++",
             "-I" + str(root / "clang-hip"), "-I" + str(COMPAT), "-Iengine/include", "-I" + str(q.CUDA)]
    for path in ("c++/12", "x86_64-linux-gnu/c++/12", "c++/12/backward", "x86_64-linux-gnu", ""):
        flags.extend(["-isystem", str(root / "usr/include" / path)])
    # Clang links a real HSA shared object with LLD and embeds it in the Linux host ELF.
    flags += ["-x", "hip", "--offload-arch=gfx906", f"--hip-device-lib-path={root / hip.DEVICE}",
              f"--hip-path={root / 'opt/rocm-7.2.4'}", "--hip-version=7.2.53211",
              "--no-offload-new-driver", "-Xoffload-linker", "--threads=1"]
    invoke("-c", SOURCE, "-o", "disabled.o")
    off = tool("llvm-objdump", "-d", "--no-show-raw-insn", "disabled.o")
    require("gfx906_narrow_mmvq" in off and "gfx906_narrow_hc_read" in off and
            off.count("xorl\t%eax, %eax") == 2 and ".hip_fatbin" not in tool("llvm-readelf", "-WS", "disabled.o"),
            "unexpected backend-disabled code")
    # The forced compatibility header alone also defines the guard. The
    # disabled control must omit both the command-line define and the header.
    force = ["-include", str(COMPAT / "cuda_runtime.h")]
    for phase in ("--offload-host-only", "--offload-device-only"):
        macros = sp.check_output([cc, *flags, *force, phase, "-E", "-dM", SOURCE], cwd=work,
                                 env=env, text=True, stderr=sp.PIPE).splitlines()
        require("#define STRATA_HIP_GFX906 1" in macros and "#define __HIPCC__ 1" in macros,
                "forced Strata HIP header " + phase)
        require(("#define __gfx906__ 1" in macros) == (phase == "--offload-device-only"), "HIP phase")
    print("PASS  disabled 0066 returns false, forced header sets the guard on host and device", file=sys.stderr)
    # CMake gfx906 backend with the 0050 q4_lite default window.
    flags += ["-DSTRATA_HIP_GFX906=1", "-D__HIP_PLATFORM_AMD__=1", "-DSTRATA_VERIFY_MAX_T=64", *force]
    plan = sp.run([cc, *flags, "-###", "-c", SOURCE], cwd=work, env=env,
                  stderr=sp.PIPE, text=True, check=True).stderr
    for bitcode in ("ockl.bc", "ocml.bc", "oclc_isa_version_906.bc", "oclc_wavefrontsize64_on.bc"):
        require(str(root / hip.DEVICE / bitcode) in plan, "missing " + bitcode)
    print("PASS  verified gfx906 wave64 bitcode selection", file=sys.stderr)
    results = {}
    for label, change, reverse in (("0066", None, False), ("alignment", ALIGN, False),
                                   ("combined", q.PATCH, False), ("rows_depth", ALIGN, True)):
        if change:
            patch(change, reverse)
        obj = work / (label + ".o")
        invoke("-MD", "-MF", "includes.d", "-c", SOURCE, "-o", obj)
        deps = (work / "includes.d").read_text()
        expected = [SOURCE, PUBLIC, *UPSTREAM, "gfx906_narrow_dense.cuh", "gfx906_narrow_hc.cuh",
                    "hip/hip_runtime.h", "hip/hip_fp16.h"]
        for path in expected:
            require(str(path) in deps, "missing dependency " + str(path))
        rows = list(inspect(tool, obj, label, label in ("rows_depth", "combined")))
        results[label] = rows
        print(f"PASS  {label}: {len(rows)} registered, {sum(r['host_ref'] for r in rows)} host-referenced",
              file=sys.stderr)
    trial = q.snapshot(work)
    patch(q.PATCH, True)
    require(q.snapshot(work) == base, "source restoration")
    for left, right in (("0066", "rows_depth"), ("alignment", "combined")):
        for row in results[left]:
            require(dict(row, build=right) in results[right], "changed baseline kernel")
    for left, right in (("0066", "alignment"), ("rows_depth", "combined")):
        for before, after in zip(results[left], results[right]):
            for key in ("format", "tp", "wk", "pr", "dp", "lb", "host_ref", "dot4", "loads16", *FIELDS):
                require(before[key] == after[key], "alignment changed " + key)
    dispatch_check(work, cc, base, trial, results)
    return [dict(scope="full", **r) for rows in results.values() for r in rows]


def check_table(rows):
    expected = {"0066": (33, 27), "alignment": (33, 27), "rows_depth": (53, 39), "combined": (53, 39)}
    by_build = {name: {} for name in expected}
    for r in rows:
        require(r["scope"] == "full" and r["build"] in by_build, "partial build")
        require(re.fullmatch(r"[a-f0-9]{64}", r["sha256"]) and r["host_ref"] in ("0", "1"), "kernel record")
        kernels = by_build[r["build"]]
        key = tuple(r[k] for k in ("format", "tp", "wk", "pr", "dp", "lb"))
        require(key not in kernels and key[0] != "Q6_K", "unexpected specialization")
        kernels[key] = r
    for name, group in by_build.items():
        require((len(group), sum(int(r["host_ref"]) for r in group.values())) == expected[name],
                "registration or launch count")
    for a, b, count in (("0066", "alignment", 6), ("rows_depth", "combined", 8)):
        require(by_build[a].keys() == by_build[b].keys(), "different alignment layouts")
        changed = [key[0] for key, r in by_build[a].items() if r["sha256"] != by_build[b][key]["sha256"]]
        require(changed == ["IQ4_XS"] * count, "alignment differences")
    for tp, dp, counts in (("4", "4", (128, 2, 12, 160, 16)), ("4", "2", (114, 0, 0, 160, 14)),
                           ("3", "4", (117, 0, 0, 120, 12))):
        r = by_build["rows_depth"]["Q4_K", tp, "2", "4", dp, "2"]
        fields = ("vgpr_count", "vgpr_spill_count", "private_segment_fixed_size", "dot4", "vm_waits")
        require(r["host_ref"] == "1" and tuple(int(r[k]) for k in fields) == counts, "Q4_K resources")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, help="directory with the nine verified local inputs")
    parser.add_argument("--clang", default="clang++", help="LLVM 23.1.8 clang++ with AMDGPU support")
    parser.add_argument("--strata", type=Path,
                        help="local pinned Strata Git repository or extracted source root")
    parser.add_argument("--csv", action="store_true", help="write the measured table to stdout")
    opt = parser.parse_args()
    if not any((opt.inputs, opt.strata, opt.csv)):
        with REPORT.open() as f:
            check_table(list(csv.DictReader(f)))
        print("PASS  full HIP table, 172 Strata kernel registrations across four builds")
        return
    require(opt.inputs and opt.strata and opt.inputs.is_dir(), "supply --strata and --inputs")
    opt.strata = opt.strata.resolve()
    require(opt.strata.is_dir(), "missing local Strata source at " + PIN)
    cc = Path(shutil.which(opt.clang) or opt.clang).absolute()
    parent = Path(tempfile.gettempdir()).resolve()
    require(parent != q.ROOT and q.ROOT not in parent.parents, "set TMPDIR outside checkout")
    with tempfile.TemporaryDirectory(dir=parent) as name:
        tmp = Path(name)
        env = dict(PATH=str(cc.parent) + os.pathsep + os.environ["PATH"], LC_ALL="C", HOME=name, TMPDIR=name,
                   XDG_CACHE_HOME=str(tmp/"cache"), GIT_NO_LAZY_FETCH="1", GIT_ALLOW_PROTOCOL="",
                   GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1", GIT_OPTIONAL_LOCKS="0")
        version = sp.check_output([cc, "--version"], env=env, text=True).splitlines()[0]
        require("clang version 23.1.8" in version, "expected Clang 23.1.8")
        linker = sp.check_output(["ld.lld", "--version"], env=env, text=True).splitlines()[0]
        require("LLD 23.1.8" in linker, "expected LLD 23.1.8")
        work = tmp / "project"
        work.mkdir()
        restore(work)
        project_headers(work, opt.strata, env)
        root = hip.headers(tmp, opt.inputs.resolve(), env)
        print(f"PASS  pinned Strata headers, cached input digests, {version}, {linker}", file=sys.stderr)
        rows = builds(work, root, env, cc)
    if opt.csv:
        writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    else:
        with REPORT.open() as f:
            expected = list(csv.DictReader(f))
        require([{k: str(v) for k, v in r.items()} for r in rows] == expected, "reference kernel differences")
        print(f"PASS  full build matches all {len(rows)} kernel records and host references")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, sp.CalledProcessError) as exc:
        print("FAIL  " + (str(exc) if isinstance(exc, ValueError) else "check local source and toolchain"),
              file=sys.stderr)
        sys.exit(1)
