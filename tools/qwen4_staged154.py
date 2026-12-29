#!/usr/bin/env python3
"""Offline check of the opt-in gfx906 staged expert launch bound (#154).

Use --strata with the local v0.2.31 Git repository. --inputs adds Linux verifier
and gfx906 HIP builds using only the nine locally cached files. Never runs HIP.
For an isolated build on 0067, apply qwen4_staged154.patch and set
STRATA_GFX906_STAGED154=1 STRATA_EXP_MODE=8 before graph capture. Unset the
first variable and restart for control, or reverse the patch and rebuild.
"""

import argparse
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess as sp
import sys
import tempfile
from unittest.mock import patch as scoped

sys.dont_write_bytecode = True
import maya_hip_build as hip
import qwen4_head as head
import qwen4_hip_build as h
from qwen4_offline import CUDA, ROOT, between, require, run

PATCH = Path(__file__).with_suffix(".patch")
HARNESS = PATCH.with_suffix(".cpp")
FLAG = "STRATA_GFX906_STAGED154"
VERIFY = head.VERIFY
HEADER = h.INCLUDE / "core/verify.hpp"
SINK = h.INCLUDE / "core/expert_source.hpp"
API = h.INCLUDE / "kernels/iq_kernels.hpp"
POOL = head.CORE / "expert_source.cpp"
IQ = CUDA / "iq_kernels.cu"
PLAN = CUDA / "verify_kernels.cu"
TRIAL = "38915f074503f46a13acb6ec72c5d357d24d54d6"
# Extend the head helper's pinned file list in this process only. The helper
# reads Git objects and applies the public series in scratch without an index.
EXTRA = {
    h.INCLUDE / "kernels/verify_kernels.hpp": "9afef07baff5286a04952fddfe7f9d3285a3d8d2",
    HEADER: "87f03d326a0c2915e11783ab0ef6f48071c68b56",
    SINK: "11b3c64fbd9e2ac45a085e349f42b34754cfa55f",
    API: "b2ebaf3216125ec90be8a061d3c96f6790f242a9",
    POOL: "9acdcb54a2299d7f4fdbedf50d140a0af10c0db0",
    IQ: "38d2d94cf41c0afb0dfbf1289671a5f5a295e6de",
    PLAN: "0caf88d996d0611f22b1f58af0dc556f71db6ba1",
    CUDA / "i8_expert.cuh": "67fe6dce9855e86ce29cdf2e33d97f2598fc6bcd",
    CUDA / "gfx906_expert_w8.cuh": "03eb49c0a45838f3ed73d709e9d4fb2b015b35c2",
    CUDA / "moe_sh9_q4.cuh": "b733e04d4f9e32ad9a283034dc7f58105001042c",
    CUDA / "nib_gu_proto.cuh": "368eeb335bbb0e2d69c7aceac07f63737f4d1434",
    CUDA / "tq_lut_i8.cuh": "ee4fd6099bfb2e13b785b7a26a070241bafa066a",
    CUDA / "i8h_volta.cuh": "196087b5036d5cdaa099ee91b520e893eb3a9734",
}


def environment(tmp, cc):
    return dict(PATH=str(cc.parent) + os.pathsep + os.environ["PATH"], LC_ALL="C", HOME=str(tmp),
                TMPDIR=str(tmp), XDG_CACHE_HOME=str(tmp / "cache"), GIT_CONFIG_GLOBAL=os.devnull,
                GIT_CONFIG_NOSYSTEM="1", GIT_NO_LAZY_FETCH="1", GIT_ALLOW_PROTOCOL="",
                GIT_NO_REPLACE_OBJECTS="1", GIT_OPTIONAL_LOCKS="0", GIT_TERMINAL_PROMPT="0",
                GIT_INDEX_FILE=str(tmp / "unused-index"))


def restore(src, work, env):
    with scoped.dict(head.BLOBS, EXTRA):
        head.restore(src, work, env)
    require(h.blob(work / h.WINDOW) == h.UPSTREAM[h.WINDOW], "unexpected window sizes")
    data = PATCH.read_bytes()
    stats = run(work, ["git", "apply", "--no-index", "--numstat", "-"], data=data, stage="patch scope")
    require(re.fullmatch(rb"\d+\t\d+\tengine/src/core/verify.cpp\n", stats), "patch must be verifier-only")

    def apply(reverse=False):
        run(work, ["git", "apply", "--no-index", "--whitespace=error", *(["-R"] if reverse else []), "-"],
            data=data, stage="reverse" if reverse else "apply")
        require(h.blob(work / VERIFY) == (head.BLOBS[VERIFY] if reverse else TRIAL), "verifier digest")

    before = (work / VERIFY).read_text()
    apply()
    after = (work / VERIFY).read_text()
    apply(True)
    require((work / VERIFY).read_text() == before, "verifier round trip")
    print("PASS  pinned 0067, verifier-only patch and byte-exact reversal", flush=True)
    return before, after, apply


def builds(tmp, work, env, cc, inputs, apply):
    def tool(name, *args):
        return sp.check_output([cc.with_name(name), *args], env=env, cwd=work, text=True)

    version = tool(cc.name, "--version").splitlines()[0]
    linker = sp.check_output(["ld.lld", "--version"], env=env, text=True)
    require("clang version 23.1.8" in version and "LLD 23.1.8" in linker, "expected LLVM and LLD 23.1.8")
    root = hip.headers(tmp, inputs, env)
    device, host = head.flags(root)
    flags = ["-Wno-unused-value", "-Wno-deprecated-declarations"]
    print(f"PASS  cached input hashes, {version}", flush=True)

    def compile_obj(src, options, obj, deps):
        dep = obj.with_suffix(".d")
        sp.run([cc, *options, *flags, "-MD", "-MF", dep, "-c", src, "-o", obj], check=True, env=env, cwd=work)
        paths = dep.read_text()
        for p in (src, API, h.SHIM, h.WINDOW, "hip/hip_runtime.h", *deps):
            require(str(p) in paths, f"missing dependency {p}")
        require("elf64-x86-64" in tool("llvm-readobj", "-h", obj), "Linux host ELF")
        return tool("llvm-nm", obj)

    plan = sp.run([cc, *device, "-###", "-c", IQ], cwd=work, env=env, stderr=sp.PIPE, text=True, check=True).stderr
    for bc in ("ockl.bc", "ocml.bc", "oclc_isa_version_906.bc", "oclc_wavefrontsize64_on.bc"):
        require(str(root / hip.DEVICE / bc) in plan, "missing " + bc)

    def hip_input(phase):
        # Preprocess each side independently. Drop the linker's thread flag for -E.
        options = [opt for opt in device if opt not in ("-Xoffload-linker", "--threads=1")]
        pp = sp.check_output([cc, *options, phase, "-E", IQ], env=env, cwd=work)
        require(b"native_gu_fused_kernel" in pp and b"native_down_lds_kernel" in pp, "missing expert kernels")
        return hashlib.sha256(pp).hexdigest()

    def expert_object(ref):
        # Even the output path feeds Clang's __hip_cuid. Reuse exactly the
        # same arguments for both compiles, including dependency file paths.
        obj, fat, co = [work / ("iq" + ext) for ext in (".o", ".fat", ".co")]
        names = compile_obj(IQ, device, obj, [CUDA / "i8_expert.cuh", CUDA / "gfx906_expert_w8.cuh", "ggml-common.h"])
        require(" T " + ref + "\n" in names and "hipLaunchKernel" in names, "grouped HIP host implementation")
        tool("llvm-objcopy", "--dump-section", ".hip_fatbin=" + str(fat), obj, os.devnull)
        tool("clang-offload-bundler", "--type=o", "--unbundle", "--targets=" + h.TARGET,
             "--input=" + str(fat), "--output=" + str(co))
        require("AMDGCN_GFX906" in tool("llvm-readobj", "-h", co) and not tool("llvm-nm", "-u", co).strip(),
                "unresolved or wrong device")
        gpu = tool("llvm-nm", co)
        for kernel in ("native_gu_fused_kernelILi23ELi256E", "native_down_lds_kernelILi12ELi256E"):
            require(kernel in names and kernel in gpu, "missing host/device specialization " + kernel)
        code = co.read_bytes()
        # The whole-object digest can vary across scratch directories. Print
        # executable bytes separately, but compare the entire ELF below.
        sections = tool("llvm-readelf", "-SW", co)
        (extent,) = re.findall(r"\] \.text\s+PROGBITS\s+\w+\s+(\w+)\s+(\w+)", sections)
        start, size = (int(x, 16) for x in extent)
        require(0 < start < start + size <= len(code), "invalid device text extent")
        print(f"PASS  device .text SHA-256 {hashlib.sha256(code[start:start + size]).hexdigest()}", flush=True)
        for path in (obj, fat, co):
            path.unlink()
        return code

    hashes, refs = [], []
    for trial in (False, True):
        if trial:
            apply()
        label = "trial" if trial else "control"
        obj = work / (label + ".o")
        symbols = compile_obj(VERIFY, host, obj, [HEADER, SINK, head.GEOMETRY, "geometries/q4_lite.hpp"])
        require(((FLAG.encode() + b"\0") in obj.read_bytes()) == trial, label + " activation")
        (ref,) = re.findall(r" U (\w+native_expert_groupedE\w+)", symbols)
        refs.append(ref)
        hashes.append((hip_input("--offload-host-only"), hip_input("--offload-device-only")))
        print(f"PASS  {label} full verify.cpp, gfx906 device input SHA-256 {hashes[-1][1]}", flush=True)
        if trial:
            require(hashes[0] == hashes[1] and refs[0] == refs[1], "HIP input or grouped ABI changed")
        print(f"BUILD {label} full HIP iq_kernels.cu", flush=True)
        code = expert_object(ref)
        print(f"PASS  {label} gfx906 GU23/down12 code object SHA-256 {hashlib.sha256(code).hexdigest()}", flush=True)
        if trial:
            require(code == control, "gfx906 code object differs")
        else:
            control = code
    apply(True)
    print(f"PASS  matching grouped ABI, HIP inputs and all {len(control)} device bytes", flush=True)


def extract(work, before, after):
    """Keep the original plan writer, verifier calls and the HIP Y guards in the CPU check."""
    def read(path):
        return (work / path).read_text()

    def save(name, code):
        (work / (name + ".inc")).write_text(code + "\n")

    iq, pool = read(IQ), read(POOL)
    save("sink", between(read(SINK), "struct GpuPlanSink {", "\n};") + "\n};")
    save("limits", between(read(HEADER), "    static constexpr int64_t kStagingBlobs", "\n") +
         "\n" + between(read(HEADER), "    static constexpr int64_t kPcieGroupRows", "\n"))
    save("slot", between(before, "    const int64_t cap = sink_.cap;", "    const int tb = G == 2 && grp"))
    save("layout", between(iq, "NativeExpertLayout native_expert_layout(int gu_type", "\n}") + "\n}")
    for label, src in (("control", before), ("trial", after)):
        body = between(src, "        auto grouped = [&](const unsigned long long* gp,", "        bool hits_in_combine")
        save(label, body)
    save("hit", between(before, "            grouped(p_ptr, p_start, p_counts, 0, hit_out, true);", "\n"))
    save("miss", between(before, "            grouped(p_ptr2, p_start2,", "\n"))
    save("split", between(before, "    const int G = ((split_", "\n") + "\n" +
         between(before, "    const int tb_[2] = {0,", "\n") + "\n" +
         between(before, "    if (!batch_rec_ && !tree_rec_) groups_[T] = G;", "\n"))
    save("caps", between(before, "        const int64_t cap = (int64_t) n * K, capx =", "\n"))
    save("allocation", between(before, "        const int64_t cap = (int64_t) (T * K);", "        if (!mapped("))
    save("plan", between(pool, "    const int64_t n = n_tok * k;", "        // STRATA_ROUTE_DUMP") +
         between(pool, "        const bool pcie_ok = (d.pcie_num", "        if (fetch_on && fetches > 0 &&") +
         between(pool, "        if (!P.device_hits_only) {\n            P.start2[fetches]", "            std::atomic_thread_fence") +
         "        }\n        return true;\n    }\n    return false;")
    # The skipped adaptive placement code may set dst2 but cannot grow the list.
    require(pool.count("++fetches") == 1 and pool.count("P.counts[2] = fetches;") == 1, "admission changed")
    bound = "const int64_t per = G == 2 ? kStagingBlobs / 2 : kStagingBlobs;"
    require(before.count(bound) == 2 and before.count("set_plan_slot(") == 5, "slot/capture mismatch")
    for src in (before, read(PLAN)):
        writes = re.findall(r"counts\[2\]\s*=(?!=)\s*([^;]+);", src)
        require(writes and set(writes) == {"0"}, "unexpected alternate plan writer")

    def line(s, prefix):
        return between(s, prefix, "\n") + "\n"

    def body(prefix):
        return between(iq, prefix, "\n}") + "\n}\n"

    save("route", line(iq, "constexpr int kExpModeDefault = 7;") + line(iq, "constexpr bool kExpLds16 = true;") +
         line(iq, "constexpr int LDS_RB =") + line(iq, "constexpr int LDS_NT =") +
         body("constexpr bool nib_layout(") + body("inline bool exp_lds16()") + body("int g_exp_mode = -1;") +
         line(iq, "int g_exp_phase = 0;") + line(iq, "int sm75_down_em(int em0, int64_t)"))
    save("grids", line(iq, "const int em0 = exp_mode();") +
         between(iq, "    const bool fused_gu = w64_tc_gu_done", "        const size_t sh =") +
         "        gu = gl;\n    }\n" + line(iq, "const int em0d = sm75_down_em(") +
         between(iq, "    const bool lds_down_ok =", "        const size_t sh =") +
         "        down = gl;\n    }")
    for side, name in (("gu", "native_gu_fused_kernel("), ("down", "native_down_lds_kernel(")):
        kernel = iq[iq.index(name):]
        save(side, between(kernel, "    const int g = blockIdx.y;", "    const int tid = threadIdx.x"))
    save("scratch", line(iq, "const size_t f = (size_t) cap_entries * (size_t) L.n_ff * sizeof(float), fa =") +
         line(iq, "block_q8_1* hq = (block_q8_1*) ((uint8_t*) scratch + 3 * fa);"))
    save("q4s", line(read(h.INCLUDE / "core/q4s_header.hpp"), "inline constexpr int kNativeTypeQ4s ="))
    save("max", line(pool, "constexpr int64_t kMaxWindowEntries ="))
    limits = read(h.INCLUDE / "kernels/verify_kernels.hpp")
    save("width", line(limits, "inline constexpr int kVerifyMaxT =") +
         line(limits, "inline constexpr int kVerifyLongT ="))


def exercise(work, env, cc, before, after, sanitize):
    extract(work, before, after)
    flags = ["-O1", "-fno-strict-aliasing"]
    if sanitize:
        flags.extend(["-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-fno-omit-frame-pointer"])

    # Each invocation rereads the static option, like a new CLI process.
    def check(arg, on="1", mode="8", v1=None):
        opts = {FLAG: on, "STRATA_EXP_MODE": mode, "STRATA_GROUPED_V1": v1}
        settings = {k: v for k, v in opts.items() if v is not None}
        sp.run(["./check", str(arg)], env={**env, **settings}, cwd=work, check=True)

    for width in (8, 12, 16, 32, 64):
        sp.run([cc, "-std=c++20", *flags, f"-DSTRATA_VERIFY_MAX_T={width}", "-I.", "-Iengine/include",
                HARNESS, "-o", "check"], cwd=work, env=env, check=True)
        check("sweep")
    for value in (None, "", "0", "01", "10", "true", "1 ", " 1", "-1"):
        check(32, on=value)
    for mode in (None, "", "0", "7", "08", "8junk", "9"):
        check(32, mode=mode)
    for v1 in ("", "00", "1"):
        check(32, v1=v1)
    check(16, v1="0")
    print("PASS  21 fresh-process settings, both Q4S branches, architecture and geometry guards", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strata", required=True, type=Path, help="local Strata Git repository at the pinned revision")
    parser.add_argument("--inputs", type=Path, help="local cache for optional full HIP compilation")
    parser.add_argument("--clang", default="clang++", help="C++20 compiler, LLVM 23.1.8 for full builds")
    parser.add_argument("--sanitize", action="store_true", help="ASan and UBSan on the CPU recorder")
    opt = parser.parse_args()
    require((opt.strata / ".git").exists(), "expected a local Strata Git repository")
    require(not opt.inputs or opt.inputs.is_dir(), "missing offline inputs")
    parent = Path(tempfile.gettempdir()).resolve()
    for tree in (ROOT, opt.strata):
        require(not parent.is_relative_to(tree.resolve()), "set TMPDIR outside checkouts")
    cc = Path(shutil.which(opt.clang) or opt.clang).absolute()
    with tempfile.TemporaryDirectory(prefix="qwen4-staged154-", dir=parent) as name:
        tmp = Path(name)
        work = tmp / "project"
        work.mkdir()
        env = environment(tmp, cc)
        before, after, apply = restore(opt.strata.resolve(), work, env)
        exercise(work, env, cc, before, after, opt.sanitize)
        if opt.inputs:
            builds(tmp, work, env, cc, opt.inputs.resolve(), apply)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, sp.CalledProcessError) as exc:
        sys.exit(f"FAIL  {exc}")
