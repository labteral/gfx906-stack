#!/usr/bin/env python3
"""Check the standalone Q6_K paired reduction on Strata through 0067.

--strata reads the pinned local Git objects and runs the CPU tests. --probe
adds isolated gfx906 compilations. --inputs adds complete HIP and verifier
builds from the cached toolchain inputs. --csv prints only full-build rows.
No HIP execution. Set STRATA_GFX906_Q6K_PAIR163=1 before graph capture in a
fresh process, with STRATA_GFX906_Q6K_RR unset.
"""

import argparse
import collections
import csv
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
import qwen4_q6 as q6
from qwen4_offline import ROOT, TOOLS, between, replace, require
from qwen4_staged154 import environment

PATCH = Path(__file__).with_suffix(".patch")
REPORT = ROOT / "docs/data/qwen4-pair163.csv"
SCHEDULE = REPORT.with_name("qwen4-pair163-schedule.csv")
FIRST_PATCH = "b0d79b26154e7142b2ec0f9e65d03409cd1be97b24a9c4105762ca2d8776cf56"
FIRST_T3 = "46efe2f00c17361ef8ec30e87ac64d2c85b5b0ad3a04b38fc988bddbe11033f7"
EARLY_PATCH = "95aa4743d83a43a8d93b2cd4fd2343065509ef2c68576fa57a634f6c79542a02"
STRIDE_PATCH = "c5cb6d65f2d3d0095347b48bf8041bfcd566caa8a0f47b4d6740ea18acbb74d8"
FLAG = "STRATA_GFX906_Q6K_PAIR163"
PAIR = "q6k_pair163_kernel"
WIDE = "q6k_wide_kernel"
WIDTHS = range(1, 7)


def report(message):
    print(message, file=sys.stderr, flush=True)


def apply(work, reverse=False):
    # Reuse the three-file scope check, with only the standalone patch.
    with scoped.object(head, "PATCH", PATCH):
        head.patch(work, reverse)


def dispatch(work, env, cc, before, after):
    """Run the pinned dispatch chain twice with the same synthetic calls."""
    rr = "STRATA_GFX906_Q6K_RR"
    wide = "STRATA_GFX906_WIDE_DENSE"
    cfg = {
        "unset": {}, "empty": {FLAG: ""}, "zero": {FLAG: "0"}, "two": {FLAG: "2"},
        "prefix": {FLAG: "01"}, "suffix": {FLAG: "10"}, "space": {FLAG: "1 "},
        "on": {}, "wave": {"STRATA_GFX906_Q6K_WIDE": "0"}, "off": {"STRATA_MMVQ_WAVE": "0"},
        "packed": {"STRATA_Q6_PACKED": "1"}, "narrow": {"STRATA_GFX906_NARROW_TYPES": "14"},
        "wide1": {wide + "_MIN_T": "1"}, "wide3": {wide + "_MIN_T": "3"},
        "nowide": {wide: "0"}, "wide16": {wide + "_MIN_T": "16"},
        "tc": {"STRATA_DENSE_I8_TC": "1", "STRATA_DENSE_I8_TC_MIN_T": "1"},
        **{"rr" + v: {rr: v} for v in ("", "0", "1", "2", "4")},
    }
    for key, switches in cfg.items():
        if key != "unset":
            switches.setdefault(FLAG, "1")
    cases = [("V", 14, 2048, 248320, t, "-") for t in range(1, 65)]
    for t in (*range(1, 10), 16):
        # Same pointer via generic dense, direct Q6, split, host, bitplane
        # and verifier calls. Exercise packing, bypass and mismatched entries.
        cases.extend((role, 14, 2048, 248320, t, reg) for role in "DQSHBV" for reg in "-+KROMXY"
                     if (role, reg) != ("V", "-"))
        cases.extend(("V", kind, 2048, 248320, t, "-") for kind in (8, 12, 13, 23))
        cases.extend(("V", 14, k, n, t, "-") for k, n in (
            (256, 248320), (4096, 248320), (2048, 124160), (2048, 248319), (2048, 2048)))
    cases.extend(("V", 14, 2048, 248320, t, reg) for t in WIDTHS for reg in "ANS")
    cases += [("V", 14, 2048, 248320, 0, "-"), ("V", 14, 2047, 248320, 6, "-")]

    def record(files):
        # Only the six additional launch expressions need a new recorder.
        mm, count = re.subn(
            r"q6k_pair163_kernel<(\d+)><<<blocks, 256, 0, s>>>\(w, x, y, n_in, n_out\);",
            r'note("pair163", \1, 2, blocks, 256);', files[head.MM])
        require(count == (6 if files is after else 0), "paired launch sites")
        return head.record(work, env, cc, mm, files[head.VERIFY], cfg, cases, TOOLS / "qwen4_head_check.cpp")

    a, b = record(before), record(after)
    selected = 0
    for mode, settings in cfg.items():
        require(len(a[mode]) == len(b[mode]) == len(cases), "selector output count")
        for case, base, trial in zip(cases, a[mode], b[mode]):
            role, kind, k, n, t, reg = case
            actual = role == "V" and kind == 14 and (k, n) == (2048, 248320)
            if actual and reg == "-" and t > 0 and mode in ("unset", "on"):
                expected = f"0012/{t}/2/256" if t <= 8 else f"0046/{t}"
                require(base == expected, f"unexpected default head route T={t}")
            if actual and reg == "-" and t in WIDTHS and mode in ("wide1", "wide3"):
                if mode == "wide1" or t >= 3:
                    require(base == f"0046/{t}", "wide override lost")
            if mode == "unset" and (reg in "ANS" or t == 0 or k == 2047):
                require(base == "invalid", "invalid input not rejected")
            if mode == "on" and actual and t in WIDTHS and reg == "+":
                require(base == f"packed/{t}", "packed priority")
            eligible = (actual and t in WIDTHS and reg in "-O" and settings.get(FLAG) == "1"
                        and rr not in settings and mode != "packed" and base == f"0012/{t}/2/256")
            expected = f"pair163/{t}/2/256" if eligible else base
            require(trial == expected, f"selector {mode} {case} expected {expected}, got {trial}")
            selected += int(eligible)
    require(selected > 0, "inactive candidate")
    report(f"PASS  {len(cases) * len(cfg)} selector comparisons, {selected} opted in")


def kernels(before, after):
    control = between(q6.additions("0012"), "template<int NCOLS, int RR>", "bool q6k_wide_on()")
    require(control in before[head.MM] and hashlib.sha256(control.encode()).hexdigest() == q6.KERNEL,
            "review 0012 kernel")
    trial = between(after[head.MM], "template<int Offset>\n__device__ __forceinline__ float q6k_pair163_xor",
                    "// gfx906: the same for Q5_K")
    # Recover the unmodified kernel by dropping just the new epilogue and
    # wrappers. This also pins the original uncompressed loads and dot order.
    old = control[control.index("    const int lane ="):]
    body = between(trial, "    const int lane =", "template<int NCOLS, int RR>")
    extra = between(body, "    if constexpr (Pair163) {\n        static_assert(", "        return;\n    }\n") + "        return;\n    }\n"
    # Pin the two guarded activation read sequences, then compare the rest
    # of the uncompressed loop byte for byte with 0012.
    common = replace(body, extra, "")
    require(hashlib.sha256(trial.encode()).hexdigest() == "3dccdba11439c9bc3752a03b48df04e5b99f64b5ff7fe8585bd67f79f4d4ebad",
            "review paired kernel and fixed input specialization")
    require("if (verify_head && n_in == 2048 && n_out == 248320 && ncols >= 1 && ncols <= 6" in after[head.MM]
            and after[head.MM].count("q6k_pair163_kernel<") == 6, "paired shape gate")
    # Restore the two gated address expressions for byte comparison with 0012.
    common = replace(common, between(common, "    const int bpr =", "    const int iqs0 ="),
                     between(old, "    const int bpr =", "    const int iqs0 ="))
    # Both specializations copy bytes into aligned locals, using the
    # original 0012 addresses. Check both activation schedules explicitly.
    require("reinterpret_cast<const int4*>" not in common, "typed vector load")
    copies = re.findall(r"__builtin_memcpy\(&([a-z0-9]+), (.*?), sizeof \1\);", common)
    require([name for name, _ in copies] == ["ql", "qh", "u1", "u0", "u0", "u1"], "copy order")
    for name, address in copies:
        require(f"const int4 {name} = *reinterpret_cast<const int4*>({address});" in old, "0012 address")
    common = replace(common, between(common, "                // The selected 248320", "                sc0[r] ="),
                     between(old, "                const Q6KBlock* b =", "                sc0[r] ="))
    early = between(common, "            float early[NCOLS][2];", "            int vi[RR][4][2]")
    require(hashlib.sha256(early.encode()).hexdigest() == "18903c63e82668d1487081091ae4c262581a73c88e68ea9f44c62028c5e79828", "early scale loads")
    common = replace(common, early, "")
    schedule = between(common, "                int4 u0, u1;", "                const int ua[4]")
    require(hashlib.sha256(schedule.encode()).hexdigest() == "632b5a624ae9db759775662217ddfeb6455dc815011bbf2a91459ab8a68a606d", "Q8 loads")
    original = between(old, "                const int4 u0 =", "                const int ua[4]")
    require(replace(common, schedule, original) == old, "0012 arithmetic or addressing changed")
    require(trial.count("q6k_rows163<NCOLS, RR, false>(w, x, y, n_in, n_out);") == 1
            and trial.count("q6k_rows163<NCOLS, 2, true>(w, x, y, n_in, n_out);") == 1,
            "control or paired specialization")
    # Finite-input equality alone cannot detect a swap of the two operands.
    require(extra.count("(s4[0] + s4[2]) + (s4[1] + s4[3])") == 1, "paired final order")
    require("r ? peer[j][k] + acc[j][1][k] : acc[j][0][k] + peer[j][k]" in trial
            and "v[j][k] += peer[j][k];" in trial
            and re.findall(r"q6k_pair163_stage<(\d)>", extra) == ["8", "4", "2", "1"],
            "stage-major operand order")
    return control, trial


def lanes(work, env, cc, control, trial, sanitize):
    src = (TOOLS / "qwen4_q6.cpp").read_text()
    prefix = replace(src[:src.index("// Invert the permutation")], '#include "packed.inc"\n', "")
    runner = between(src, "template<int T, int RR, class F, class W>", "template<int T, int RR> static void compare")
    (work / "reference.inc").write_text(prefix + runner)
    for name, body in (("control", control), ("pair", trial)):
        # Only the original 0012 reference needs an adapter on CPU.
        if name == "control":
            body = replace(body, "*reinterpret_cast<const int4*>(", "load4(", 4)
        else:
            require(body.count("__builtin_memcpy(") == 6 and "load4(" not in body, "CPU copy coverage")
        body = replace(body, "((vh[k] >> (4 * i)) << 4)", "(unsigned(vh[k] >> (4 * i)) << 4)")
        body = replace(body, "int(0x80808080)", "0x80808080u", 2)
        store = "y[std::size_t(j) * n_out + row0 + r]"
        if name == "pair":
            # The CPU compiler has no device occupancy attributes.
            body = replace(body, "__attribute__((amdgpu_waves_per_eu(NCOLS == 1 ? 4 : NCOLS == 3 ? 3 : 1)))\n", "")
            body = replace(body, "if ((g & 7) == 0 && row0 + r < n_out)\n                " + store,
                           "if (pass == 4 && (g & 7) == 0 && row0 + r < n_out)\n"
                           "                paired_output(y, std::size_t(j) * n_out + row0 + r, n_out)")
        body = replace(body, store, "output(y, std::size_t(j) * n_out + row0 + r)")
        ns = "control" if name == "control" else "trial"
        body = body.replace("#pragma unroll\n", "")
        (work / (name + ".inc")).write_text("namespace " + ns + " {\n" + body + "}\n")
    flags = (["-O1", "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
              "-fno-omit-frame-pointer"] if sanitize else ["-O2"])
    sp.run([cc, "-std=c++17", *flags, "-fno-fast-math", "-ffp-contract=off", "-fno-unroll-loops",
            "-I.", "-I" + str(TOOLS), PATCH.with_suffix(".cpp"), "-o", "lanes"], cwd=work, env=env, check=True)
    sp.run(["./lanes"], cwd=work, env=env, check=True)


def isa(body, t, rr, paired):
    ops = collections.Counter(re.findall(r"^\s*([a-z]\w+)\b", body, re.M))
    count = t if paired else t * rr
    require(ops["v_dot4_i32_i8"] == 8 * t * rr and ops["v_fma_mix_f32"] == 12 * t * rr,
            f"dot or scale count T={t} RR={rr}")
    require(ops["ds_bpermute_b32"] == (0 if paired else 16 * count)
            and ops["ds_swizzle_b32"] == (16 * count if paired else 0), "reduction sites")
    if paired:
        require(rr == 2 and t in WIDTHS and not ops["s_barrier"], "paired shape or barrier")
        for off in (8, 4, 2, 1):
            require(body.count(f"swizzle(SWAP,{off})") == 4 * t, "swizzle offset")
    return dict(dots=ops["v_dot4_i32_i8"], fma=ops["v_fma_mix_f32"],
                adds=sum(n for k, n in ops.items() if k.startswith("v_add_f32")),
                bpermute=ops["ds_bpermute_b32"], swizzle=ops["ds_swizzle_b32"],
                loads16=ops["global_load_dwordx4"], loads8=ops["global_load_dwordx2"],
                loads=sum(n for k, n in ops.items() if k.startswith("global_load")),
                vm_waits=len(re.findall(r"^\s*s_waitcnt.*vmcnt", body, re.M)),
                lgkm_waits=len(re.findall(r"^\s*s_waitcnt.*lgkmcnt", body, re.M)))


def check_pair(t, a, b):
    require(all(a[k] == b[k] for k in ("dots", "fma", "loads16", "loads8", "loads")) and a["loads"] > 0,
            f"arithmetic or global loads changed T={t}")
    require(a["bpermute"] == 2 * b["swizzle"] == 32 * t and not a["swizzle"] and not b["bpermute"],
            f"exchange counts T={t}")
    require(a["adds"] == 2 * b["adds"] == 38 * t, f"FP32 reduction adds T={t}")
    require(not any(b[k] for k in h.FIELDS[2:]), f"spills, private memory or LDS T={t}")


def probe(work, env, cc, control, trial):
    """Compile the extracted kernels only, with the existing standalone builtin shim."""
    from qwen4_isa import TARGET, measure

    cmd = [cc, "-std=c++17", "-O3", "-x", "hip", "--offload-arch=" + TARGET, "--cuda-device-only",
           "-nogpuinc", "-nogpulib", "-nostdinc", "-I", TOOLS, "-include", TOOLS / "maya_fetch_probe.hpp",
           "-S", "-", "-o", "-"]

    def compile_one(source, kernel):
        inst = f"template __global__ void {kernel}(const Q6KBlock*, const Q81Block*, float*, int, int);\n"
        return sp.check_output(cmd, cwd=work, env=env, input=q6.DEVICE + source + inst, text=True)

    report("PROBE isolated gfx906 kernels, 0012 -> pair163")
    for t in WIDTHS:
        symbol = f"{WIDE}<{t},2>"
        base = compile_one(control, symbol)
        require(base == compile_one(trial, symbol), f"isolated disabled assembly changed T={t}")
        pair = compile_one(trial, f"{PAIR}<{t}>")
        a = {**measure(base), **isa(base, t, 2, False)}
        b = {**measure(pair), **isa(pair, t, 2, True)}
        check_pair(t, a, b)
        report(f"PASS  T={t} exchanges {a['bpermute']}->{b['swizzle']} adds {a['adds']}->{b['adds']} "
               f"VGPR {a['vgpr_count']}->{b['vgpr_count']} bytes {a['code_bytes']}->{b['code_bytes']}")


def host_refs(tool, obj, entries, trial):
    """Distinguish registration from actual launch references in the Linux HIP host object."""
    require("elf64-x86-64" in tool("llvm-readobj", "-h", obj), "HIP host ELF")
    require((FLAG.encode() + b"\0" in obj.read_bytes()) == trial, "host switch")
    names = tool("llvm-nm", "-S", obj)
    for symbol in ("native_q6_k_mmvq", "hipLaunchKernel", "__hipRegisterFunction",
                   "gfx906_wide_mmvq", "gfx906_narrow_mmvq"):
        require(symbol in names, "missing " + symbol)
    handles = {int(pc, 16): name for pc, name in re.findall(r"^(\w+) 0+8 d (\w+)$", names, re.M)
               if name in entries}
    require(set(handles.values()) == entries, "missing host handles")
    spans = [(int(pc, 16), int(pc, 16) + int(n, 16), name)
             for pc, n, name in re.findall(r"^(\w+) (\w+) [tT] (\w+)$", names, re.M)]
    # An outlined device stub counts only if called from the dispatcher.
    callers = [name for _, _, name in spans if "__device_stub__" not in name
               and any(s in name for s in ("native_q6_k_mmvq", "mmvq_impl", "gfx906_verify_head_mmvq"))]
    require(callers, "Q6 dispatcher")
    body = tool("llvm-objdump", "-d", "--no-show-raw-insn", "--disassemble-symbols=" + ",".join(callers), obj)
    calls = set(re.findall(r"(?:callq|jmpq?)\s+0x\w+ <(\w+__device_stub__\w+)>", body))
    reloc = tool("llvm-objdump", "-r", obj).split("RELOCATION RECORDS FOR [.text]:")[1].split("\n\n")[0]
    registered, launched = set(), set()
    for pc, delta in re.findall(r"^(\w+)\s+R_X86_64_PC32\s+\.data\.rel\.ro([+-]0x\w+)$", reloc, re.M):
        name = handles.get(int(delta, 16) + 4)  # PC32 is relative to the end of the displacement.
        if not name:
            continue
        owner, = [label for start, end, label in spans if start <= int(pc, 16) < end]
        if owner in ("__hip_register_globals", "__hip_module_ctor"):
            registered.add(name)
        elif "__device_stub__" not in owner or owner in calls:
            launched.add(name)
    require(registered == entries, "missing HIP registration")
    require(launched == entries, f"missing HIP launch references {sorted(entries - launched)}")


def schedule():
    with SCHEDULE.open() as stream:
        rows = list(csv.DictReader(stream))
    require(len(rows) == 12, "two schedules for each width")
    data = {}
    for r in rows:
        key = int(r["version"]), int(r["columns"])
        require(key not in data and re.fullmatch(r"[a-f0-9]{64}", r["sha256"]), "schedule digest")
        x = data[key] = {k: v if k == "sha256" else int(v) for k, v in r.items()}
        require(4 * x["loop_vm"] + x["outside_lgkm"] == x["full_waits"] and
                0 < x["full_vm_zero"] <= 4 * x["loop_vm"] and x["full_vm_zero"] % 4 == 0,
                "inconsistent four-pass counts")
    require(data.keys() == {(v, t) for t in WIDTHS for v in (168, 170)}, "incomplete schedule")
    for t in WIDTHS:
        old, new = data[168, t], data[170, t]
        require((old["sha256"] == new["sha256"]) == (t == 3), "unexpected kernel change")
        require(new["full_waits"] == (24, 31, 26, 30, 54, 46)[t-1] and
                old["full_waits"] == (58, 70, 26, 133, 169, 200)[t-1], "four-pass schedule")
    return data


def device_rows(tool, co):
    """Hash every device symbol. Disassemble only the Q6_K wide and paired kernels."""
    require(not tool("llvm-nm", "-u", co).strip(), "unresolved device symbols")
    notes = tool("llvm-readobj", "--file-header", "--notes", co)
    for marker in ("AMDGPU_HSA", "AMDGCN_GFX906", "SharedObject", "amdhsa.kernels:"):
        require(marker in notes, "missing " + marker)
    sections = tool("llvm-readelf", "-WS", co)
    extent, = re.findall(r"\] \.text\s+PROGBITS\s+(\w+) (\w+) (\w+)", sections)
    addr, offset, length = (int(x, 16) for x in extent)
    code = co.read_bytes()[offset:offset + length]
    hashes, sizes = {}, {}
    for loc, size, name in re.findall(r"^(\w+) (\w+) T (\w+)$", tool("llvm-nm", "-S", co), re.M):
        start, n = int(loc, 16) - addr, int(size, 16)
        require(0 <= start < start + n <= len(code) and name not in hashes, "device symbol extent")
        hashes[name] = hashlib.sha256(code[start:start + n]).hexdigest()
        if WIDE in name or PAIR in name:
            sizes[name] = n
    meta = {}
    for chunk in notes.split("  - .args:")[1:]:
        if WIDE in chunk or PAIR in chunk:
            fields = dict(re.findall(r"^    \.(\w+):\s+(\S+)", chunk, re.M))
            require(fields["wavefront_size"] == "64" and fields["max_flat_workgroup_size"] == "256",
                    "kernel shape")
            meta[fields["name"]] = fields
    require(sizes and meta.keys() == sizes.keys(), "device metadata")
    dis = tool("llvm-objdump", "-d", "--no-show-raw-insn", "--disassemble-symbols=" + ",".join(sorted(sizes)), co)
    parts = re.split(r"^[0-9a-f]+ <(\w+)>:\n", dis, flags=re.M)
    asm = dict(zip(parts[1::2], parts[2::2]))
    records = schedule()
    rows = []
    for name, size in sizes.items():
        paired = PAIR in name
        t, rr = [int(x) for x in re.findall(r"Li(\d+)E", name)] + ([2] if paired else [])
        if paired:
            disasm = asm[name]
            branches = re.findall(r"^\s*(s_\w*branch\w+)\b", disasm, re.M)
            # Old reductions guard stores separately. Complete groups
            # execute every store in either version.
            first = t == 3 and hashes[name] == FIRST_T3
            early = t != 3 and hashes[name] == records[168, t]["sha256"]
            rec = records[168 if early else 170, t]
            require(first or hashes[name] == rec["sha256"], f"T={t} paired kernel bytes")
            require(branches == ["s_cbranch_execz", "s_cbranch_execnz"] +
                    ["s_cbranch_execz"] * (t if first or early else 1), f"T={t} branches")
            target, = re.findall(r"s_cbranch_execnz .*?\+0x(\w+)>", disasm)
            end, = re.findall(r"s_cbranch_execnz .*?// (\w+):", disasm)
            entry, = re.findall(r"^([0-9a-f]+) <" + re.escape(name) + r">:", dis, re.M)
            start = int(entry, 16) + int(target, 16)
            waits = re.findall(r"^\s*s_waitcnt\s+(.+?)\s+// (\w+):", disasm, re.M)
            require(len(waits) == disasm.count("s_waitcnt") > 0, "wait decoding")
            require(all((start <= int(pc, 16) < int(end, 16)) == ("vmcnt" in args)
                        and (("vmcnt" in args) != ("lgkmcnt" in args)) for args, pc in waits), f"T={t} wait placement")
            # At K=2048 each half processes four of the eight 256-weight blocks.
            loop = sum(start <= int(pc, 16) < int(end, 16) for _, pc in waits)
            once = len(waits) - loop
            vm_zero = 4 * sum("vmcnt(0)" in args for args, _ in waits)
            report(f"T={t} full path has {4*loop+once} waits including {vm_zero} vmcnt(0)")
            expected = (7, 41) if first else (rec["loop_vm"], rec["outside_lgkm"])
            require((loop, once) == expected and disasm.count("global_store_dword") == t
                    and disasm.count("global_store") == t, f"T={t} path")
            if not first:
                require(vm_zero == rec["full_vm_zero"] and size == rec["code_bytes"]
                        and int(meta[name]["vgpr_count"]) == rec["vgpr"]
                        and int(meta[name]["sgpr_count"]) == rec["sgpr"], f"T={t} resources or drains")
        rows.append(dict(kernel="pair163" if paired else "0012", columns=t, rr=rr, code_bytes=size,
                         **{key: int(meta[name][key]) for key in h.FIELDS},
                         **isa(asm[name], t, rr, paired), sha256=hashes[name]))
    return hashes, sorted(rows, key=lambda row: (row["columns"], row["rr"], row["kernel"]))


def inspect(work, env, cc, label):
    def tool(name, *args):
        return sp.check_output([cc.with_name(name), *args], env=env, cwd=work, text=True)

    obj, fat, co = [work / (label + ext) for ext in (".o", ".fat", ".co")]
    tool("llvm-objcopy", "--dump-section", ".hip_fatbin=" + str(fat), obj, os.devnull)
    tool("clang-offload-bundler", "--type=o", "--unbundle", "--targets=" + h.TARGET,
         "--input=" + str(fat), "--output=" + str(co))
    fat.unlink()
    hashes, rows = device_rows(tool, co)
    entries = {name for name in hashes if WIDE in name or PAIR in name}
    trial = label == "trial"
    require(len(entries) == (54 if trial else 48), "Q6_K device kernel count")
    host_refs(tool, obj, entries, trial)
    return hashes, rows


def validate_table(rows):
    with head.REPORT.open() as stream:
        native = [r for r in csv.DictReader(stream) if r["kernel"] == "0012"]
    keys = list(native[0])
    keys.insert(keys.index("bpermute"), "adds")
    require(len(native) == 48 and len(rows) == 54, "unexpected row count")
    for r in rows:
        require(list(r) == keys and re.fullmatch(r"[a-f0-9]{64}", r["sha256"]), "schema or kernel digest")
        for k in keys[1:-1]:
            require(str(r[k]).isdigit(), "invalid resource or count")
        require(all(int(r[k]) > 0 for k in ("code_bytes", "vgpr_count", "sgpr_count")), "missing resources")
    controls = [{k: str(v) for k, v in r.items() if k != "adds"} for r in rows if r["kernel"] == "0012"]
    require(controls == native, "control differs from the independent head build")
    rows = [{k: v if k in ("kernel", "sha256") else int(v) for k, v in r.items()} for r in rows]
    by_key = {(r["kernel"], r["columns"], r["rr"]): r for r in rows}
    expected = {("0012", t, rr) for t in range(1, 17) for rr in (1, 2, 4)}
    expected.update(("pair163", t, 2) for t in WIDTHS)
    require(len(rows) == len(by_key) and by_key.keys() == expected, "incomplete Q6_K coverage")
    for r in rows:
        if r["kernel"] == "0012":
            require(r["adds"] == 19 * r["columns"] * r["rr"], "control reduction count")
    records = schedule()
    for t in WIDTHS:
        a, b = by_key["0012", t, 2], by_key["pair163", t, 2]
        check_pair(t, a, b)
        rec = records[170, t]
        require(all(b[k] < a[k] for k in ("lgkm_waits", "vm_waits", "code_bytes")), "schedule drift")
        require((b["vgpr_count"], b["sgpr_count"], b["code_bytes"], b["vm_waits"], b["lgkm_waits"], b["sha256"])
                == (rec["vgpr"], rec["sgpr"], rec["code_bytes"], rec["loop_vm"], rec["outside_lgkm"], rec["sha256"]),
                "record differs from schedule")
    require(sum(r["code_bytes"] for r in rows if r["kernel"] == "pair163") == 25516, "additional code bytes")


def compare(control, trial):
    base, original = control
    hashes, rows = trial
    extra = hashes.keys() - base.keys()
    require(len(base) == 2152 and len(extra) == 6 and all(PAIR in name for name in extra),
            "unexpected device symbol set")
    require(all(hashes.get(name) == digest for name, digest in base.items()), "original device code changed")
    require([r for r in rows if r["kernel"] == "0012"] == original, "0012 resources or instructions changed")
    validate_table(rows)
    report("PASS  2152 original device symbols byte-identical, 48 controls and six paired kernels")
    return rows


def builds(tmp, work, env, cc, inputs, before, after, previous):
    version = sp.check_output([cc, "--version"], env=env, text=True).splitlines()[0]
    linker = sp.check_output(["ld.lld", "--version"], env=env, text=True).splitlines()[0]
    require("clang version 23.1.8" in version and "LLD 23.1.8" in linker, "expected LLVM and LLD 23.1.8")
    root = hip.headers(tmp, inputs, env)
    report("PASS  cached input hashes, LLVM and LLD 23.1.8")
    # Keep the existing flags, ROCm bitcode plan, dependency and verifier
    # ABI checks. Only the object inspection depends on the new kernel set.
    with scoped.object(head, "inspect", inspect):
        control = head.build(work, env, cc, root, "control")
        apply(work)
        require(head.snapshot(work) == after, "patch changed during build")
        trial = head.build(work, env, cc, root, "trial")
        apply(work, reverse=True)
        require(head.snapshot(work) == before, "build round trip")
        for prev in previous or ():
            path = tmp / "previous.patch"
            path.write_bytes(prev.read_bytes())
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            require(digest in (FIRST_PATCH, EARLY_PATCH, STRIDE_PATCH), "wrong previous patch")
            with scoped.object(head, "PATCH", path):
                head.patch(work)
                old, old_rows = head.build(work, env, cc, root, "trial")
                head.patch(work, True)
            require(head.snapshot(work) == before, "initial build round trip")
            current, _ = trial
            require(old.keys() == current.keys(), "different symbol sets")
            changed = {name for name in old if old[name] != current[name]}
            if digest == STRIDE_PATCH:
                require(not changed and old_rows == trial[1], "byte copies changed device code or resources")
                report("PASS  byte copies preserve 2158 device bodies and all 54 Q6_K records")
                continue
            expected = {name for name in old if PAIR in name and
                        (digest == FIRST_PATCH or PAIR + "ILi3" not in name)}
            require(changed == expected and len(changed) == (6 if digest == FIRST_PATCH else 5),
                    "unexpected rescheduling")
            report(f"PASS  only {len(changed)} paired bodies changed across two 2158-symbol builds")
    return compare(control, trial)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strata", type=Path, help="local Strata Git repository with v0.2.31")
    parser.add_argument("--clang", default="clang++", help="local Clang++ (LLVM 23.1.8 for full builds)")
    parser.add_argument("--sanitize", action="store_true", help="use ASan and UBSan for the CPU kernel test")
    parser.add_argument("--probe", action="store_true", help="also compile isolated gfx906 kernels")
    parser.add_argument("--inputs", type=Path, help="run full HIP checks using nine cached build inputs")
    parser.add_argument("--previous", type=Path, nargs="+", help="also rebuild 8d6b4aa, a9985e6 or 7f6a553 patches")
    parser.add_argument("--csv", action="store_true", help="emit full HIP kernel records to standard output")
    opt = parser.parse_args()
    require(not opt.csv or opt.inputs, "--csv requires --inputs")
    require(not opt.previous or opt.inputs, "--previous requires --inputs")
    if not opt.strata:
        require(not opt.inputs and not opt.sanitize and not opt.probe, "specify --strata to compile")
        with REPORT.open() as stream:
            validate_table(list(csv.DictReader(stream)))
        report("PASS  Qwen4 paired reductions, 48 independent controls and six paired kernels")
        return
    require((opt.strata / ".git").exists(), "expected local Strata Git repository")
    require(not opt.inputs or opt.inputs.is_dir(), "missing input directory")
    cc = Path(shutil.which(opt.clang) or opt.clang).absolute()
    parent = Path(tempfile.gettempdir()).resolve()
    for checkout in (ROOT, opt.strata.resolve()):
        require(parent != checkout and checkout not in parent.parents, "set TMPDIR outside checkouts")
    with tempfile.TemporaryDirectory(dir=parent, prefix="strata-pair163-") as name:
        tmp = Path(name)
        env = environment(tmp, cc)
        work = tmp / "project"
        work.mkdir()
        head.restore(opt.strata.resolve(), work, env)
        before = head.snapshot(work)
        apply(work)
        after = head.snapshot(work)
        apply(work, reverse=True)
        require(head.snapshot(work) == before and all(h.blob(work / p) == head.BLOBS[p] for p in before),
                "reverse patch")
        report("PASS  pinned source through 0067, standalone apply and byte-exact reversal")
        control, trial = kernels(before, after)
        dispatch(work, env, cc, before, after)
        lanes(work, env, cc, control, trial, opt.sanitize)
        if opt.probe:
            probe(work, env, cc, control, trial)
        if opt.inputs:
            rows = builds(tmp, work, env, cc, opt.inputs.resolve(), before, after, opt.previous)
    if opt.inputs and not opt.csv:
        with REPORT.open() as stream:
            require(list(csv.DictReader(stream)) == [{k: str(v) for k, v in r.items()} for r in rows],
                    "full build differs from the published table")
    if opt.csv:
        writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, TypeError, KeyError, IndexError, sp.CalledProcessError) as exc:
        report("FAIL  " + (str(exc) if isinstance(exc, ValueError) else "check local source and toolchain"))
        sys.exit(1)
