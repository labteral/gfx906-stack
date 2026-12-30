#!/usr/bin/env python3
"""Model complete Maya NT=1 block loops offline. Never execute the x86 output."""
import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
from maya_iq1_single import DATA, TOOLS, add_planes, layouts, prepare, require


def replace(text, old, new):
    require(text.count(old) == 1, f"expected one occurrence of {old!r}")
    return text.replace(old, new)


def probes(original, src):
    # All substitutions are confined to temporary copies of the checked sources.
    scalar = "(float) _mm_cvtsi128_si32(ps)"
    vector = "_mm_cvtss_f32(_mm_cvtepi32_ps(ps))"
    control = replace(original, scalar, f"NT == 1 ? {vector} : {scalar}")
    simd = replace(src, scalar, f"scaled ? {vector} : {scalar}")

    lo = src.index("                    const __m256i lo =")
    hi = src.index("                } else", lo)
    direct = src[:lo] + "                    L0 = ls; L1 = ls;\n" + src[hi:]
    for dest, offset in (("c1", 0), ("c2", 2)):
        lhs = f"const __m256i {dest} = "
        direct = replace(direct, lhs, lhs + "scaled ? _mm256_shuffle_epi8(Lh, "
                         f"_mm256_set1_epi8(2 * ib + {offset})) : ")

    # Broadcast the header on load. The low half of the signed scales feeds delta.
    lo = src.index("                const __m128i qh =")
    hi = src.index("                    const __m256i lo =", lo)
    old = src[lo:src.index("                __m256i L0, L1;", lo)]
    old = replace(old, "const __m128i sl16 =", "sl16 =")
    wide = src[:lo] + """                __m128i sl16;
                __m256i L0, L1;
                if constexpr (scaled) {
                    const auto h = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) x[i].qh));
                    const auto one = _mm256_set1_epi16(1);
                    const auto ls = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(h, 11),
                                                    _mm256_set1_epi16(14)), one);
                    sl16 = _mm256_castsi256_si128(_mm256_sign_epi16(ls, _mm256_or_si256(h, one)));
""" + src[hi:]
    fallback = "                    L0 = _mm256_broadcastsi128_si256(_mm_unpacklo_epi16"
    wide = replace(wide, fallback, old + fallback)
    return {"original_simd": control, "scaled_simd": simd, "direct": direct, "wide": wide}


def fixture(tmp):
    """Use one source for the emulated parity suite and both assembly builds."""
    variants = probes((tmp / "original.inc").read_text(), (tmp / "patched.inc").read_text())
    text = (tmp / "maya_iq1_single.cpp").read_text()
    text = replace(text, "namespace emu {", """namespace emu {
inline __m128i _mm256_castsi256_si128(__m256i a) { return load<16>(a.data()); }
inline auto _mm256_sign_epi16(__m256i a, __m256i b) { return zip<int16_t>(a, b, sign); }
inline __m128 _mm_cvtepi32_ps(__m128i a) {
    auto v = as<int32_t>(a);
    return {float(v[0]), float(v[1]), float(v[2]), float(v[3])};
}""")
    for name, body in variants.items():
        (tmp / f"{name}.inc").write_text(body)
        for anchor, extra in (
            ("#undef DS4_TEST_IQ1_SINGLE", f'namespace {name} {{\n#include "{name}.inc"\n}}\n'),
            ("namespace enabled = emu::enabled;", f"namespace {name} = emu::{name};\n"),
            ("enabled::g_iq1_fma = mode", f"{name}::g_iq1_fma = "),
            ("enabled::iq1s_rows_n}", f"{name}::iq1s_rows_n, "),
        ):
            text = replace(text, anchor, extra + anchor)
    # The first three implementations are original, patch disabled, and original_simd.
    text = replace(text, "impl == 2 &&", "impl >= 3 &&")
    (tmp / "probes.cpp").write_text(text)


def loops(asm, path):
    """Accept only the GCC/MinGW straight-line NT=1 loops with their backedges."""
    ns = "enabled" if path == "scaled" else path
    original = path in ("original", "original_simd")
    simd = path.endswith("_simd")
    wide = path == "wide"
    symbol = rf"^_ZN\d+{ns}14iq1s_rows_avx2ILi1E(Li[01]E)?EEv\w+:\n(.*?)\.seh_endproc"
    found = {}
    for spec, body in re.findall(symbol, asm, re.M | re.S):
        for match in re.finditer(r"^(\.L\d+):\n((?:\t[^\n]+\n)+?\tjne\t\1\n)", body, re.M):
            block = match[2]
            if "vpsignb" not in block:
                continue
            ops = Counter(line.split()[0] for line in block.splitlines())
            fused = not ops["vaddss"]
            mode = "fused" if fused else "unfused"
            tag = f"{path}/{mode}"
            expected = {
                "movzwl": 33, "vmovq": 16, "vpinsrq": 16, "vpsignb": 8, "vpmaddubsw": 8,
                "vpmaddwd": 9 if original else 2, "vpaddw": 0 if original else 7,
                "vpaddd": 9 if original else 2, "vinserti128": 9 + int(original) - int(wide),
                "vmovdqu": 9 - int(wide), "vbroadcasti128": int(wide),
                "vpsignw": 1, "vpsrlw": 1, "vpand": 1, "vpor": 2,
                "vpshufb": 0 if original else 8 if path == "direct" else 2,
                "vpshufd": 2 if path == "direct" else 10, "vcvtph2ps": 1,
                "vcvtdq2ps": 1 + int(simd), "vcvtsi2ssl": int(not simd), "vbroadcastss": 1,
                "vmulss": 1 if fused else 2, "vaddss": int(not fused), "cmpq": 1, "jne": 1,
            }
            require(all(ops[k] == v for k, v in expected.items())
                    and block.count(",8)") == 32
                    and len(re.findall(r"vmovdqu\t.*%ymm", block)) == 8
                    and len(re.findall(r"vpmaddwd\t.*%xmm", block)) == 1
                    and len(re.findall(r"vfmadd\d+ps\t", block)) == 1
                    and len(re.findall(r"vfmadd\d+ss\t", block)) == int(fused)
                    and all(f"addq\t${step}," in block for step in (64, 50, 292, 16)),
                    f"incomplete or unexpected stream {tag}")
            require(mode not in found and spec == ("" if original else f"Li{int(fused)}E"),
                    f"ambiguous specialization {tag}")
            found[mode] = match[0]
    require(set(found) == {"fused", "unfused"}, f"missing {path} loops")
    return found


def paired_parts(asm, path):
    """Keep the original grid, check its index pass and preserve both loop bodies."""
    original = path == 'original'
    symbol = (r"^_ZN8original14iq1s_rows_avx2ILi1E()EEv\w+:\n(.*?)\.seh_endproc" if original else
              r"^_ZN7pair2484rowsILb([01])EEEv\w+:\n(.*?)\.seh_endproc")
    found = {}
    for spec, body in re.findall(symbol, asm, re.M | re.S):
        pieces = re.finditer(r"^(\.L\d+):\n((?:\t[^\n]+\n)+?\tjne\t\1\n)", body, re.M)
        blocks = [v[0] for v in pieces]
        indices, = [b for b in blocks if "vpmovzxbw" in b]
        ops = Counter(x.split()[0] for x in indices.splitlines()[1:])
        require(all(ops[k]==2 for k in ('vpmovzxbw','vpshufb','vpmullw','vpand','vpsrlw','vpor','vmovdqa'))
                and len(re.findall(r"vmovdqa\t%ymm\d+, -\d+\(",indices))==2
                and all('addq\t$%d,'%n in indices for n in (50,64)), 'wrong grid index loop')
        bridge = body.split(indices)[1].split('\n.L')[0].split('.p2align')[0].rstrip()+'\n'
        require(len(bridge.splitlines()) in ((9,) if original else (10,12)), 'unexpected loop transition')
        for block in blocks:
            if "vpsignb" not in block:
                continue
            mode = 'unfused' if 'vaddss' in block else 'fused'
            require(mode not in found, 'duplicate pair loop')
            if original:
                require(block==loops(asm,'original')[mode],'unexpected control')
            else:
                expected = dict(movzwl=33, vmovq=16, vpinsrq=16, vinserti128=9, vpsignb=8,
                                vpmaddubsw=8, vpaddw=7, vpshufb=1, vpshufd=6, vmovdqa=8,
                                vperm2i128=2, vpmaddwd=2, vcvtdq2ps=2, vcvtph2ps=1, vpsignw=1)
                ops = Counter(x.split()[0] for x in block.splitlines()[1:])
                require(all(ops[k]==v for k,v in expected.items()) and block.count(',8)')==32
                        and len(re.findall(r"vpmaddwd\t.*%xmm",block))==1
                        and len(re.findall(r"vfmadd\d+ps\t",block))==1
                        and len(re.findall(r"vfmadd\d+ss\t",block))==int(spec)==int(mode=='fused')
                        and all('addq\t$%d,'%n in block for n in (50,64,288)), 'wrong paired dot')
            found[mode] = indices, bridge, block
    require(set(found)=={'fused','unfused'}, 'missing paired loops')
    return found


def two_pass(run, mca, pieces):
    # Repeat the actual fallthrough/backedge instructions for each phase.
    # MCA schedules a stream without executing its branches. Omit labels.
    indices, bridge, dot = pieces
    result = {}
    for n in (9,20):
        program = ''.join(line for line in (indices*n+bridge+dot*n).splitlines(True)
                          if not line.endswith(':\n'))
        for alias in (False,True):
            output = run([mca,'-mtriple=x86_64','-mcpu=broadwell','-iterations=1','-json',
                          '-noalias='+str(not alias).lower()],input=program.encode(),stderr=subprocess.PIPE)
            require(not output.stderr,output.stderr.decode())
            region, = json.loads(output.stdout)['CodeRegions']
            summary = region['SummaryView']
            require(summary['Instructions']==len(program.splitlines()) and summary['Iterations']==1,
                    'incomplete two-pass model')
            result[('alias_' if alias else 'two_pass_')+str(n)]=summary['TotalCycles']
    return result


def plane_loops(asm, layout="planes232", read286=False):
    """Require one whole block, including all side information and input advances."""
    symbol = r"^_ZN9planes2324rowsILb([01])EEEv\w+:\n(.*?)\.seh_endproc"
    found = {}
    for spec, body in re.findall(symbol, asm, re.M | re.S):
        for match in re.finditer(r"^(\.L\d+):\n((?:\t[^\n]+\n)+?\tjne\t\1\n)", body, re.M):
            block = match[2]
            if "vpsignb" not in block:
                continue
            ops = Counter(line.split()[0] for line in block.splitlines())
            mode = "fused" if spec == "1" else "unfused"
            expected = {"movzwl": 1, "vpinsrq": 0, "vmovdqu": 10, "vpsignb": 8, "vpmaddubsw": 8,
                        "vpmaddwd": 2, "vpaddw": 7, "vpaddd": 2, "vcvtph2ps": 1, "vcvtdq2ps": 2,
                        "vpsllw": 8, "vpand": 9, "vpunpcklbw": 1, "vpsignw": 1, "vpmovzxbw": 1,
                        "vpshufb": 2, "vpshufd": 10, "vmulss": 2-int(spec), "vaddss": 1-int(spec)}
            steps = (64,6,292,16)
            if layout in ("tile236","pack237","line246","trit281"):
                compact = layout in ("pack237","trit281")
                steps = (56 if compact else 64,6,288)
                expected.update(vpsllw=7, vpand=13 if compact else 8, vpsignw=0, vpmovzxbw=0,
                                vpmovsxbw=1, vpabsw=1, vpsraw=1, vpshufd=2,
                                vpshufb=7 if compact else 2, vmovdqa=8 if compact else 10,
                                vpmulhuw=int(compact), vpmullw=int(compact),
                                vpblendd=int(compact), vpaddb=2*int(compact))
                if layout=="line246":
                    steps = (64,288)
                    expected.update(movzwl=0, vpmovmskb=2, vpsrlw=2, vpshufb=4, vpaddb=2, vpand=12)
                if layout=="trit281":
                    steps = (58,288)
                    expected.update(vpsllw=9, vpshufb=6, vpaddb=0, vpsubb=3, vpcmpgtb=3, vpsrlw=1)
                if read286:
                    expected.update(vpunpcklbw=2, vpmovsxbw=0)
                # Count record reads, excluding stack reloads. GCC may fold one into the blend.
                del expected["vmovdqu"]
                reads = [line for line in block.splitlines() if line.split()[0] in ("vmovdqu","vpblendd")
                         and "(" in line and "(%rsp)" not in line]
                require(len(reads)==2*int(compact),
                        f"unexpected input loads for {layout}")
            require(all(ops[k] == v for k,v in expected.items()) and mode not in found
                    and ",8)" not in block and "iq1s_grid" not in block
                    and len(re.findall(r"vpmaddwd\t.*%xmm",block)) == 1
                    and len(re.findall(r"vfmadd\d+ps\t",block)) == 1
                    and len(re.findall(r"vfmadd\d+ss\t",block)) == int(spec)
                    and all(f"addq\t${step}," in block for step in steps),
                    f"unexpected packed stream {mode}")
            found[mode] = match[0]
    require(set(found)=={"fused","unfused"}, "missing packed loops")
    return found


def timeline(region, mode):
    """Median completion gaps within a block, including scheduling waits."""
    ops = region["Instructions"]
    times = region["TimelineView"]["TimelineInfo"]
    require(len(times) == 20 * len(ops), "truncated timeline")

    def only(pattern):
        (i,) = [i for i, op in enumerate(ops) if re.match(pattern, op)]
        return i

    packed = only(r"vfmadd\d+ps\t")
    pairs = [i for i, op in enumerate(ops) if op.startswith("vpmaddubsw")]
    correction = only(r"vpmaddwd\t.*%xmm")
    convert = only(r"vcvtsi2ss\t|vcvtdq2ps\t%xmm")
    dot, delta = [], []
    early = ""
    if mode == "unfused":
        add = only(r"vaddss\t")
        slot = ops[add].split()[1].rstrip(",")
        store = only(r"vmovss\t%xmm\d+, " + re.escape(slot) + "$")
        require(store < add and "(%rsp)" in slot, "missing rounded product reload")
        early = 0
    for start in range(0, len(times), len(ops)):
        block = times[start:start + len(ops)]
        done = [t["CycleExecuted"] for t in block]
        dot.append(done[packed] - max(done[i] for i in pairs))
        delta.append(done[convert] - done[correction])
        if mode == "unfused":
            early += block[add]["CycleIssued"] < block[store]["CycleIssued"]
    return dict(dot_tail=median(dot), delta_to_float=median(delta), early_adds=early)


def model(run, mca, asm, mode):
    def simulate(n, noalias=True):
        flags = ["-mtriple=x86_64", "-mcpu=broadwell", "-json", "-bottleneck-analysis",
                 f"-iterations={n}", f"-noalias={str(noalias).lower()}"]
        if n == 20:
            flags += ["-timeline", "-timeline-max-iterations=20", "-timeline-max-cycles=0"]
        output = run([mca, *flags], input=asm.encode(), stderr=subprocess.PIPE)
        require(not output.stderr, output.stderr.decode())
        data = json.loads(output.stdout)
        region, = data["CodeRegions"]
        summary = region["SummaryView"]
        count = len(asm.splitlines()) - 1
        require(data["TargetInfo"]["CPUName"] == "broadwell" and summary["Iterations"] == n
                and len(region["Instructions"]) == count and summary["Instructions"] == n * count
                and summary["DispatchWidth"] == 4, "unexpected model or instruction count")
        return region, data["TargetInfo"]["Resources"], round(summary["TotalCycles"] / n, 3)

    full, resources, c256 = simulate(256)
    ops = full["Instructions"]
    info = full["InstructionInfoView"]["InstructionList"]
    require(len(info) == len(ops) and all(
        ("(" in op) == bool(item["mayLoad"] or item["mayStore"])
        and not item["hasUnmodeledSideEffects"] for op, item in zip(ops, info)),
        "unexpected memory operand or unmodeled side effect")
    summary = full["SummaryView"]
    uops = sum(i["NumMicroOpcodes"] for i in info)
    require(summary["TotaluOps"] == uops * 256, "inconsistent micro-op count")
    row = dict(insns=len(ops), uops=uops, loads=sum(i["mayLoad"] for i in info),
               stores=sum(i["mayStore"] for i in info),
               stack_loads=sum(i["mayLoad"] and "(%rsp)" in op for op, i in zip(ops, info)),
               mask_loads=sum(op.startswith("vpshufb") and "(" in op for op in ops),
               ymm_maddwd=sum(op.startswith("vpmaddwd") and "%ymm" in op for op in ops),
               block_rt=summary["BlockRThroughput"])
    # MCA uses a final synthetic instruction index for per-iteration totals.
    ports = {resources[r["ResourceIndex"]]: r["ResourceUsage"]
             for r in full["ResourcePressureView"]["ResourcePressureInfo"]
             if r["InstructionIndex"] == len(ops)}
    require(all(f"BWPort{k}" in ports for k in (0, 1, 2, 3, 5, 6)), "missing port data")
    row.update({f"p{k}": round(ports.get(f"BWPort{k}", 0), 3) for k in range(8)})
    short, _, c20 = simulate(20)
    row.update(pressure_cycles_256=full["BottleneckAnalysis"]["PressureIncreaseCycles"],
               cycles_per_block_9=simulate(9)[2], cycles_per_block_20=c20,
               cycles_per_block_256=c256, may_alias_256=simulate(256, False)[2])
    row.update(timeline(short, mode))
    return row


def analyze(args, tmp):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GIT_", "MAYA_", "DS4_"))}
    env.update(TMPDIR=str(tmp), CLANG_MODULE_CACHE_PATH=str(tmp / "cache"), LC_ALL="C",
               GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1", GIT_NO_LAZY_FETCH="1",
               GIT_ALLOW_PROTOCOL="", GIT_CEILING_DIRECTORIES=str(tmp.parent))

    def run(cmd, **kwargs):
        return subprocess.run(cmd, check=True, cwd=tmp, env=env, stdout=subprocess.PIPE,
                              timeout=180, **kwargs)

    prepare(args.maya.resolve(), tmp, run)
    base = ["-std=c++20", "-fno-fast-math", "-ffp-contract=off"]
    if args.layout:
        base += [*add_planes(tmp, args.layout), "-DMAYA_PLANES_CHECK"]
        if args.read286:
            run(["git", "apply", "-p3", "--no-index", "--whitespace=error", TOOLS/"maya-read286.patch"])
            base.append("-DDS4_TEST_READ286=1")
        src = "maya_iq1_single.cpp"
        paths = ("original", args.layout)
    else:
        fixture(tmp)
        src = "probes.cpp"
        paths = ("original", "scaled", "original_simd", "scaled_simd", "direct", "wide")
    if not args.show:
        run([args.host_cxx, *base, "-O2", "-DMAYA_EMULATE", src, "-o", "parity"])
        require(run([tmp / "parity"]).stdout == DATA.read_bytes(), "emulation CSV mismatch")
        print("All emulated probes match the checked fixtures.", file=sys.stderr)
        for tool in (args.cxx, args.mca):
            print(run([tool, "--version"]).stdout.decode().splitlines()[0], file=sys.stderr)

    rows = []
    for build, flags in (("broadwell", ["-march=broadwell"]), ("attr", [])):
        if args.show and not args.show.startswith(build + "/"):
            continue
        run([args.cxx, *base, "-O3", *flags, "-S", src, "-o", "probes.s"])
        asm = (tmp / "probes.s").read_text()
        for path in paths:
            if args.layout=='pair248':
                parts = paired_parts(asm,path)
                blocks = {mode:v[2] for mode,v in parts.items()}
            else:
                blocks = plane_loops(asm, path, args.read286) if path == args.layout else loops(asm, path)
            for mode in ("fused", "unfused"):
                if args.show:
                    if args.show == f"{build}/{path}/{mode}":
                        sys.stdout.write(blocks[mode])
                        return
                    continue
                label = path + "_read286" if args.read286 and path == args.layout else path
                row = dict(build=build, path=label, delta=mode)
                row.update(model(run, args.mca, blocks[mode], mode))
                if args.layout=='pair248':
                    row.update(two_pass(run,args.mca,parts[mode]))
                rows.append(row)
    require(not args.show, "unknown loop, expected e.g. broadwell/scaled/fused")
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--maya", required=True, type=Path, help="pinned local Maya repository or export")
    parser.add_argument("--cxx", default="x86_64-w64-mingw32-g++")
    parser.add_argument("--host-cxx", default="c++", help="local compiler for scalar emulation only")
    parser.add_argument("--mca", default="/opt/homebrew/opt/llvm/bin/llvm-mca")
    layouts(parser.add_mutually_exclusive_group(),stage=False)
    parser.add_argument("--read286", action="store_true", help="test earlier correction on transposed weights")
    parser.add_argument("--show", metavar="BUILD/PATH/DELTA", help="print one loop only, skip simulation and parity")
    args = parser.parse_args()
    if args.read286 and args.layout not in ("tile236","pack237","line246","trit281"):
        parser.error("--read286 needs --tile236, --pack237, --line246 or --trit281")
    with tempfile.TemporaryDirectory(prefix="maya-iq1-mca-") as directory:
        analyze(args, Path(directory))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError, subprocess.SubprocessError) as error:
        if getattr(error, "stderr", None):
            print(error.stderr.decode(), file=sys.stderr)
        sys.exit(f"IQ1_S MCA failed: {error}")
