#!/usr/bin/env python3
"""Check the rank-131 IQ producer patch in a disposable host-only build."""
import argparse
import csv
import hashlib
import io
import os
import shutil
from pathlib import Path
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
from maya_row_budget import budgets
from maya_anchor135 import PIN

TOOLS = Path(__file__).resolve().parent
DATA = TOOLS.parent / "docs" / "data"
BASE = "b591030b2757e5b1fea1c43e567f59ed260102bf5d7ea5e8518b2f5d78f0be21"
PUBLIC = "2bbe628d9eca6f487edbe8c9366375c48d957f04ebad158d563fc4a8d1eb28bc"
LLAMA = "3cf03257f219afbe7334045ff7c6a06ac68c627d"
HEADERS = "9e06571e5421a577c68f65a49f70dff15ba5500354a729d5f66af92b39d7af7e"
NAMES = ("pool", "lane_quant", "lane_wave", "gguf_cpu", "cpu_exl3")
PATCH = TOOLS / "maya_cpu_hblock.patch"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def slice_code(code, start, end):
    lo = code.index(start)
    return code[lo:code.index(end, lo)]


def lane_files(tmp, raw, headers, tsan):
    require(hashlib.sha256(raw).hexdigest() in (BASE, PUBLIC), "wrong 131 source")
    files = {k: (headers / f"ds4_{k}.hpp").read_bytes() for k in NAMES}
    require(hashlib.sha256(b"".join(files.values())).hexdigest() == HEADERS, "wrong CPU headers")
    for k in ("lane_quant", "lane_wave", "gguf_cpu"):
        (tmp / f"ds4_{k}.hpp").write_bytes(files[k])
    # No platform I/O or affinity APIs. Keep the actual job claims and completion protocol.
    pool = slice_code(files["pool"].decode(), "inline void cpu_relax()", "/// (DS4_FLOW_DOWN_PART)")
    if tsan:
        # Back off in the fixture only. Instrumented spins can starve the producer on ARM.
        pool = pool.replace("inline void cpu_relax() {", "inline void cpu_relax() {\n"
                            "    std::this_thread::sleep_for(std::chrono::microseconds(10));")
    ent = slice_code(files["cpu_exl3"].decode(), "struct LaneEnt {", "/// The CPU lane's EXL3 scratch")
    (tmp / "pool.inc").write_text(pool + ent)
    source = raw.decode()
    flow = slice_code(source, "    struct alignas(64) FlowCnt", "    // a GGUF's MXFP4 experts on the CPU lane")
    end = "    // ---- the CPU lane's fast copies" if hashlib.sha256(raw).hexdigest() == BASE else "    void cpu_experts_iq("
    knobs = slice_code(source, "    int lane_rows(", end)
    (tmp / "common.inc").write_text(flow + knobs)


def prepare(tmp, base, headers, run, tsan, patch=PATCH):
    raw = base.read_bytes()
    lane_files(tmp, raw, headers, tsan)
    source = raw.decode()
    target = tmp / "src/ds4/ds4_model.cu"
    target.parent.mkdir(parents=True)
    target.write_bytes(raw)
    git = ["git", "apply", "--no-index", "--whitespace=error"]
    run(git + ["--check", patch])
    run(git + [patch])
    result = target.read_text()
    for name, code in (("original", source), ("variant", result)):
        body = slice_code(code, "    void cpu_experts_iq(", "    // ... a layer of both (MXFP4")
        (tmp / f"{name}.inc").write_text(body)
        require(code.replace(body, "") == source.replace((tmp / "original.inc").read_text(), ""),
                "change outside the IQ routine")
    run(git + ["--reverse", "--check", patch])
    run(git + ["--reverse", patch])
    require(target.read_bytes() == raw and base.read_bytes() == raw, "round trip mismatch")
    print("131 patch and reversal OK, SHA-256", hashlib.sha256(result.encode()).hexdigest(), file=sys.stderr)


def unpack(repo, revision, dest, env, *paths):
    dest.mkdir()
    with tempfile.TemporaryFile() as output:
        subprocess.run(["git", "-C", repo.resolve(), "archive", revision, *paths],
                       env=env, stdout=output, check=True)
        output.seek(0)
        subprocess.run(["tar", "-xf", "-"], cwd=dest, env=env, stdin=output, check=True)


def public_tree(tmp, maya, env, full):
    root = tmp / "maya"
    unpack(maya, PIN, root, env, *([] if full else ["src/ds4"]))
    for label in ("plan105", "cache123", "rank131"):
        subprocess.run(["git", "apply", "--no-index", "--whitespace=error",
                        TOOLS / f"maya-{label}.patch"], cwd=root, env=env, check=True)
    folder = root / "src/ds4"
    source = folder / "ds4_model.cu"
    require(hashlib.sha256(source.read_bytes()).hexdigest() == PUBLIC, "public rank 131 mismatch")
    return source, folder


def prepare_iq_probe(tmp, env):
    # Instrument a separate translation unit. Leave the regular kernel, its
    # startup parity test and the pinned model sources intact.
    root = tmp / "maya"
    src = root / "src/ds4/ds4_iq_cpu.cpp"
    before = src.read_bytes()
    git = ["git", "apply", "--no-index", "--whitespace=error"]
    patch = TOOLS / "maya_iq1_single.patch"
    subprocess.run([*git, patch], cwd=root, env=env, check=True)
    text = src.read_text()
    subprocess.run([*git, "-R", patch], cwd=root, env=env, check=True)
    require(src.read_bytes() == before, "IQ1 probe patch reversal")
    marker = "if (nt == 1) {\n                    if (g_iq1_fma & 1)"
    require(text.count(marker) == 1, "IQ1 dispatch changed")
    modified = text.replace(marker, marker.replace("if (g_iq1_fma", "::iq1_record(nb, r1-r0);\n                    if (g_iq1_fma"))
    (tmp / "iq_single_instrumented.cpp").write_text("void iq1_record(int, int);\n" + modified)


def iq_probe(tmp, run, settings):
    # Exercise the AVX2 selector on VNNI hosts too. Maya still verifies ggml parity.
    flags = {**settings, "DS4_IQ_OWN": "1", "DS4_IQ_AVX2": "1", "DS4_FAST_IQ1S": "0"}
    logs = []
    for name in ("iq-check", "iq-single"):
        logs.append(run([tmp / "build" / name, tmp / (name + ".bin")], flags).splitlines())
    control, trial = logs
    require(len(control) == len(trial) == 3 and control[:2] == trial[:2], "different scheduler cases")
    require(control[2] in ("dispatch,0,0,0", "dispatch,1,0,0"), "unexpected reference")
    # Per scheduler: four singleton entries at width 1 and two at mixed width.
    # Both schedulers run at three worker counts and both down types need gate/up.
    expected = "dispatch,1,331776,184320" if control[2] == "dispatch,1,0,0" else "dispatch,0,0,0"
    require(trial[2] == expected, f"unexpected IQ1_S path: {trial[2]}, expected {expected}")
    left, right = tmp / "iq-check.bin", tmp / "iq-single.bin"
    require(left.stat().st_size == 258 * (5120 * 4 + 9 * 292) and
            left.read_bytes() == right.read_bytes(), "IQ1_S projection bytes changed")
    left.unlink()
    right.unlink()
    print("IQ1_S selector", trial[2], "queue", settings["DS4_LANE_XQ"],
          "verified" if expected.startswith("dispatch,1,") else "fallback only", file=sys.stderr)


def native_check(tmp, llama, run, env, emit, queue=False):
    prepare_iq_probe(tmp, env)
    targets = ["iq-check", "iq-single"]
    if not queue:
        import maya_auto264 as auto
        import maya_auto265 as choices
        import maya_cap268 as cap
        import maya_signs263 as signs
        auto.instrument(tmp, signs.instrument(tmp))
        choices.instrument(tmp)
        cap.instrument(tmp)
        targets.extend(("iq-signs", "iq-auto", "iq-choice"))
    unpack(llama, LLAMA, tmp / "llama", env, "ggml", "cmake")
    for f in ("maya_cpu_native.cpp", "maya_cpu_offline.cpp"):
        shutil.copyfile(TOOLS / f, tmp / f)
    shutil.copyfile(TOOLS / "maya_cpu_native.cmake", tmp / "CMakeLists.txt")
    for cmd in (["cmake", "-S", ".", "-B", "build", "-DCMAKE_BUILD_TYPE=Release",
                 "-DFETCHCONTENT_FULLY_DISCONNECTED=ON", "-DQUEUE169=" + ("ON" if queue else "OFF")],
                ["cmake", "--build", "build", "--target", *targets, "-j", "4"]):
        subprocess.run(cmd, cwd=tmp, env=env, check=True, stdout=sys.stderr, timeout=600)
    if not queue:
        auto.matrix(tmp, tmp / "build/iq-auto", env, compare_avx2=True)
    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(["mode", "down_type", "cases", "slots", "output_values", "jobs_saved"])
    for mode, flag in [("serial", "0"), ("queued", "1")]:
        switch = "DS4_TEST_QUEUE169" if queue else "DS4_TEST_CPU_HBLOCK"
        settings = {switch: "1", "DS4_LANE_XQ": flag}
        result = run([tmp / "build/iq-check"], settings)
        iq_probe(tmp, run, settings)
        if not queue:
            signs.linked(tmp, run, settings)
            choices.linked(tmp, env, settings, compare_avx2=True)
        rows = [list(map(int, row)) for row in csv.reader(result.splitlines())]
        require([r[0] for r in rows] == [19, 16], "unexpected native formats")
        for td, cases, slots, values, saved in rows:
            # Only the three 15-worker batches per format select the ready queue.
            require(cases == 9 and slots == 129 and values == slots*5120 and saved == (3*4 if queue else cases*4*28),
                    "incomplete native comparisons")
            writer.writerow([mode, td, cases, slots, values, saved])
    report = output.getvalue()
    if not emit:
        name = "maya-queue169-native.csv" if queue else "maya-cpu-native.csv"
        require(report == (DATA / name).read_text(), "native counter regression")
    print(report, end="")


def check_host(args):
    with tempfile.TemporaryDirectory(prefix="maya-cpu-") as work:
        tmp = Path(work).resolve()
        require(TOOLS.parent not in tmp.parents, "set TMPDIR outside the checkout")
        env = {k: v for k, v in os.environ.items()
               if k != "GFX906_TEST_CAP268" and not k.startswith(("DS4_", "MAYA_", "GIT_"))}
        env.update(TMPDIR=str(tmp), GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1",
                   GIT_CEILING_DIRECTORIES=str(tmp.parent), GIT_NO_LAZY_FETCH="1",
                   GIT_ALLOW_PROTOCOL="file", LC_ALL="C")

        def run(cmd, extra=None, expected_stderr=""):
            p = subprocess.run(cmd, cwd=tmp, env={**env, **(extra or {})}, capture_output=True,
                               text=True, timeout=120)
            if p.returncode or p.stderr != expected_stderr:
                # Keep diagnostics from external lab trees private.
                errors = [line.split("error: ", 1)[-1] for line in p.stderr.splitlines() if "error: " in line]
                if args.maya and p.stderr:
                    print(p.stderr[-3000:], file=sys.stderr)
                raise ValueError(f"{Path(cmd[0]).name} failed, exit {p.returncode}, "
                                 f"{len(errors)} compiler errors, {len(p.stderr.splitlines())} diagnostics")
            return p.stdout

        if args.maya:
            base, headers = public_tree(tmp, args.maya, env, bool(args.native))
        else:
            base, headers = args.base, args.headers
        prepare(tmp, base, headers, run, args.sanitize == "thread")
        if args.native:
            return native_check(tmp, args.native, run, env, args.emit)
        flags = ["-O2"]
        if args.sanitize:
            flags = ["-O1", "-fno-omit-frame-pointer", "-fsanitize=" + args.sanitize]
        exe = tmp / "host"
        run([os.getenv("CXX", "c++"), "-std=c++20", "-pthread", "-Wall", "-Wextra", "-Werror",
             *flags, "-I", tmp, TOOLS / "maya_cpu_offline.cpp", "-o", exe])
        output = io.StringIO()
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow("mode,cases,fused_cases,fused_entries,fused_slots,original_jobs,variant_jobs,"
                        "original_gu_calls,variant_gu_calls,original_quant_calls,variant_quant_calls".split(","))
        for flag in (None, "", "0", "01", "11", "-1", "1 "):
            opts = {} if flag is None else {"DS4_TEST_CPU_HBLOCK": flag}
            run([exe, "off"], opts)
        print("7 disabled or malformed flag controls passed", file=sys.stderr)
        # A separate, deliberately invalid token index exercises the original fallback.
        # Both independent flow checks must catch the unprepared input on their first call.
        run([exe, "out_of_window"], {"DS4_TEST_CPU_HBLOCK": "1", "DS4_CPU_FLOW_CHECK": "1",
                                   "DS4_LANE_XQ": "1"},
            "ds4: CPU flow check (iq): 1 calls, 1 differed\n" * 2)
        print("Out-of-window negative control reproduced in both routines", file=sys.stderr)
        for mode, settings in [
            ("queued", {"DS4_LANE_XQ": "1"}),
            ("serial", {}),
            ("parallel", {"DS4_LANE_PAR_QUANT": "1"}),
            ("steps", {"DS4_CPU_FLOW": "0", "DS4_LANE_XQ": "1"}),
            ("small_bands", {"DS4_LANE_JOBS": "64"}),
            ("flow_check", {"DS4_CPU_FLOW_CHECK": "1", "DS4_LANE_XQ": "1"}),
        ]:
            response = run([exe, mode], {"DS4_TEST_CPU_HBLOCK": "1", **settings})
            counts = list(map(int, response.split()))
            require(len(counts) == 10 and counts[0] > 0, "missing counters")
            writer.writerow([mode, *counts])
        report = output.getvalue()
        if not args.emit:
            require(report == (DATA / "maya-cpu-offline.csv").read_text(), "host counter regression")
        print(report, end="")


def row_cost():
    for r in budgets():
        if r["name"].startswith("131 "):
            print("{name}  {rows} rows  CPU {cpu:.2f}  wait {wait:.2f}  effective {actual:.2f}  "
                  "target30 {target30:.2f} ms/row".format(**r), file=sys.stderr)
    with (DATA / "maya-retention.csv").open() as f:
        group = [r for r in csv.DictReader(f) if r["method"] == "fixed_order"]
    require([int(r["layer"]) for r in group] == list(range(40)) and
            {int(r["rows"]) for r in group} == {6255}, "unexpected replay geometry")
    counts = [int(r["host"]) - int(r["pulls"]) for r in group]
    # At most three distinct CPU experts per ineligible layer-window, assuming 15 workers
    # and otherwise eligible configurations. One expert may span multiple entries.
    lower = sum(max(0, n - 3 * 1815) for n in counts)
    print(f"Replay only: {sum(counts)} CPU groups, at least {lower} in batches of >=4 entries, "
          f">= {28*lower} fewer pool jobs across 6255 rows under the stated assumptions", file=sys.stderr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", nargs="?", type=Path, help="unmodified rank-131 ds4_model.cu")
    parser.add_argument("headers", nargs="?", type=Path, help="matching Maya src/ds4 directory")
    parser.add_argument("--maya", type=Path, help="rebuild public rank 131 from this local Maya Git repo")
    parser.add_argument("--native", type=Path, help="link real CPU kernels with ggml from this llama.cpp repo")
    parser.add_argument("--sanitize", choices=["address,undefined", "thread"])
    parser.add_argument("--emit", action="store_true", help="show fresh counters without CSV comparison")
    args = parser.parse_args()
    if (args.maya and (args.base or args.headers)) or (not args.maya and not (args.base and args.headers)):
        parser.error("specify --maya REPO or both BASE and HEADERS")
    if args.native and (not args.maya or args.sanitize):
        parser.error("--native requires --maya and does not use mock-operator sanitizers")
    try:
        check_host(args)
        row_cost()
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        sys.exit(str(error) if isinstance(error, ValueError) else type(error).__name__)
