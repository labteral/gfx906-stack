"""Offline checks for the optional serial Maya lookup diagnostic.

Apply maya-origin147.patch on a disposable rank-131 tree. Clean-rebuild ALL
users of SuffixDrafter with -DDS4_TEST_ORIGIN147=1 (changes class layout).
Only that build with the environment DS4_TEST_ORIGIN147=1 emits one numeric
stderr line per serial decode span after the end timestamp. Production builds
compile out the entire patch. The diagnostic build stores a source offset even
with reporting disabled. Reverse the patch and rebuild to remove it.

Use one session, no parallel traffic, no warmup lines. Reject valid=0 spans.
active=0 means lookup was disabled. For each of prompt, generation and cross,
w/v/a count windows, verified positions and accepted positions. Label the
verified prefix of the winning continuation, excluding the match and bonus.
Verified counts all positions sent, even rows beyond the first rejection.
Accepted counts the kept prefix, which can stop before a crossing.
In crossing windows cross_prompt_v/a give the prompt subset. Subtract these
from cross_v/a for the generated subset. Reconcile with DP rounds/lk_offered/
lk_kept. DSpark including suffix extensions is outside DP lookup. A tree
cannot establish a linear prefix. Acceptance precedes any stream stop.

Each resumed span has its own prompt including reused history and earlier
output. Prompt origin alone cannot identify files. The offset store runs
inside a timed lookup, so compare isolated, equally instrumented controls
with exact quality checks, round timings and matched energy windows.
Counts cannot predict time, energy or quality gains.
"""
import argparse
import os
from pathlib import Path
import subprocess as sp
import sys
import tempfile

sys.dont_write_bytecode = True
from maya_cpu_offline import LLAMA, TOOLS, public_tree, unpack
from maya_hip_build import build_env, headers, hip_flags

FLAG = "DS4_TEST_ORIGIN147"
DEFINE = "-D" + FLAG + "=1"
PREFIX = "maya ds4 serve: origin147 "
MAIN = "src/ds4/ds4_main.cpp"
SUFFIX = "src/spec/suffix_drafter.cpp"
HEADER = "include/maya/spec/suffix_drafter.hpp"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def expected(recovered):
    """Independent per-position oracle for the synthetic spans in the fixture."""
    def line(windows=(), active=1):
        bins = {name: [0, 0, 0] for name in ("prompt", "generation", "cross")}
        pv = pa = 0
        for width, kept, p in windows:
            sides = ["prompt" if i < p else "generation" for i in range(width)]
            name = sides[0] if len(set(sides)) == 1 else "cross"
            if name == "cross":
                pv += sides.count("prompt")
                pa += sides[:kept].count("prompt")
            bins[name][0] += 1
            bins[name][1] += width
            bins[name][2] += kept
        counts = " ".join(f"{key}_{k}={v}" for key, values in bins.items() for k, v in zip("wva", values))
        return f"{PREFIX}valid=1 active={active} {counts} cross_prompt_v={pv} cross_prompt_a={pa}\n"

    for v in range(1, 16):
        for p in range(v + 1):
            for a in range(v + 1):
                yield line([(v, a, p)])
    for window in [(4, 3, 2), (5, 1, 3), (1, 1, 0), (2, 1, 0), (2, 1, 2), (2, 2, 2 if recovered else 0)]:
        yield line([window])
    yield line([(3, 0, 3), (3, 0, 0)])
    yield from [line()] * 6
    yield from [line(active=0)] * 2
    yield from [PREFIX + "valid=0\n"] * 3


def fixture(root):
    """Compile the real round and observer sites with a deterministic host model."""
    src = (root / MAIN).read_text()
    serial = src[src.index("while (!multi)"):src.index("// ---- SEVERAL CONVERSATIONS")]
    start = serial.index("if (lk) lk->start(m.tokens());")
    record = serial.index("\n", serial.index("                dump_rows();"))
    totals = serial.index("const long long lk_w = ")
    report = serial.index("\n", serial.index("prof_line(s_dec, s);"))
    require(start < serial.index("lk->sfx.append(tok)") < serial.index("if (!round(") < record
            < serial.index("const double t2 =") < totals < report, "unexpected serial path")
    blocks = {
        "round": src[src.index("float dspark_cum_default()"):src.index("struct Req {")],
        "start": serial[start:serial.index("// STAT for the Monitor", start)],
        "record": serial[record:serial.index("            }\n            tok = got.back();", record)],
        "report": serial[totals:serial.index('std::printf("DP kept=', totals)]
                  + serial[report:serial.index("m.save_profile();", report)],
    }
    for key, body in blocks.items():
        (root / (key + ".inc")).write_text(body)


def check(opt, tmp):
    env = build_env(tmp)
    env["GIT_OPTIONAL_LOCKS"] = "0"
    _, ds = public_tree(tmp, opt.maya, env, True)
    root = ds.parents[1]
    cxx = [os.environ.get("CXX", "c++"), "-std=c++17", "-O2", "-Iinclude", "-iquote", ".", "-Werror=format"]
    if opt.sanitize:
        cxx.extend(["-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all"])
    cross = []
    if opt.inputs:
        # Never pass a missing directory to the shared helper's download mode.
        require(opt.inputs.is_dir(), "require local packages")
        sysroot = headers(tmp, opt.inputs, env)
        unpack(opt.llama, LLAMA, tmp / "llama", env, "ggml/include")
        _, prefix = hip_flags(opt.clang, sysroot)
        cross = [opt.clang, *prefix, "-x", "c++", "-march=broadwell", "-ffp-contract=off",
                 "-D__HIP_PLATFORM_AMD__=1", "-DMAYA_NATIVE_EXPERTS=1", "-I../llama/ggml/include",
                 "-I" + str(sysroot / "opt/rocm-7.2.4/include"), "-Werror=format"]

    def run(*cmd, settings=env):
        return sp.run(cmd, check=True, cwd=root, env=settings, capture_output=True)

    def apply(label, reverse=False):
        run("git", "apply", "--no-index", "--whitespace=error", *(["-R"] if reverse else []),
            TOOLS / ("maya-" + label + ".patch"))

    def snapshot():
        return [(root / f).read_bytes() for f in (HEADER, SUFFIX, MAIN)]

    def objects(enabled):
        result = []
        for source in (MAIN, SUFFIX):
            obj = tmp / "test.o"
            run(*cross, *([DEFINE] if enabled else []), "-c", source, "-o", obj)
            raw = obj.read_bytes()
            require(raw[:4] == b"\x7fELF" and raw[18:20] == b"\x3e\x00", "expected x86-64 objects")
            if source == MAIN:
                require((PREFIX.encode() in raw) == enabled, "diagnostic build switch")
            result.append(raw)
        return result

    def host(anchor, enabled):
        flags = (["-DWITH_ANCHOR"] if anchor else []) + ([DEFINE] if enabled else [])
        exe = tmp / "host"
        run(*cxx, *flags, TOOLS / "maya_origin147.cpp", SUFFIX, "src/spec/draft_policy.cpp", "-o", exe)
        for recovered in ([False, True] if anchor else [False]):
            for flag in ([None, "", "0", "11", "-1", "1"] if enabled else ["1"]):
                opts = dict(env, DS4_SFX_EXT="1", DS4_TEST_ANCHOR135=str(int(recovered)))
                if flag is not None:
                    opts[FLAG] = flag
                proc = run(exe, *(["anchor"] if recovered else []), settings=opts)
                want = "".join(expected(recovered)).encode() if enabled and flag == "1" else b""
                require(not proc.stdout and proc.stderr == want, "unexpected output or origin counts")

    base = snapshot()
    for extra in ([], ["rounds142"], ["anchor135", "rounds142"]):
        for label in extra:
            apply(label)
        before = snapshot()
        anchor = "anchor135" in extra
        fixture(root)
        original = objects(False) if cross else None
        host(anchor, False)
        apply("origin147")
        fixture(root)
        host(anchor, False)
        host(anchor, True)
        if cross:
            require(objects(False) == original, "production objects changed")
            objects(True)
        apply("origin147", reverse=True)
        require(snapshot() == before, "diagnostic reversal")
        for label in reversed(extra):
            apply(label, reverse=True)
        require(snapshot() == base, "composition reversal")
        status = "original/off/on, reversal" + (" and x86-64 object checks" if cross else "")
        print("PASS", "+".join(["rank131", *extra]), status, flush=True)
    print("PASS", sum(1 for _ in expected(False)), "synthetic serial spans per run")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--maya", required=True, type=Path, help="local Git tree with the pinned Maya commit")
    parser.add_argument("--sanitize", action="store_true", help="use host ASan and UBSan")
    parser.add_argument("--inputs", type=Path, help="optional local packages from maya_hip_inputs.csv")
    parser.add_argument("--llama", type=Path, help="pinned local header repository for --inputs")
    parser.add_argument("--clang", default="clang++", help="cross compiler for --inputs")
    opt = parser.parse_args()
    if bool(opt.inputs) != bool(opt.llama):
        parser.error("supply both --inputs and --llama for the offline cross-build")
    with tempfile.TemporaryDirectory(prefix="origin147-") as directory:
        check(opt, Path(directory))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, sp.SubprocessError) as exc:
        sys.exit("Origin check failed. " + (str(exc) if isinstance(exc, ValueError) else type(exc).__name__))
