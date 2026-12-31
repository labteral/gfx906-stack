#!/usr/bin/env python3
"""Check the two Strata verifier fixes offline, independently of the Q6_K head patch.

No arguments checks patch contents. --strata checks pinned sources and both patch
orders without a compiler. Add --inputs for strict Linux x86-64 object builds.
"""
import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess as sp
import sys
import tempfile

sys.dont_write_bytecode = True
import maya_hip_build as hip
import qwen4_head as head
from qwen4_hip_build import INCLUDE, SHIM, WINDOW
from qwen4_offline import ROOT, replace, require, run

PATCH = Path(__file__).with_suffix(".patch")
EXPERT = INCLUDE / "core/expert_source.hpp"
VERIFY = head.VERIFY
EDITS = {
    EXPERT: (b"int64_t reads() const { return reads_.load(std::memory_order_relaxed); }",
             b"int64_t reads() const override { return reads_.load(std::memory_order_relaxed); }"),
    VERIFY: (rb'0..%d\n", g.n_layers - 2);', rb'0..%lld\n", (long long) (g.n_layers - 2));'),
}


def check_patch(work, data):
    stats = run(work, ["git", "apply", "--no-index", "--numstat", "-"], data=data, stage="patch statistics")
    require(stats == "".join(f"1\t1\t{path}\n" for path in EDITS).encode(), "unexpected patch scope")
    changes = [line for line in data.splitlines() if line.startswith((b"+", b"-"))
               and not line.startswith((b"+++", b"---"))]
    for i, (old, new) in enumerate(EDITS.values()):
        removed, added = changes[2*i:2*i+2]
        require(removed.startswith(b"-") and added == b"+" + replace(removed[1:], old, new), "unexpected edit")
    print("PASS  two one-line fixes in expert_source.hpp and verify.cpp")


def compile_verify(work, env, cc, flags, trial, fixed):
    name = "trial" if trial else "control"
    obj = work / (name + ".o")
    deps = obj.with_suffix(".d")
    # Match the head build's two unrelated warning exclusions. Promote both
    # diagnostics under test in every build, including the negative controls.
    cmd = [cc, *flags, "-Wno-unused-value", "-Wno-deprecated-declarations", "-Werror=format",
           "-Werror=inconsistent-missing-override", "-MD", "-MF", deps, "-c", VERIFY, "-o", obj]
    result = sp.run(cmd, cwd=work, env=env, stderr=sp.PIPE, text=True)
    log = result.stderr
    if not fixed:
        expected = {(str(EXPERT), "1377", "inconsistent-missing-override"), (str(VERIFY), "1303", "format")}
        errors = re.findall(r"^([^\n:]+):(\d+):\d+: error: .* \[-Werror,-W([\w-]+)\]$", log, re.M)
        require(result.returncode == 1 and not obj.exists() and log.count("error:") == 2 and
                set(errors) == expected, f"{name} expected exactly the original two errors\n{log}")
        print(f"PASS  {name} without diagnostics patch fails on both expected errors")
        return

    require(result.returncode == 0 and not log.strip(), f"{name} strict compilation\n{log}")
    includes = deps.read_text()
    for path in (VERIFY, EXPERT, INCLUDE / "core/geometry.hpp", head.GEOMETRY, INCLUDE / "core/geometries/q4_lite.hpp",
                 head.API, WINDOW, SHIM, "hip/hip_runtime.h"):
        require(str(path) in includes, f"missing dependency {path}")
    elf = sp.check_output([cc.with_name("llvm-readobj"), "-h", obj], cwd=work, env=env, text=True)
    require("elf64-x86-64" in elf and "Relocatable" in elf, "expected x86-64 ELF object")
    refs = sp.check_output([cc.with_name("llvm-nm"), "-u", obj], cwd=work, env=env, text=True)
    require("native_mmvqEi" in refs and ("gfx906_verify_head_mmvqEi" in refs) == trial, "wrong head references")
    print(f"PASS  {name} with diagnostics patch compiles cleanly, full Linux x86-64 verifier")


def exercise(work, env, data, cc, flags):
    def diag(reverse=False):
        run(work, ["git", "apply", "--no-index", "--whitespace=error", *(["-R"] if reverse else []), "-"],
            data=data, stage=PATCH.name)

    def state():
        return {p: (work / p).read_bytes() for p in (EXPERT, VERIFY, head.API, head.MM)}

    def fixed(source):
        return {**source, **{p: replace(source[p], old, new) for p, (old, new) in EDITS.items()}}

    base = state()
    geometry = (work / INCLUDE / "core/geometry.hpp").read_text()
    require("int64_t n_layers =" in geometry and b"Verifier::init(const WeightTable& wt, const ModelGeometry& g,"
            in base[VERIFY], "layer type changed")
    require(b"virtual int64_t reads() const" in base[EXPERT] and
            b"class ArenaExpertSource : public ExpertSource" in base[EXPERT], "expert interface changed")

    # First apply head then diagnostics. Reversing both restores the pinned tree.
    if cc:
        compile_verify(work, env, cc, flags, trial=False, fixed=False)
    head.patch(work)
    trial = state()
    require(trial[EXPERT] == base[EXPERT] and b"gfx906_verify_head_mmvq(" in trial[VERIFY], "head patch")
    if cc:
        compile_verify(work, env, cc, flags, trial=True, fixed=False)
    diag()
    combined = state()
    require(combined == fixed(trial), "unexpected changes on top of head")
    if cc:
        compile_verify(work, env, cc, flags, trial=True, fixed=True)
    diag(reverse=True)
    require(state() == trial, "diagnostics reversal over head")
    head.patch(work, reverse=True)
    require(state() == base, "head-first round trip")

    # Now apply diagnostics first. Both orders must yield the exact same bytes.
    diag()
    control = fixed(base)
    require(state() == control, "unexpected standalone changes")
    if cc:
        compile_verify(work, env, cc, flags, trial=False, fixed=True)
    head.patch(work)
    require(state() == combined, "patch order affected source bytes")
    head.patch(work, reverse=True)
    require(state() == control, "head reversal over diagnostics")
    diag(reverse=True)
    require(state() == base, "diagnostics-first round trip")
    print("PASS  pinned Strata through 0067, both application and reversal orders, byte-exact restoration")


def verifier_cli(description, patch_file, check_data, exercise_verifier, *, extra_blobs=None):
    """Run a host-only verifier check in a disposable tree of pinned Strata sources."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--strata", type=Path, help="local Strata Git repository containing v0.2.31")
    parser.add_argument("--inputs", type=Path, help="nine cached build inputs for full verifier builds")
    parser.add_argument("--clang", default="clang++", help="LLVM 23 clang++ with sibling LLVM tools")
    opt = parser.parse_args()
    require(not opt.inputs or (opt.strata and opt.inputs.is_dir()), "--inputs needs --strata and a local cache")
    require(not opt.strata or (opt.strata / ".git").exists(), "expected a local Strata Git repository")
    parent = Path(tempfile.gettempdir()).resolve()
    for tree in (ROOT, opt.strata):
        require(not tree or not parent.is_relative_to(tree.resolve()), "set TMPDIR outside checkouts")
    with tempfile.TemporaryDirectory(prefix="qwen4-diag-", dir=parent) as name:
        tmp = Path(name)
        work = tmp / "project"
        work.mkdir()
        data = patch_file.read_bytes()
        check_data(work, data)
        if not opt.strata:
            return
        env = dict(PATH=os.environ["PATH"], LC_ALL="C", HOME=name, TMPDIR=name, XDG_CACHE_HOME=str(tmp / "cache"),
                   GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1", GIT_NO_LAZY_FETCH="1",
                   GIT_ALLOW_PROTOCOL="", GIT_OPTIONAL_LOCKS="0", GIT_NO_REPLACE_OBJECTS="1",
                   GIT_TERMINAL_PROMPT="0", GIT_INDEX_FILE=str(tmp / "unused-index"))
        head.restore(opt.strata.resolve(), work, env, extra_blobs=extra_blobs)
        cc, flags = None, None
        if opt.inputs:
            cc = Path(shutil.which(opt.clang) or opt.clang).absolute()
            version = sp.check_output([cc, "--version"], env=env, text=True).splitlines()[0]
            require("clang version 23." in version, "expected LLVM 23")
            root = hip.headers(tmp, opt.inputs.resolve(), env)
            _, flags = head.flags(root)
            print(f"PASS  cached input digests, {version}")
        exercise_verifier(work, env, data, cc, flags)


def main():
    verifier_cli(__doc__, PATCH, check_patch, exercise)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, sp.CalledProcessError) as exc:
        sys.exit(f"FAIL  {exc}")
