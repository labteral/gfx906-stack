"""Compile the real Maya cache decisions into a CPU-only, in-memory replay."""
import argparse
import csv
import hashlib
import io
import os
import random
import struct
import statistics
import subprocess as sp
import sys
import tempfile
from collections import Counter
from pathlib import Path

from maya_cache_replay import IQ2, LAYERS, read_trace, replay_layer, require
from maya_cpu_offline import BASE, TOOLS, public_tree, slice_code
from maya_policy import STRIDE, balance, ranking, shortlists, size
from maya_policy_replay import LAYERS_CSV, Work, load
from maya_retention import CUT, features, forecast

PATCH = TOOLS / "maya-vote138.patch"
PCIE = "569e41d1144707e2db601e9516fb14489f0a09dfcf8864bc9e9d9b5347c59a05"
FIELDS = ("host", "pulls", "admissions", "cpu_picks")


CONTROL = "8ca0c233f0ef29619d04027c2acd0be96cae3833"
CONTROL_SHA = "92a573fe1da1c5ab59c157f80c3fb16a19d7ceb49b21562e17f6e232ab722719"
OUT = LAYERS_CSV.with_name("maya-vote138-cpu.csv")


def extract(tmp, path, headers, env, sanitize, timing, *, admission=False):
    src = path.read_bytes()
    pcie = (headers / "ds4_pcie.hpp").read_bytes()
    require(hashlib.sha256(pcie).hexdigest() == PCIE, "wrong PCIe header")
    cmd = ["git", "apply", "--no-index", "--whitespace=error"]
    for switches in (["--check"], []):
        sp.run(cmd + switches + [PATCH], cwd=path.parents[2], env=env, check=True)
    s = path.read_text()
    for switches in (["--reverse", "--check"], ["--reverse"]):
        sp.run(cmd + switches + [PATCH], cwd=path.parents[2], env=env, check=True)
    require(path.read_bytes() == src, "reverse mismatch")
    require(s.count("int64_t x = l.hits123(") == 2 and s.count("l.hits123(") == 6 and
            s.count('#include "maya_policy_cpu.hpp"') == 1, "wrong scoring calls")
    print("vote138 round trip OK, patched model SHA-256", hashlib.sha256(s.encode()).hexdigest(),
          file=sys.stderr)
    parts = {
        "lookup": slice_code(s, "    std::vector<uint32_t> seen123;", "    std::vector<unsigned> rc_stamp;"),
        "gate": slice_code(s, "        const char* setting138 =", "        unsigned next = 1;"),
        "serve": slice_code(s, "                LaneTake lt;\n                // Record each trunk layer",
                            "                std::sort(picks.begin(), picks.end());"),
        "order": slice_code(s, "        // the window's distinct experts: (tokens, expert)", "        const pcie::Costs& k ="),
        "land": slice_code(s, "    unsigned long long land_dst(", "    // (serve_lane, a verify window"),
        "allowed": slice_code(pcie.decode(), "inline bool land_allowed(", "\n}\n") + "\n}\n"
    }
    if timing:
        # Keep the older implementation out of the serving build. In timing mode
        # only, instantiate the same service code with either predictor type.
        ref = sp.check_output(["git", "-C", TOOLS.parent, "show", CONTROL + ":tools/maya_policy_cpu.hpp"], env=env)
        require(hashlib.sha256(ref).hexdigest() == CONTROL_SHA, "reference scoring header")
        (tmp/"reference.inc").write_bytes(ref.replace(b"namespace gfx906_vote", b"namespace reference_vote"))
        for k in ("serve", "gate"):
            require(parts[k].count("gfx906_vote::Stream") == 1, "unexpected service references")
            parts[k] = parts[k].replace("gfx906_vote::Stream", "Predictor")
    for key, code in parts.items():
        (tmp/f"{key}.inc").write_text(code)
    exe = tmp/"replay"
    flags = ["-O3"] if not sanitize else ["-O1", "-fsanitize=address,undefined",
                                         "-fno-sanitize-recover=all", "-fno-omit-frame-pointer"]
    if timing:
        flags.append("-DCOMPARE_VOTES")
    driver = "maya_admit172.cpp" if admission else "maya_vote138.cpp"
    sp.run([os.environ.get("CXX", "c++"), "-std=c++20", "-Wall", "-Wextra", "-Werror",
            *flags, "-I", tmp, TOOLS/driver, "-o", exe], cwd=tmp, env=env, check=True)
    return exe


def synthetic():
    rng = random.Random(138)
    initial = [tuple(range(3+i % 27)) for i in range(LAYERS)]
    groups = [[] for _ in initial]
    for w in range(72):
        n = (1, 2, 1, 3, 5, 6, 8, 16)[w % 8]
        for layer, g in enumerate(groups):
            # Include groups which hit entirely and ties in every lane.
            ids = [e for _ in range(n) for e in rng.sample(range(6 if w % 9 < 2 else 30+layer), 6)]
            g.append((n, Counter(ids), 0))
    return initial, groups


def payload(initial, groups, slots, table):
    out = io.BytesIO()
    out.write(struct.pack("<H", len(groups[0])))
    for i, ids in enumerate(initial):
        out.write(struct.pack("<3H", slots[i], ids[0], size(i) == IQ2))
    out.write(struct.pack("<H", bool(table)))
    out.write(table)
    for window in zip(*groups, strict=True):
        width = window[0][0]
        out.write(struct.pack("<H", width))
        for n, counts, _ in window:
            require(1 <= n == width <= 16 and max(counts.values()) <= n and sum(counts.values()) == 6*n,
                    "invalid picks")
            # Pack each distinct expert's repeated uses into different rows. A single
            # row preserves router order. For wider windows only multiplicity and
            # membership enter the extracted code. No original token data is needed.
            expanded = list(counts.elements())
            for i in range(n):
                out.write(struct.pack("<6H", *expanded[i::n]))
    return out.getvalue()


class Decisions(Work):
    """Observe the Python oracle. Keep all identifiers in process memory or the anonymous pipe."""

    def __init__(self, windows, blob):
        super().__init__(windows, blob)
        self.plans = []
        self.after = []

    def predict(self, t, cache, static, past):
        super().predict(t, cache, static, past)
        if t:
            self.after.append(sorted(cache))
        # The keys view follows the final landing even when there is no next visit.
        self.cache = cache

    def score(self, candidates, planned):
        super().score(candidates, planned)
        self.plans.append(candidates[:planned])


def reference(initial, groups, slots, lists=None, fixed=None):
    expected, details = [], []
    for i, g in enumerate(groups):
        probe = Decisions(g, size(i))
        score = None
        if lists is not None:
            score = ranking(g, (row[i//STRIDE] for row in lists))
        elif fixed is not None:
            def score(t, e, f, last=None):
                return int(fixed[i][t, e]) + 512*f
        h, p, a = replay_layer(initial[i], g, size(i), "lfu", 32, True, slots[i],
                               probe=probe, retention=score, promote=score)
        expected.append((h, p, a, sum(row[3] for row in probe.groups.values())))
        probe.after.append(sorted(probe.cache))
        details.append(list(zip(probe.plans, probe.after, strict=True)))
    data = io.BytesIO()
    for window in zip(*details, strict=True):
        for plan, cached in window:
            for ids in (plan, cached):
                data.write(struct.pack(f"<{1+len(ids)}H", len(ids), *ids))
    return expected, data.getvalue()


def run(exe, env, buffer, flag, expected, label):
    settings = dict(env)
    if flag is not None:
        settings["DS4_TEST_VOTE138"] = flag
    proc = sp.run([exe, str(int(flag == "1"))], env=settings, cwd=exe.parent,
                  input=buffer, capture_output=True, timeout=120)
    if proc.returncode:
        # The fixture contains no text, model output or routing diagnostics.
        sys.stderr.write(proc.stderr.decode(errors="replace")[-2000:])
        raise ValueError(f"{label} exited with status {proc.returncode}")
    rows = [tuple(map(int, row.split(b","))) for row in proc.stdout.splitlines()]
    require(len(rows) == LAYERS and rows == expected, label + " layer mismatch")
    print(label, "host, pulls, admissions, CPU picks", *map(sum, zip(*rows)))


def time_checks(rows, detail):
    names = ("rank131", "reference", "packed")
    orders = ((0, 1, 2), (2, 1, 0), (1, 2, 0), (0, 2, 1), (2, 0, 1), (1, 0, 2))
    require(len(rows) == 36, "timing coverage")
    for i, row in enumerate(rows):
        rep, pos = divmod(i, 3)
        policy = names[orders[rep%6][pos]]
        require(int(row["round"]) == rep and int(row["position"]) == pos and row["policy"] == policy,
                "pass order")
        ref = [r for r in detail if r["policy"] == ("rank131" if policy == "rank131" else "votes")]
        require(len(ref) == 40 and int(row["windows"]) == CUT and int(row["rows"]) == 6255, "timing rows")
        require(all(int(row[key]) == sum(r[key] for r in ref) for key in FIELDS), "timing work")
        require(int(row["wall_ns"]) > 0 and int(row["cpu_ns"]) > 0, "missing timing")
    for metric in ("wall_ns", "cpu_ns"):
        samples = {k: [int(row[metric])/1000/CUT for row in rows if row["policy"] == k] for k in names}
        print(metric, "median us/window", {k: round(statistics.median(v), 2) for k,v in samples.items()},
              file=sys.stderr)
        for k in ("rank131", "reference"):
            delta = [v-c for v, c in zip(samples["packed"], samples[k])]
            change = [(v/c-1)*100 for v,c in zip(samples["packed"], samples[k])]
            print(f"packed vs {k}, median paired delta {statistics.median(delta)*CUT/6255:.2f} us/row, "
                  f"{statistics.median(change):+.2f}%, {sum(d < 0 for d in delta)} of 12 faster", file=sys.stderr)


def times(exe, env, buf, detail):
    result = sp.run([exe, "0", "timing"], env=env, input=buf, cwd=exe.parent,
                    capture_output=True, check=True, timeout=180)
    time_checks(list(csv.DictReader(io.StringIO(result.stdout.decode()))), detail)
    sys.stdout.buffer.write(result.stdout)


def test(exe, env, trace, timing):
    if not timing:
        simple(exe, env)
    if trace is None:
        return
    initial, windows, _ = read_trace(trace.read_bytes())
    groups = [g[CUT:] for g in windows]
    table = io.BytesIO()
    fixed = []
    for layer in windows:
        x = features(layer)
        fixed.append(forecast(x, x, fixed=True, output=table).astype("int32"))
    slots = [len(row)-1 for row in initial]
    detail = load(LAYERS_CSV)
    if timing:
        return times(exe, env, payload(initial, groups, slots, table.getvalue()), detail)
    lists = list(shortlists(groups))
    reserve = None
    for name in ("rank131", "votes", "rank131_even", "votes_even"):
        capacity = balance(slots) if name.endswith("_even") else slots
        selected = [r for r in detail if r["policy"] == name]
        require([r["slots"] for r in selected] == capacity, "slot budget")
        expected = [tuple(row[k] for k in FIELDS) for row in selected]
        voting = name.startswith("votes")
        counts, decisions = reference(initial, groups, capacity, lists if voting else None, fixed)
        require(counts == expected, "Python oracle regression")
        buf = payload(initial, groups, capacity, table.getvalue()) + decisions
        run(exe, env, buf, "1" if voting else "0", expected, name)
        if name == "votes":
            reserve = decisions
    # The candidate needs no coefficient file. Check both fallback choices.
    expected = [tuple(row[k] for k in FIELDS) for row in detail if row["policy"] == "votes"]
    run(exe, env, payload(initial, groups, slots, b"") + reserve, "1", expected, "votes without table")


def simple(exe, env):
    initial, groups = synthetic()
    slots = [len(row)-1 for row in initial]
    buf = payload(initial, groups, slots, b"")
    expected, decisions = reference(initial, groups, slots)
    for f in (None, "", "0", "01", "11", "-1", "1 "):
        run(exe, env, buf + decisions, f, expected, "synthetic off")
    expected, decisions = reference(initial, groups, slots, list(shortlists(groups)))
    run(exe, env, buf + decisions, "1", expected, "synthetic votes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--maya", type=Path, help="local Maya Git repo at the pinned revision")
    parser.add_argument("--lab", type=Path, help="optional lab rank 131 model source")
    parser.add_argument("--trace", type=Path, help="optional local route archive, requires NumPy")
    parser.add_argument("--sanitize", action="store_true")
    parser.add_argument("--timing", action="store_true", help="time the three replay paths, print CSV")
    args = parser.parse_args()
    if args.timing and (not args.trace or args.sanitize):
        parser.error("--timing requires --trace without --sanitize")
    if not args.maya:
        if args.trace or args.lab or args.sanitize:
            parser.error("--maya required to compile the native replay")
        with OUT.open() as f:
            time_checks(list(csv.DictReader(f)), load(LAYERS_CSV))
        return
    require(sys.byteorder == "little", "this test requires little endian")
    with tempfile.TemporaryDirectory() as work:
        tmp = Path(work).resolve()
        require(TOOLS.parent not in tmp.parents, "set TMPDIR outside checkout")
        env = {k: v for k, v in os.environ.items() if not k.startswith(("DS4_", "MAYA_", "GIT_"))}
        env.update(TMPDIR=str(tmp), GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1",
                   GIT_CEILING_DIRECTORIES=str(tmp.parent), GIT_NO_LAZY_FETCH="1",
                   GIT_ALLOW_PROTOCOL="file", LC_ALL="C")
        source, headers = public_tree(tmp, args.maya, env, False)
        if args.lab:
            raw = args.lab.read_bytes()
            require(hashlib.sha256(raw).hexdigest() == BASE, "wrong lab source")
            source.write_bytes(raw)
        exe = extract(tmp, source, headers, env, args.sanitize, args.timing)
        test(exe, env, args.trace, args.timing)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, ImportError, OSError, sp.SubprocessError) as error:
        sys.exit(str(error) if isinstance(error, ValueError) else type(error).__name__)
