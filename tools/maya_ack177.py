#!/usr/bin/env python3
"""Verify mapped PCIe fetch with delayed reader acknowledgment, on CPU only."""
import argparse
import hashlib
from pathlib import Path
import re
import subprocess as sp
import sys
import tempfile

sys.dont_write_bytecode = True
from maya_cache_replay import require
from maya_cpu_offline import TOOLS, public_tree, slice_code
from maya_fetch_isa import SHA
from maya_hip_build import build_env
from maya_point167 import METRICS

PATCH = TOOLS / "maya-ack177.patch"
MARK = re.compile(r'ds4: ack177 on=([01]) launches=(\d{1,15}) selected=(\d{1,15})')


def coverage(lines, active):
    launched = selected = 0
    for line in lines:
        require(not line.startswith(("ds4: PCIe lane: the device's pull", 'ds4: PCIe lane: reading a streamed',
                                     'ds4: rank131 table rejected')) and
                not (line.startswith('ds4 landing:') and 'MISMATCH' in line), 'pull or landing error')
        if not line.startswith("ds4: ack177"):
            continue
        m = MARK.fullmatch(line.rstrip('\r\n'))
        require(m and int(m[1]) == active, "wrong or missing control setting")
        n, eligible = map(int, m.groups()[1:])
        require(n == (1 if not launched else 256 if launched == 1 else launched+256), "launch sequence")
        require(0 <= eligible - selected <= active*(n - launched), "invalid mode selection count")
        launched, selected = n, eligible
    require(launched >= 256 and bool(selected) == active, "missing launch coverage")
    return launched, selected


def fetch_records(tool, co):
    addr, start, length = (int(x, 16) for x in re.search(
        r'\] \.text\s+PROGBITS\s+(\w+) (\w+) (\w+)', tool('llvm-readelf', '-WS', co)).groups())
    code = co.read_bytes()[start:start+length]
    records = {}
    for location, size, name in re.findall(r'^(\w+) (\w+) T (\S+)$', tool('llvm-nm', '-S', co), re.M):
        pos, n = int(location,16)-addr, int(size,16)
        require(0 <= pos < pos+n <= length and name not in records, "device text extent")
        records[name] = dict(sha256=hashlib.sha256(code[pos:pos+n]).hexdigest(), text_bytes=n)
    for chunk in tool('llvm-readobj', '--notes', co).split('  - .args:')[1:]:
        fields = dict(re.findall(r'^    \.(\w+):\s+(\S+)', chunk, re.M))
        name = fields['name']
        if 'stream_fetch_kernel' in name:
            require(fields['wavefront_size'] == '64' and fields['max_flat_workgroup_size'] == '256',
                    "launch geometry")
            record = records[name]
            record.update({k:int(fields[k]) for k in METRICS})
            require(record['group_segment_fixed_size'] == 704 and record['private_segment_fixed_size'] ==
                    record['sgpr_spill_count'] == record['vgpr_spill_count'] == 0, "fetch workspace")
        else:
            require(name in records, "missing model kernel")
            records[name].update({k:int(fields[k]) for k in METRICS})
    return records


def verify_images(root, cc, env, original, candidate, left, right):
    def tool(name, *args):
        return sp.check_output([cc.with_name(name), *args], env=env, text=True, cwd=root)
    pairs = [(a, b) for a, b in zip(left, right, strict=True) if a != b]
    paths = [root / (p.name + '.fetch.co') for p in (original, candidate)]
    require(pairs == [tuple(hashlib.sha256(p.read_bytes()).hexdigest() for p in paths)],
            "changed a device image outside the fetch translation unit")
    a,b = (fetch_records(tool, path) for path in paths)
    require(a.keys() == b.keys(), "changed device symbol set")
    key, = [k for k in a if 'stream_fetch_kernel' in k]
    require(a[key]['sha256'] != b[key]['sha256'] and
            a[key]['kernarg_segment_size'] == b[key]['kernarg_segment_size'], "fetch entry point")
    other = [k for k in a if k != key and a[k] != b[k]]
    print("control", a[key], candidate.name, b[key], file=sys.stderr)
    print("other changed symbols", len(other), [k[:65] for k in other[:5]], file=sys.stderr)
    require(not other, "review other changed model kernels")
    print(f"PASS  32 exact images, {len(a)-1} other model symbols unchanged, same fetch ABI", file=sys.stderr)


def kernel(text):
    """Turn polls and barriers in the actual kernel into deterministic coroutine yields."""
    start = text.index("    __shared__ unsigned long long s_src")
    end = text.index("\n}\n\ninline void stream_fetch(", start)
    body = text[start:end]
    local = body[:body.index("    const int tid")]
    require(local.count("__shared__") == 2, "unexpected shared declarations")
    return body[len(local):].replace("pull_nap();", "co_yield -1;").replace("__syncthreads();",
                                                                          "co_yield __LINE__;")


def extract(tmp, path, headers, env):
    pcie = headers/"ds4_pcie.cuh"
    old = path.read_text(), pcie.read_text()
    require(hashlib.sha256(pcie.read_bytes()).hexdigest() == SHA, "review PCIe code")
    cmd = ["git", "apply", "--no-index", "--whitespace=error"]
    sp.run([*cmd, PATCH], cwd=tmp/"maya", env=env, check=True)
    model, text = path.read_text(), pcie.read_text()
    sp.run([*cmd, "-R", PATCH], cwd=tmp/"maya", env=env, check=True)
    require(old == (path.read_text(), pcie.read_text()), "patch reversal")
    require(model.count("copy177(l, LD, lc, &wp == &wplan && wp.async)") == 2 and
            text.count("stride, m, copy,") == 2 and
            "pcie::stream_fetch(ln_cal_pull, seq, D.cflag, D.vram, D.stride, lane_mats(l), !D.direct," in model,
            "unexpected launches")
    for start, end in (("    void lane_publish(", "    // expert e of layer l in RAM now"),
                       ("    void lane_copy(", "    void lane_publish(")):
        require(slice_code(model, start, end) == slice_code(old[0], start, end), "host publication changed")
    structs = slice_code(text, "constexpr int kPullEnt", "// the device's clock in ns")
    require(structs in old[1], "mapped memory layout changed")
    (tmp/"layout.inc").write_text(structs)
    (tmp/"kernel.inc").write_text(kernel(text))
    (tmp/"base.inc").write_text(kernel(old[1]))
    gate = slice_code(model, "    bool armed177 =", "    int lane_class(")
    init = slice_code(model, "                    C.ack177 =", "\n#endif")
    drain = slice_code(model, "        if (armed177 && ln_pool", "\n#endif")
    (tmp/"launch.inc").write_text("#if DS4_TEST_ACK177 == 1\n"+gate+
        "    void start() { auto& C = ln_cls[0];\n"+init+"\n    }\n    void drain() {\n"+drain+"\n    }\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--maya", type=Path)
    source.add_argument("--log", type=Path)
    parser.add_argument("--control", action="store_true")
    parser.add_argument("--sanitize", action="store_true")
    parser.add_argument("--cxx", default="c++")
    opt = parser.parse_args()
    if opt.log:
        require(not opt.sanitize, "sanitizers need --maya")
        with opt.log.open(errors="replace") as stream:
            launches, active = coverage(stream, not opt.control)
        print("reported launches", launches, "mode 2", active)
        return
    require(not opt.control, "--control needs --log")
    with tempfile.TemporaryDirectory() as name:
        tmp = Path(name).resolve()
        env = build_env(tmp)
        path, headers = public_tree(tmp,opt.maya.resolve(),env,False)
        extract(tmp,path,headers,env)
        flags = ["-O1","-fsanitize=address,undefined","-fno-sanitize-recover=all",
                 "-fno-omit-frame-pointer"] if opt.sanitize else ["-O2"]
        exe = tmp/"ack"
        sp.run([opt.cxx,"-std=c++20","-Wall","-Wextra","-Werror",*flags,"-I",tmp,
                TOOLS/"maya_ack177.cpp","-o",exe],cwd=tmp,env=env,check=True)
        for enabled in (False,True):
            proc = sp.run([exe], cwd=tmp, env=dict(env, DS4_TEST_ACK177=str(int(enabled)),
                          DS4_TEST_ACK177_AUDIT="1", DS4_STREAM_TOKEN_AB="0"),
                          check=True, text=True, capture_output=True, timeout=90)
            require(coverage(proc.stderr.splitlines(), enabled) == (256, 256*enabled), "audit coverage")
            print(proc.stdout.strip())


if __name__ == "__main__":
    main()
