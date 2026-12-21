#!/usr/bin/env python3
"""tgtid_scan.py - inventory of AMDGPU code objects and their target IDs.

Walks files/directories and, for every GPU code object found, records the
offload target ID (e.g. gfx906:sramecc+:xnack-) and decides whether it can be
loaded on each gfx906 variant:

  * sramecc- agents: Radeon VII (1002:66af) whose VBIOS is not matched by the amdgpu
    GFX-RAS quirk (part numbers D16406*/D36002* get GFX RAS forced on and then report
    sramecc+, e.g. 113-D3600200-105), MI50 with ECC off
  * Radeon Pro VII/MI50 (1002:66a1) -> agent ISA gfx906:sramecc+:xnack-

Handles:
  * raw AMDGPU ELF code objects (.hsaco/.co, e_machine=EM_AMDGPU): e_flags
  * clang offload bundles (uncompressed "__CLANG_OFFLOAD_BUNDLE__" and
    compressed "CCOB"), standalone (.co/.hsaco/.fatbin) or embedded in the
    .hip_fatbin section of host ELF shared objects / executables
  * new offload driver (.llvm.offloading section) via llvm-objdump --offloading

Compressed bundles are listed with clang-offload-bundler (from ROCm).
Only stdlib python is needed.  Output: JSON lines (one per file) + markdown.

Rule applied (same as ROCr loader / HIP CLR code object selection):
  a code object for processor P with feature F in {any, unsupported} matches any
  agent of processor P; F '+' only matches agents with the feature on; F '-'
  only agents with the feature off.  A generic target (gfx9-generic) matches
  gfx906.  A bundle/file "loads" on an agent when at least one entry matches.
"""
import argparse, json, os, re, struct, subprocess, sys, tempfile

BUNDLER = os.environ.get("BUNDLER", "/opt/rocm/llvm/bin/clang-offload-bundler")
OBJDUMP = os.environ.get("OBJDUMP", "/opt/rocm/llvm/bin/llvm-objdump")
AGENTS = {"sramecc-": {"sramecc": "-", "xnack": "-"},   # e.g. a Radeon VII without the RAS quirk
          "sramecc+": {"sramecc": "+", "xnack": "-"}}   # Radeon Pro VII / MI50

# EF_AMDGPU_MACH values (subset + everything gfx9 generic-compatible)
MACH = {0x2c: "gfx900", 0x2d: "gfx902", 0x2e: "gfx904", 0x2f: "gfx906",
        0x30: "gfx908", 0x31: "gfx909", 0x3f: "gfx90a", 0x32: "gfx90c",
        0x4c: "gfx942", 0x4f: "gfx950", 0x33: "gfx1010", 0x36: "gfx1030",
        0x41: "gfx1100", 0x48: "gfx1200", 0x4e: "gfx1201", 0x51: "gfx9-generic",
        0x52: "gfx10-1-generic", 0x53: "gfx10-3-generic", 0x54: "gfx11-generic",
        0x59: "gfx12-generic", 0x5f: "gfx9-4-generic"}
GFX906_COMPAT = {"gfx906", "gfx9-generic"}


def parse_tid(tid):
    """'gfx906:sramecc+:xnack-' -> ('gfx906', {'sramecc':'+','xnack':'-'})"""
    parts = tid.split(":")
    feats = {}
    for p in parts[1:]:
        if p and p[-1] in "+-":
            feats[p[:-1]] = p[-1]
    return parts[0], feats


def matches(proc, feats, agent):
    if proc not in GFX906_COMPAT:
        return False
    for k, v in feats.items():
        if v in "+-" and AGENTS[agent].get(k, "-") != v:
            return False
    return True


def amdgpu_elf_target(buf):
    """Target ID of a raw AMDGPU ELF from e_flags + EI_ABIVERSION."""
    if buf[:4] != b"\x7fELF" or len(buf) < 64:
        return None
    e_machine = struct.unpack_from("<H", buf, 18)[0]
    if e_machine != 224:
        return None
    abiver = buf[8]
    e_flags = struct.unpack_from("<I", buf, 48)[0]
    proc = MACH.get(e_flags & 0xff, "mach0x%x" % (e_flags & 0xff))
    cov = {0: 2, 1: 3, 2: 4, 3: 5, 4: 6}.get(abiver, abiver)
    feats = {}
    if cov == 3:
        feats["sramecc"] = "+" if e_flags & 0x200 else "-"
        feats["xnack"] = "+" if e_flags & 0x100 else "-"
    elif cov in (4, 5, 6):
        x = e_flags & 0x300
        s = e_flags & 0xc00
        feats["xnack"] = {0: "unsupported", 0x100: "any", 0x200: "-", 0x300: "+"}[x]
        feats["sramecc"] = {0: "unsupported", 0x400: "any", 0x800: "-", 0xc00: "+"}[s]
    tid = proc + "".join(":%s%s" % (k, v) for k, v in sorted(feats.items()) if v in "+-")
    return {"tid": tid, "proc": proc, "feats": feats, "cov": cov}


def elf_sections(buf):
    if buf[:4] != b"\x7fELF" or buf[4] != 2:
        return {}
    e_shoff = struct.unpack_from("<Q", buf, 40)[0]
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", buf, 58)
    if e_shoff == 0 or e_shoff + e_shnum * e_shentsize > len(buf):
        return {}
    secs = []
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        name, typ, flags, addr, offset, size = struct.unpack_from("<IIQQQQ", buf, off)
        secs.append((name, typ, offset, size))
    stro = secs[e_shstrndx][2]
    out = {}
    for name, typ, offset, size in secs:
        end = buf.index(b"\0", stro + name)
        out[buf[stro + name:end].decode(errors="replace")] = (offset, size, typ)
    return out


def bundler_list(blob):
    with tempfile.NamedTemporaryFile(suffix=".bundle") as f:
        f.write(blob)
        f.flush()
        r = subprocess.run([BUNDLER, "--list", "--type=o", "--input=" + f.name],
                           capture_output=True, text=True)
    if r.returncode != 0:
        return None, r.stderr.strip()[:300]
    return [l.strip() for l in r.stdout.splitlines() if l.strip()], None


def bundler_extract(blob, entry):
    with tempfile.TemporaryDirectory() as d:
        i = os.path.join(d, "in"); o = os.path.join(d, "out")
        open(i, "wb").write(blob)
        r = subprocess.run([BUNDLER, "--unbundle", "--type=o", "--input=" + i,
                            "--output=" + o, "--targets=" + entry], capture_output=True)
        if r.returncode != 0 or not os.path.exists(o):
            return None
        return open(o, "rb").read()


def split_bundles(data):
    """Find bundle blobs in a byte string (a .hip_fatbin section or a file)."""
    out = []
    pos = 0
    n = len(data)
    while pos < n:
        a = data.find(b"__CLANG_OFFLOAD_BUNDLE__", pos)
        c = data.find(b"CCOB", pos)
        cands = [x for x in (a, c) if x >= 0]
        if not cands:
            break
        s = min(cands)
        if s == a:
            try:
                num = struct.unpack_from("<Q", data, s + 24)[0]
                if num == 0 or num > 4096:
                    pos = s + 24; continue
                p = s + 32; end = p
                for _ in range(num):
                    off, size, idl = struct.unpack_from("<QQQ", data, p)
                    p += 24 + idl
                    end = max(end, s + off + size)
                out.append(("plain", data[s:end]))
                pos = max(end, s + 24)
            except struct.error:
                break
        else:
            ver, meth = struct.unpack_from("<HH", data, s + 4)
            if ver == 1:
                # v1 has no total size: take rest up to next magic
                nxt = [x for x in (data.find(b"CCOB", s + 4), data.find(b"__CLANG_OFFLOAD_BUNDLE__", s + 4)) if x >= 0]
                end = min(nxt) if nxt else n
            elif ver == 2:
                total = struct.unpack_from("<I", data, s + 8)[0]; end = s + total
            elif ver == 3:
                total = struct.unpack_from("<Q", data, s + 8)[0]; end = s + total
            else:
                pos = s + 4; continue
            if end <= s or end > n:
                pos = s + 4; continue
            out.append(("ccob-v%d-%s" % (ver, "zstd" if meth == 1 else "zlib"), data[s:end]))
            pos = end
    return out


def entry_target(eid):
    # hipv4-amdgcn-amd-amdhsa--gfx906:sramecc+:xnack-  /  hip-amdgcn-amd-amdhsa-gfx906
    m = re.match(r"^(hipv4|hip|openmp|hipv5)-amdgcn-amd-amdhsa-+(.*)$", eid)
    return m.group(2) if m else None


def analyse_bundles(blobs, deep=False):
    res = []
    for kind, blob in blobs:
        entries, err = bundler_list(blob)
        rec = {"kind": kind, "size": len(blob)}
        if entries is None:
            rec["error"] = err
            res.append(rec); continue
        tids = []
        for e in entries:
            t = entry_target(e)
            if t is None:
                continue
            item = {"entry": e, "tid": t}
            if deep:  # cross-check with the embedded ELF e_flags
                co = bundler_extract(blob, e)
                if co:
                    item["elf"] = amdgpu_elf_target(co)
            tids.append(item)
        rec["targets"] = tids
        res.append(rec)
    return res


def verdict(target_lists):
    """target_lists: list (one per bundle/object) of target-ID strings."""
    v = {}
    for ag in AGENTS:
        ok = sum(1 for tl in target_lists if any(matches(*parse_tid(t), ag) for t in tl))
        v[ag] = "%d/%d" % (ok, len(target_lists))
    return v


def scan_file(path, deep=False):
    try:
        with open(path, "rb") as f:
            head = f.read(64)
            if not (head[:4] == b"\x7fELF" or head.startswith(b"__CLANG_OFFLOAD_BUNDLE__") or head[:4] == b"CCOB"):
                return None
            f.seek(0)
            buf = f.read()
    except OSError:
        return None
    rec = {"path": path, "size": len(buf)}
    t = amdgpu_elf_target(buf)
    if t:
        rec["type"] = "amdgpu-elf"; rec.update(t)
        rec["verdict"] = verdict([[t["tid"]]])
        return rec
    if head[:4] != b"\x7fELF":
        rec["type"] = "bundle-file"
        b = analyse_bundles(split_bundles(buf), deep)
    else:
        secs = elf_sections(buf)
        b = []
        if ".hip_fatbin" in secs:
            off, size, typ = secs[".hip_fatbin"]
            if typ != 8:  # not NOBITS
                b = analyse_bundles(split_bundles(buf[off:off + size]), deep)
            rec["type"] = "host-elf+hip_fatbin"
        if ".llvm.offloading" in secs:
            r = subprocess.run([OBJDUMP, "--offloading", path], capture_output=True, text=True)
            arch = re.findall(r"arch\s+(\S+)", r.stdout)
            rec["llvm_offloading"] = arch
            b.append({"kind": "llvm.offloading", "targets": [{"tid": a} for a in arch]})
            rec["type"] = rec.get("type", "host-elf") + "+llvm.offloading"
        if ".rocm_kpack_ref" in secs:
            off, size, typ = secs[".rocm_kpack_ref"]
            raw = buf[off:off + size]
            rec["kpack_ref"] = sorted({m.decode() for m in re.findall(rb"[\w./@-]+\.kpack", raw)})
            rec["type"] = "host-elf+kpack-ref"
            # device code lives in the external .kpack archive (see kpack_ls)
            rec["bundles"] = 0
            rec["verdict"] = {ag: "kpack" for ag in AGENTS}
            if not b:
                return rec
        if not b:
            return None
    rec["bundles"] = len(b)
    tl = [[x["tid"] for x in bb.get("targets", [])] for bb in b]
    rec["tids"] = sorted({t for l in tl for t in l if t.startswith("gfx")})
    rec["gfx906_tids"] = sorted({t for l in tl for t in l if parse_tid(t)[0] in GFX906_COMPAT})
    rec["errors"] = [bb["error"] for bb in b if "error" in bb][:3]
    # only bundles that carry *some* device code count
    tl = [l for l in tl if l]
    rec["verdict"] = verdict(tl)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--deep", action="store_true", help="extract each entry and cross-check e_flags")
    ap.add_argument("--jsonl", default="-")
    ap.add_argument("--label", default="")
    a = ap.parse_args()
    out = sys.stdout if a.jsonl == "-" else open(a.jsonl, "w")
    for p in a.paths:
        files = [p] if os.path.isfile(p) else [os.path.join(d, f) for d, _, fs in os.walk(p) for f in fs]
        for f in sorted(files):
            if os.path.islink(f) or not os.path.isfile(f):
                continue
            r = scan_file(f, a.deep)
            if r:
                r["label"] = a.label
                out.write(json.dumps(r) + "\n"); out.flush()


if __name__ == "__main__":
    main()
