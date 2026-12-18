#!/usr/bin/env python3
"""retarget_sramecc.py - make gfx906 code objects built for `gfx906:sramecc+`
loadable on sramecc- agents (Radeon VII, MI50 with ECC off) by turning them
into feature-agnostic `gfx906` objects (SRAMECC = "any").

Why this is sound
-----------------
For gfx906 the only codegen effect of the SRAMECC feature is in LLVM
GCNSubtarget::d16PreservesUnusedBits():
    return hasD16LoadStore() && !TargetID.isSramEccOnOrAny();
i.e. with SRAMECC *on* or *any* the compiler does NOT assume that D16 loads
preserve the unused high 16 bits.  So code built for `sramecc+` makes exactly
the same assumption as feature-agnostic `gfx906` code, and is correct on both
variants; only the ELF header / bundle entry ID forbid loading it on sramecc-.
(The reverse - relabelling sramecc- code as any/+ - is NOT safe and refused.)
Step 2 of `test_retarget.sh` in this directory checks the claim empirically by
compiling the same sources for both targets and diffing the disassembly.

What is rewritten (in place, file size unchanged; a .orig backup is kept)
  * raw AMDGPU ELF (.hsaco/.co, Tensile code objects): e_flags SRAMECC field
    ON (0xc00) -> ANY (0x400) for EF_AMDGPU_MACH_AMDGCN_GFX906, COV4/5/6.
  * the NT_AMDGPU_METADATA note string "amdhsa.target" is left as is (the ROCr
    loader and comgr use e_flags); the target string is cosmetic.
  * clang offload bundles, uncompressed ("__CLANG_OFFLOAD_BUNDLE__"), standalone
    or inside a host ELF .hip_fatbin section: entry IDs `...gfx906:sramecc+:xnack-`
    -> `...gfx906:xnack-` (the header shrinks, code objects are addressed by
    absolute offset so they do not move) and the e_flags of each embedded object.
    If both a sramecc+ and a sramecc- entry exist the bundle is left alone.
  * compressed bundles (CCOB) are reported, not rewritten: rebuild those
    (see Dockerfile.rocblas-gfx906) or unbundle/rebundle offline.
Usage: retarget_sramecc.py [--dry-run] PATH...   (files or directories)
"""
import os, re, shutil, struct, sys

EM_AMDGPU = 224
MACH_GFX906 = 0x2f
MAGIC = b"__CLANG_OFFLOAD_BUNDLE__"
stats = {"elf_patched": 0, "bundle_entries_patched": 0, "ccob_skipped": 0, "files_changed": 0}


def patch_elf_inplace(buf, off):
    """Patch an AMDGPU ELF starting at buf[off]; returns True if changed."""
    if buf[off:off + 4] != b"\x7fELF":
        return False
    if struct.unpack_from("<H", buf, off + 18)[0] != EM_AMDGPU:
        return False
    abiver = buf[off + 8]
    fl = struct.unpack_from("<I", buf, off + 48)[0]
    if fl & 0xff != MACH_GFX906:
        return False
    if abiver < 2:   # COV2/COV3 cannot express "any"
        print("  WARN: COV%d gfx906 object cannot be made feature-agnostic; rebuild it" % (abiver + 2))
        return False
    s = fl & 0xc00
    if s == 0xc00:   # ON -> ANY
        struct.pack_into("<I", buf, off + 48, (fl & ~0xc00) | 0x400)
        stats["elf_patched"] += 1
        return True
    if s == 0x800:
        print("  NOTE: object is sramecc- (OFF); relabelling it would be unsafe, left alone")
    return False


def patch_bundle_inplace(buf, s):
    """Uncompressed bundle at buf[s]; returns (changed, end_offset)."""
    num = struct.unpack_from("<Q", buf, s + 24)[0]
    p = s + 32
    entries = []
    for _ in range(num):
        off, size, idl = struct.unpack_from("<QQQ", buf, p)
        eid = bytes(buf[p + 24:p + 24 + idl]).decode()
        entries.append([off, size, eid])
        p += 24 + idl
    hdr_end = p
    end = max([s + o + z for o, z, _ in entries] + [hdr_end])
    ids = [e[2] for e in entries]
    gfx = [i for i in ids if re.search(r"--gfx906(:|$)", i)]
    if any(":sramecc-" in i for i in gfx) or not any(":sramecc+" in i for i in gfx):
        return False, end   # already fine (or both variants present)
    changed = False
    for e in entries:
        if re.search(r"--gfx906:", e[2]) and ":sramecc+" in e[2]:
            e[2] = e[2].replace("sramecc+:", "").replace(":sramecc+", "")
            stats["bundle_entries_patched"] += 1
            changed = True
            patch_elf_inplace(buf, s + e[0])
    # rewrite the header (it can only get shorter); zero the slack
    q = s + 32
    for off, size, eid in entries:
        b = eid.encode()
        struct.pack_into("<QQQ", buf, q, off, size, len(b))
        buf[q + 24:q + 24 + len(b)] = b
        q += 24 + len(b)
    assert q <= hdr_end
    buf[q:hdr_end] = b"\0" * (hdr_end - q)
    return changed, end


def process(path, dry):
    with open(path, "rb") as f:
        head = f.read(64)
        if not (head[:4] == b"\x7fELF" or head.startswith(MAGIC) or head[:4] == b"CCOB"):
            return
        f.seek(0)
        buf = bytearray(f.read())
    orig = bytes(buf)
    changed = False
    if patch_elf_inplace(buf, 0):
        changed = True
    else:
        pos = 0
        while True:
            a = buf.find(MAGIC, pos)
            c = buf.find(b"CCOB", pos)
            if a < 0 and c < 0:
                break
            if c >= 0 and (a < 0 or c < a):
                ver = struct.unpack_from("<H", buf, c + 4)[0]
                if ver in (1, 2, 3):
                    stats["ccob_skipped"] += 1
                    print("  compressed bundle (CCOB v%d) at 0x%x: not rewritten - rebuild or rebundle uncompressed" % (ver, c))
                pos = c + 4
                continue
            try:
                ch, end = patch_bundle_inplace(buf, a)
            except (struct.error, UnicodeDecodeError, AssertionError):
                pos = a + len(MAGIC)
                continue
            changed |= ch
            pos = max(end, a + len(MAGIC))
    if changed and buf != orig:
        print("%s %s" % ("would patch" if dry else "patched", path))
        if not dry:
            if not os.path.exists(path + ".orig"):
                shutil.copy2(path, path + ".orig")
            with open(path, "r+b") as f:
                f.write(buf)
            stats["files_changed"] += 1


def main():
    args = sys.argv[1:]
    dry = "--dry-run" in args
    args = [a for a in args if a != "--dry-run"]
    if not args:
        print(__doc__); sys.exit(1)
    for p in args:
        files = [p] if os.path.isfile(p) else [os.path.join(d, f) for d, _, fs in os.walk(p) for f in fs]
        for f in sorted(files):
            if f.endswith(".orig") or os.path.islink(f) or not os.path.isfile(f):
                continue
            process(f, dry)
    print("summary: %s" % stats)


if __name__ == "__main__":
    main()
