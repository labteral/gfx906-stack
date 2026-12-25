#!/usr/bin/env python3
"""summarize_ci.py RESULTDIR -> SUMMARY.md (English, pandoc-friendly) on stdout."""
import collections, glob, os, re, sys

R = sys.argv[1]


ANSI = re.compile(r"\x1b\[[0-9;]*m")


def rd(name):
    p = os.path.join(R, name)
    return ANSI.sub("", open(p, errors="replace").read()) if os.path.exists(p) else ""


def kv(text):
    out = {}
    for l in text.splitlines():
        if "=" in l and not l.startswith("#"):
            k, v = l.split("=", 1)
            out[k.strip()] = v.strip()
    return out


print("# CI gfx906 - %s\n" % os.path.basename(R.rstrip("/")))
sha = rd("llama.sha").strip()
print("- llama.cpp: `%s`" % (sha or "?"))
h0, h1 = kv(rd("health-pre.txt")), kv(rd("health-post.txt"))
for k in sorted(h0):
    if k.endswith((".vbios", ".kfd_node", ".pcie_link")):
        print("- %s: %s" % (k, h0[k]))
print()

print("## GPU health\n")
print("| key | before | after |\n|---|---|---|")
for k in sorted(set(h0) | set(h1)):
    if re.search(r"ras_|temp_|power|sclk|klog\.|health_rc|WARN|ERROR", k):
        print("| %s | %s | %s |" % (k, h0.get(k, ""), h1.get(k, "")))
d = rd("klog-delta.txt").strip()
print("\nNew amdgpu/kfd lines in the kernel log during the run: %d\n" % (len(d.splitlines()) if d else 0))
if d:
    print("```\n%s\n```\n" % "\n".join(d.splitlines()[-15:]))

s = rd("rocm_smoke.txt")
smoke_rc = rd("smoke.rc").strip()
if s or smoke_rc:
    k = kv(s)
    print("## ROCm smoke test (rocm_smoke)\n")
    if smoke_rc and smoke_rc != "0":
        print("**FAILED or incomplete (exit %s)** — see smoke-build.txt, rocminfo.txt and rocm_smoke.txt.\n" % smoke_rc)
        for line in s.splitlines():
            if line.startswith("FAIL "):
                print("- `%s`" % line)
        print()
    print("| metric | value |\n|---|---|")
    for key in ["gcnArchName", "hbm_copy_GBps", "hbm_triad_GBps", "d2d_memcpy_GBps", "h2d_pinned_GBps", "d2h_pinned_GBps",
                "sgemm_4096_TFLOPS", "hgemm_4096_TFLOPS", "gemmex_f16f32_4096_TFLOPS", "smoke_failures"]:
        if key in k:
            print("| %s | %s |" % (key, k[key]))
    for l in s.splitlines():
        if l.startswith("check "):
            print("| %s | |" % l[6:])
    ag = re.findall(r"amdgcn-amd-amdhsa--(gfx906[^\s]*)", rd("rocminfo.txt"))
    print("\nrocminfo ISA: %s\n" % ", ".join(sorted(set(ag))))

for be in ("hip", "vulkan"):
    t = rd("tbo-%s.txt" % be)
    if not t:
        continue
    ok = len(re.findall(r": OK$", t, re.M))
    fails = [l.strip() for l in t.splitlines() if re.search(r": FAIL$", l)]
    crashed = [l for l in t.splitlines() if l.startswith("CHUNK_RC")]
    unsupported = len(re.findall(r": not supported", t))
    summ = re.findall(r"(\d+)/(\d+) tests passed", t)
    tp = sum(int(a) for a, b in summ); tt = sum(int(b) for a, b in summ)
    print("## test-backend-ops (%s)\n" % be)
    print("- OK cases: %d, FAIL: %d, not supported (skipped): %d, aborted chunks: %d; per-chunk summaries: %d/%d tests passed" % (ok, len(fails), unsupported, len(crashed), tp, tt))
    if fails:
        byop = collections.Counter(re.match(r"([A-Z_0-9]+)", f).group(1) if re.match(r"[A-Z_0-9]+", f) else "?" for f in fails)
        print("- FAIL per operation: " + ", ".join("%s x%d" % kv_ for kv_ in byop.most_common()))
        print("\n```\n%s\n```" % "\n".join(fails[:25]))
    for c in crashed:
        print("- %s" % c)
    print()

print("## llama-bench\n")
for f in sorted(glob.glob(os.path.join(R, "bench-*.txt"))):
    t = open(f, errors="replace").read()
    rows = [l for l in t.splitlines() if re.match(r"^\|", l)]
    print("### %s\n" % os.path.basename(f)[6:-4])
    if rows:
        print("\n".join(rows) + "\n")
    else:
        err = [l for l in t.splitlines() if re.search(r"error|fail|unknown|out of memory", l, re.I)][:3]
        print("No results. %s\n" % (" / ".join("`%s`" % e.strip()[:160] for e in err)))

runs = rd("strata/runs.txt")
nl = rd("nightly.log")
if runs or "strata" in nl:
    print("## Strata (Qwen4-35B-A3B UD-IQ4_XS, bench/ab_run.sh)\n")
    for l in nl.splitlines():
        if "] strata" in l:
            print("- " + l.split("] ", 1)[1])
    if runs:
        print("\n```\n%s\n```\n" % runs.strip())
