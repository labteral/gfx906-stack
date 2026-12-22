#!/usr/bin/env python3
"""decode_table_summary.py RESULTS.tsv - the decode table (median and range per model, harness and arm) from a results file
with one run per line: block, measure, arm (A = community image, B = patch series, C = patch series + overdrive), repetition, tok/s.
The data behind docs/decode-table.md is docs/data/decode-table-2026-12-22.tsv."""
import collections, statistics, sys
rows = collections.defaultdict(list)
for l in open(sys.argv[1]):
    b, m, arm, r, v = l.rstrip("\n").split("\t")
    if v: rows[(b.split("-")[0], m, arm)].append(float(v))
names = {"q4iq4": "Qwen4-35B-A3B UD-IQ4_XS", "q4iq2": "Qwen4-35B-A3B GSQ-RCO IQ2_S", "flq20": "Qwen3.8-Flash-Next Q2_0", "fliq3": "Qwen3.8-Flash-Next IQ3_S"}
harn = {"bench": "bench: 62-token prompt, 256 tokens", "after4k": "bench: 4K-token prompt, 256 tokens", "serve": "server: 6 chats x 512 tokens (median request)"}
def cell(v):
    if not v: return "-"
    return f"{statistics.median(v):.1f} ({min(v):.1f}-{max(v):.1f})"
print("| Model | Harness | Community image | Patch series | Patch series + overdrive | Gain |")
print("|---|---|---:|---:|---:|---|")
for mk in ("q4iq4", "q4iq2", "flq20", "fliq3"):
    for h in ("bench", "after4k", "serve"):
        a, b, c = (rows.get((mk, h, x), []) for x in "ABC")
        if not (a or b or c): continue
        g = ""
        if a and b: g = f"x{statistics.median(b) / statistics.median(a):.2f}"
        if a and c: g += f" / x{statistics.median(c) / statistics.median(a):.2f} with overdrive"
        print(f"| {names[mk]} | {harn[h]} | {cell(a)} | {cell(b)} | {cell(c)} | {g} |")
