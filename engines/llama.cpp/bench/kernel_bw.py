#!/usr/bin/env python3
"""kernel_bw.py KERNEL_TRACE.csv BYTES.json NTOK - llama.cpp HIP decode profile:
time per token by kernel family and, for the weight-reading matrix-vector kernels
(mul_mat_vec_q<type, ncols, has_ids, ...>, mul_mat_vec_f), the effective bandwidth
= bytes of that weight type read per token (gguf_bytes.py) / kernel time per token.
Markdown on stdout.  Peak HBM2 of the Radeon Pro VII / Radeon VII: 1024 GB/s."""
import collections, csv, json, re, sys

GT = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K",
      13: "Q5_K", 14: "Q6_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S",
      22: "IQ2_S", 23: "IQ4_XS", 29: "IQ1_M", 30: "BF16", 39: "MXFP4"}
trace, bytes_json, ntok = sys.argv[1], sys.argv[2], int(sys.argv[3])
B = json.load(open(bytes_json))["by_type_kind"]
rows = list(csv.DictReader(open(trace)))
# keep the decode part: from the first launch of the last NTOK+few tokens is hard to find
# generically, so drop everything before the last 'quantize_q8_1' gap > 200 ms (model load, warmup)
rows.sort(key=lambda r: int(r["Start_Timestamp"]))
start = 0
for i in range(1, len(rows)):
    if int(rows[i]["Start_Timestamp"]) - int(rows[i - 1]["End_Timestamp"]) > 200e6:
        start = i
rows = rows[start:]
span = (int(rows[-1]["End_Timestamp"]) - int(rows[0]["Start_Timestamp"])) / 1e9
agg = collections.defaultdict(lambda: [0, 0])
for r in rows:
    n = r["Kernel_Name"].replace("void ", "")
    m = re.match(r"mul_mat_vec_q<\(ggml_type\)(\d+), (\d+), (true|false), (true|false)", n)
    # template <type, ncols_dst, has_fusion (gate+up+glu), small_k, ...>; MUL_MAT_ID launches one
    # block row per used expert (grid y = n_expert_used), plain MUL_MAT has grid y = 1
    ids = int(r.get("Grid_Size_Y", 1)) // max(1, int(r.get("Workgroup_Size_Y", 1))) > 1
    mr = re.match(r"mul_mat_vec_q_rpw<\(ggml_type\)(\d+), (true|false), (\d+)>", n)
    mm = re.match(r"mul_mat_vec_q_moe<\(ggml_type\)(\d+), (\d+), (true|false)", n)
    if mm:
        key = "mmvq_moe %s rows/block=%s%s (multi-token experts)" % (GT.get(int(mm.group(1)), mm.group(1)), mm.group(2),
                                                                     " gate+up" if mm.group(3) == "true" else "")
    elif mr:
        key = "mmvq %s ncols=1 %s%s rpw L=%s" % (GT.get(int(mr.group(1)), mr.group(1)), "ids(experts)" if ids else "dense",
                                                " gate+up" if mr.group(2) == "true" else "", mr.group(3))
    elif m:
        key = "mmvq %s ncols=%s %s%s%s" % (GT.get(int(m.group(1)), m.group(1)), m.group(2),
                                          "ids(experts)" if ids else "dense", " gate+up" if m.group(3) == "true" else "",
                                          " small_k" if m.group(4) == "true" else "")
    else:
        m = re.match(r"mul_mat_vec_f<([^,]+), [^,]+, (\d+), \d+, (true|false)", n)
        key = ("mmvf %s %s" % (m.group(1).replace("__hip_bfloat16", "BF16").replace("float", "F32"),
                               "ids(experts)" if ids else "dense")) if m else re.sub(r"[<(].*", "", n)
    d = int(r["End_Timestamp"]) - int(r["Start_Timestamp"])
    agg[key][0] += d; agg[key][1] += 1
tot = sum(v[0] for v in agg.values())
print("decode window: %d kernels, %.3f s wall, %.3f s GPU busy, %d tokens -> %.2f ms/token wall, %.2f ms/token GPU (%.1f tok/s)\n" % (
    len(rows), span, tot / 1e9, ntok, 1e3 * span / ntok, tot / 1e6 / ntok, ntok / span))
# bytes of a (type, kind) are split over its kernel variants in proportion to their time
tk_time = collections.Counter()
for k, (d, c) in agg.items():
    m = re.match(r"mmv[qf] (\S+)(?: ncols=1)? (ids|dense)", k)
    if m:
        tk_time["%s|%s" % (m.group(1), "exp" if m.group(2) == "ids" else "dense")] += d
print("| kernel family | launches/token | us/token | % GPU | bytes/token (MB) | GB/s | % of 1024 GB/s |\n|---|---:|---:|---:|---:|---:|---:|")
for k, (d, c) in sorted(agg.items(), key=lambda x: -x[1][0])[:int(__import__('os').environ.get('TOPN', 32))]:
    us = d / 1e3 / ntok
    by = None
    m = re.match(r"mmv[qf] (\S+)(?: ncols=1)? (ids|dense)", k)
    if m:
        tk = "%s|%s" % (m.group(1), "exp" if m.group(2) == "ids" else "dense")
        if B.get(tk) and tk_time[tk]:
            by = B[tk] * d / tk_time[tk]
    bw = by / (us * 1e-6) / 1e9 if by and us > 0 else None
    print("| %s | %.1f | %.1f | %.1f | %s | %s | %s |" % (k, c / ntok, us, 100 * d / tot, "%.1f" % (by / 1e6) if by else "",
                                                       "%.0f" % bw if bw else "", "%.0f%%" % (100 * bw / 1024) if bw else ""))
