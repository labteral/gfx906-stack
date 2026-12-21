#!/usr/bin/env python3
"""summarize.py power TAG...   -> (reads res/TAG.jsonl in the current directory) markdown tables for power sweeps (decode + prefill per setting, Pareto front)
   summarize.py serve TAG...   -> markdown table for serving bursts (median and range over reps)"""
import json, sys, statistics as st, collections

def rows(tag):
    return [json.loads(l) for l in open(f"res/{tag}.jsonl") if l.strip()]

def pareto(pts):  # pts: (name, speed, eff)
    return [p for p in pts if not any(q[1] >= p[1] and q[2] >= p[2] and (q[1] > p[1] or q[2] > p[2]) for q in pts)]

def power(tags):
    dec, pre = [], []
    for t in tags:
        for r in rows(t):
            if r["label"] in ("warm",) or r["kind"] == "idle": continue
            (dec if r["kind"] == "decode" else pre).append(r)
    print("| run | setting | decode tok/s (per req med) | board W | tok/J | Tj max | sclk med | mclk med | fan rpm |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in dec:
        print(f"| {r['tag']} | {r['label']} | {r['dec_tok_s_energywin']:.1f} | {r['P_avg_W']:.0f} | {r['tok_per_J']:.3f} | {r['Tj_max']:.0f} | {r['sclk_med']:.0f} | {r['mclk_med']:.0f} | {r['fan_rpm']} |")
    print()
    print("| run | setting | prefill tok/s | prompt tokens | board W | tok/J | Tj max | sclk med | P max |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in pre:
        print(f"| {r['tag']} | {r['label']} | {r['pp_tok_s']:.0f} | {'/'.join(map(str, r['prompt_tokens']))} | {r['P_avg_W']:.0f} | {r['tok_per_J']:.2f} | {r['Tj_max']:.0f} | {r['sclk_med']:.0f} | {r['P_max_W']:.0f} |")
    for kind, data, sp, ef in (("decode", dec, "dec_tok_s_energywin", "tok_per_J"), ("prefill", pre, "pp_tok_s", "tok_per_J")):
        agg = collections.defaultdict(list)
        for r in data: agg[r["label"]].append((r[sp], r[ef]))
        pts = [(k, st.median(x[0] for x in v), st.median(x[1] for x in v)) for k, v in agg.items()]
        mx = max(p[1] for p in pts)
        ok = [p for p in pts if p[1] >= 0.95 * mx]
        best = max(ok, key=lambda p: p[2])
        print(f"\n{kind}: max speed {mx:.1f}; Pareto front: " + "; ".join(f"{p[0]} ({p[1]:.1f} tok/s, {p[2]:.3f} tok/J)" for p in sorted(pareto(pts), key=lambda p: -p[1])))
        print(f"{kind}: best tok/J at >=95% of max speed: {best[0]} ({best[1]:.1f} tok/s = {100*best[1]/mx:.0f}%, {best[2]:.3f} tok/J)")

def serve(tags):
    print("| run | clients | aggregate tok/s med [min-max] | per-request tok/s med (min) | TTFT med / max s | latency max s | board W | tok/J | n |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for t in tags:
        g = collections.defaultdict(list)
        for r in rows(t):
            if r["kind"] == "decode" and r["label"] != "warm": g[r["conc"]].append(r)
        for c in sorted(g):
            v = g[c]; a = [x["agg_tok_s"] for x in v]
            e = [x for x in v if x.get("ok") == c]
            print(f"| {t} | {c} | {st.median(a):.1f} [{min(a):.1f}-{max(a):.1f}] | {st.median(x['req_dec_med'] for x in v):.1f} ({min(x['req_dec_min'] for x in v):.1f}) | "
                  f"{st.median(x['ttft_med'] for x in v):.2f} / {max(x['ttft_max'] for x in v):.2f} | {max(x['lat_max'] for x in v):.1f} | "
                  f"{st.median(x.get('P_avg_W', 0) for x in v):.0f} | {st.median(x.get('tok_per_J', 0) or 0 for x in v):.3f} | {len(v)}{'' if len(e) == len(v) else ' (errors)'} |")

if __name__ == "__main__":
    {"power": power, "serve": serve}[sys.argv[1]](sys.argv[2:])
