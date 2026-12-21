#!/usr/bin/env python3
"""longqa_cmp.py REF.jsonl OTHER.jsonl... - accuracy, mean first-token log-probability, top-1 agreement and the KL(ref || other) of the first
answer position over the union of the two top-20 lists (the mass outside them pooled into one bucket)."""
import json, sys, math
def load(p): return {(r["target"], r["q"]): r for r in map(json.loads, open(p)) if "target" in r}
ref = load(sys.argv[1])
for p in sys.argv[1:]:
    o = load(p); kls, agree, acc, lps, seq = [], 0, 0, [], []
    for k, r in ref.items():
        x = o.get(k)
        if not x: continue
        acc += x["ok"]; lps.append(x["first_logprob"] or 0); seq.append(x["seq_logprob"]); agree += x["first_token"] == r["first_token"]
        pr = {t: math.exp(l) for t, l in r["top"]}; px = {t: math.exp(l) for t, l in x["top"]}
        keys = set(pr) | set(px); kl = 0.0
        rest_r = max(1e-9, 1 - sum(pr.values())); rest_x = max(1e-9, 1 - sum(px.values()))
        for t in keys:
            a = pr.get(t, 1e-9); b = px.get(t, 1e-9)
            kl += a * math.log(a / b) if a > 1e-9 else 0.0
        kl += rest_r * math.log(rest_r / rest_x); kls.append(kl)
    n = len(kls)
    print(f"{p}: n={n} accuracy {acc}/{n}, first-token top-1 agreement with ref {agree}/{n}, mean first logprob {sum(lps)/n:.4f}, mean answer logprob {sum(seq)/n:.3f}, mean KL {sum(kls)/n:.5f}, max KL {max(kls):.5f}")
