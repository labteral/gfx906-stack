#!/usr/bin/env python3
"""chat512.py URL [N] - N identical chat completions of 512 generated tokens against a
llama-server (greedy, ignore_eos, no thinking); prints per-request prompt/decode speed
from the server's own timings and the medians (decode_tps_median=...)."""
import json, statistics, sys, time, urllib.request

base = sys.argv[1].rstrip("/")
url = base + "/v1/chat/completions"
for _ in range(600):  # wait for the model to load
    try:
        if urllib.request.urlopen(base + "/health", timeout=5).status == 200:
            break
    except Exception:
        pass
    time.sleep(1)
n = int(sys.argv[2]) if len(sys.argv) > 2 else 3
PROMPT = ("Explain, step by step and with concrete examples, how a mixture-of-experts transformer "
          "routes each token to its experts, why that makes decoding memory-bandwidth bound on a GPU, "
          "and what a serving engine can do about it. Write at least 600 words.")
body = {"messages": [{"role": "user", "content": PROMPT}], "max_tokens": 512, "temperature": 0,
        "ignore_eos": True, "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": False}}
dec, pre = [], []
for i in range(n):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=900))
    t = r.get("timings", {})
    d = t.get("predicted_per_second"); p = t.get("prompt_per_second")
    extra = {k: t[k] for k in ("draft_n", "draft_n_accepted") if k in t}
    print("req %d: prompt %d tok %.1f tok/s, decode %d tok %.2f tok/s %s" % (
        i, t.get("prompt_n", 0), p or 0, t.get("predicted_n", 0), d or 0, extra))
    dec.append(d or 0); pre.append(p or 0)
print("decode_tps_median=%.2f prompt_tps_median=%.1f" % (statistics.median(dec), statistics.median(pre)))
