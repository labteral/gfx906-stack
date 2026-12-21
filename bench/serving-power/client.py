#!/usr/bin/env python3
"""client.py -- OpenAI-API load + energy client for the serving/power experiments (host python, stdlib only).

  client.py decode  LABEL CONC NPER MAXTOK [PMON]   CONC concurrent clients, each NPER sequential long-answer chats of MAXTOK tokens
  client.py prefill LABEL NREQ LINES [PMON]         NREQ sequential fresh synthetic-code prompts (LINES lines, unique nonce), max_tokens 1

Env: PORT (8000; llama_np.sh sets 8080), OUT (jsonl appended), TAG (free text stored with every row), API (openai|llama: llama adds ignore_eos and timings).
Energy: board power from pmon.py's file, trapezoid over the request intervals (decode: first token -> end, per request;
aggregate: first send -> last end; prefill: send -> end)."""
import json, os, sys, time, threading, http.client, statistics as st

PORT = int(os.environ.get("PORT", "8000")); OUT = os.environ.get("OUT"); TAG = os.environ.get("TAG", "")
API = os.environ.get("API", "openai")
TOPICS = ["the history of the printing press and its effect on European science",
          "how a compiler turns source code into machine code, stage by stage",
          "the causes and consequences of the 2008 financial crisis",
          "how B-tree and LSM-tree storage engines differ and when to use each",
          "the biology of photosynthesis, from photons to sugar",
          "how TCP congestion control works, from Reno to BBR",
          "the design of a modern CPU pipeline with out-of-order execution",
          "the economics of renewable energy and grid storage",
          "how vaccines train the immune system, with historical examples",
          "the architecture of a distributed key-value store with replication",
          "the rise and fall of the Roman Republic",
          "how GPS satellites let a receiver compute its position",
          "the principles of public-key cryptography and TLS handshakes",
          "the water cycle and how climate change alters it",
          "how garbage collectors in managed runtimes work",
          "the history of jazz from New Orleans to bebop"]

def prompt(i):
    return (f"Write a long, detailed essay about {TOPICS[i % len(TOPICS)]}. Use many sections with headings, "
            "concrete examples and numbers. Write at least 2000 words; do not stop early.")

def body(text, m):
    b = {"model": "strata", "messages": [{"role": "user", "content": text}], "temperature": 0, "max_tokens": m,
         "stream": True, "stream_options": {"include_usage": True}}
    if API == "llama":
        b.update({"ignore_eos": True, "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": False}})
    else:
        b["reasoning_effort"] = "none"
    return b

def send(b):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=3600)
    r = {"t_send": time.time(), "t_first": None, "chunks": 0, "usage": None, "timings": None}
    c.request("POST", "/v1/chat/completions", json.dumps(b), {"Content-Type": "application/json"})
    resp = c.getresponse()
    if resp.status != 200:
        r["error"] = f"HTTP {resp.status}: {resp.read()[:300]!r}"; r["t_end"] = time.time(); return r
    for line in resp:
        line = line.strip()
        if not line.startswith(b"data:"): continue
        d = line[5:].strip()
        if d == b"[DONE]": break
        try: j = json.loads(d)
        except Exception: continue
        if j.get("usage"): r["usage"] = j["usage"]
        if j.get("timings"): r["timings"] = j["timings"]
        for ch in j.get("choices") or []:
            delta = ch.get("delta") or {}
            if delta.get("content") or delta.get("reasoning_content"):
                if r["t_first"] is None: r["t_first"] = time.time()
                r["chunks"] += 1
    r["t_end"] = time.time()
    u = r["usage"] or {}
    r["prompt_tokens"] = u.get("prompt_tokens"); r["completion_tokens"] = u.get("completion_tokens", r["chunks"])
    return r

def load_pmon(path):
    rows = []
    try:
        for l in open(path):
            p = l.split()
            if len(p) >= 11: rows.append([float(p[0]), float(p[1]), float(p[2]), float(p[3]), float(p[4]), float(p[5]),
                                          float(p[6]), float(p[7]), float(p[8]), float(p[9]), float(p[10])])
    except FileNotFoundError: pass
    return rows

def energy(rows, a, b):
    """Joules between a and b (trapezoid, linear interpolation at the ends) and the samples inside."""
    pts = [(r[0], r[1]) for r in rows]
    if len(pts) < 2 or b <= a: return 0.0, []
    def p_at(t):
        for i in range(1, len(pts)):
            if pts[i][0] >= t:
                t0, p0 = pts[i-1]; t1, p1 = pts[i]
                return p0 + (p1 - p0) * (t - t0) / max(t1 - t0, 1e-9)
        return pts[-1][1]
    seg = [(a, p_at(a))] + [x for x in pts if a < x[0] < b] + [(b, p_at(b))]
    e = sum((seg[i][0] - seg[i-1][0]) * (seg[i][1] + seg[i-1][1]) / 2 for i in range(1, len(seg)))
    return e, [r for r in rows if a <= r[0] <= b]

def stats(sm):
    if not sm: return {}
    return {"P_avg_W": round(st.mean(r[1] for r in sm), 1), "P_max_W": round(max(r[1] for r in sm), 1),
            "Tedge_max": max(r[2] for r in sm), "Tj_max": max(r[3] for r in sm), "Tmem_max": max(r[4] for r in sm),
            "fan_rpm": round(st.median(r[5] for r in sm)), "sclk_med": st.median(r[7] for r in sm),
            "sclk_max": max(r[7] for r in sm), "mclk_med": st.median(r[8] for r in sm), "busy_med": st.median(r[9] for r in sm),
            "nsamp": len(sm), "hz": round(len(sm) / max(sm[-1][0] - sm[0][0], 1e-9), 1)}

def emit(row):
    row["tag"] = TAG; s = json.dumps(row)
    print(s, flush=True)
    if OUT: open(OUT, "a").write(s + "\n")

def decode(label, conc, nper, maxtok, pmon):
    res = [[] for _ in range(conc)]
    def worker(c):
        for k in range(nper):
            res[c].append(send(body(prompt(c * nper + k), maxtok)))
    th = [threading.Thread(target=worker, args=(c,)) for c in range(conc)]
    t0 = time.time()
    for t in th: t.start()
    for t in th: t.join()
    t1 = time.time(); time.sleep(1.2)
    rows = load_pmon(pmon) if pmon else []
    reqs = [r for rr in res for r in rr]
    errs = [r.get("error") for r in reqs if r.get("error")]
    ok = [r for r in reqs if not r.get("error") and r["t_first"]]
    toks = sum(r["completion_tokens"] or 0 for r in ok)
    per = []
    for r in ok:
        dec = (r["completion_tokens"] - 1) / max(r["t_end"] - r["t_first"], 1e-9)
        per.append({"ttft": r["t_first"] - r["t_send"], "lat": r["t_end"] - r["t_send"], "dec": dec, "n": r["completion_tokens"],
                    "pt": r["prompt_tokens"], **({"srv_dec": r["timings"].get("predicted_per_second"),
                    "srv_n": r["timings"].get("predicted_n")} if r.get("timings") else {})})
    out = {"kind": "decode", "label": label, "conc": conc, "nper": nper, "maxtok": maxtok, "ok": len(ok), "errors": errs[:3],
           "tokens": toks, "wall_s": round(t1 - t0, 3), "agg_tok_s": round(toks / (t1 - t0), 2),
           "req_dec_med": round(st.median(p["dec"] for p in per), 2) if per else None,
           "req_dec_min": round(min(p["dec"] for p in per), 2) if per else None,
           "ttft_med": round(st.median(p["ttft"] for p in per), 3) if per else None,
           "ttft_max": round(max(p["ttft"] for p in per), 3) if per else None,
           "lat_med": round(st.median(p["lat"] for p in per), 2) if per else None,
           "lat_max": round(max(p["lat"] for p in per), 2) if per else None,
           "per": [{k: (round(v, 3) if isinstance(v, float) else v) for k, v in p.items()} for p in per]}
    if rows:
        if conc == 1:   # sequential: decode-only energy (first token -> end of each request)
            e = 0.0; sm = []; n = 0
            for r in ok:
                ee, s = energy(rows, r["t_first"], r["t_end"]); e += ee; sm += s; n += r["completion_tokens"] - 1
            out.update({"E_J": round(e, 1), "tok_per_J": round(n / e, 4) if e else None, "dec_tok_s_energywin": round(n / sum(r["t_end"] - r["t_first"] for r in ok), 2)})
        else:
            e, sm = energy(rows, t0, t1)
            out.update({"E_J": round(e, 1), "tok_per_J": round(toks / e, 4) if e else None})
        out.update(stats(sm))
    emit(out)

NONCE = [int(time.time() * 1000) % 10**9]
def code_prompt(lines):
    NONCE[0] += 1
    s = f"Unique benchmark identifier {NONCE[0]}.\n" + "\n".join(
        f"def task_{i:05d}(value: int) -> int: return (value * {(i % 97) + 1} + {i ^ NONCE[0] % 7919}) % 100003" for i in range(lines))
    return s + "\nSummarize what this module does in one sentence."

def prefill(label, nreq, lines, pmon):
    reqs = [send(body(code_prompt(lines), 1)) for _ in range(nreq)]
    time.sleep(1.2)
    rows = load_pmon(pmon) if pmon else []
    ok = [r for r in reqs if not r.get("error")]
    out = {"kind": "prefill", "label": label, "nreq": nreq, "lines": lines, "ok": len(ok),
           "errors": [r.get("error") for r in reqs if r.get("error")][:3],
           "prompt_tokens": [r["prompt_tokens"] for r in ok], "secs": [round(r["t_end"] - r["t_send"], 3) for r in ok]}
    pt = sum(r["prompt_tokens"] or 0 for r in ok); dt = sum(r["t_end"] - r["t_send"] for r in ok)
    out["pp_tok_s"] = round(pt / dt, 1) if dt else None
    if rows:
        e = 0.0; sm = []
        for r in ok:
            ee, s = energy(rows, r["t_send"], r["t_end"]); e += ee; sm += s
        out.update({"E_J": round(e, 1), "tok_per_J": round(pt / e, 3) if e else None, **stats(sm)})
    emit(out)

if __name__ == "__main__":
    k = sys.argv[1]
    if k == "decode":
        decode(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6] if len(sys.argv) > 6 else None)
    elif k == "prefill":
        prefill(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5] if len(sys.argv) > 5 else None)
    elif k == "idle":   # idle power over N seconds: client.py idle LABEL SECS PMON
        a = time.time(); time.sleep(float(sys.argv[3])); b = time.time(); time.sleep(1.2)
        e, sm = energy(load_pmon(sys.argv[4]), a, b); emit({"kind": "idle", "label": sys.argv[2], "E_J": round(e, 1), "P_W": round(e / (b - a), 1), **stats(sm)})
