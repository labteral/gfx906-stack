#!/usr/bin/env python3
"""longqa.py LABEL [targets...] - a cheap long-prompt quality probe through the OpenAI server on 127.0.0.1:18044.

Each request: a unique nonce first (no conversation-cache reuse), then real English text (the Strata docs, DOCS_DIR = a Strata checkout docs folder, in a
fixed order) sized to a target token count with 10 facts ("The serial number of unit <name> is <5 digits>.") at fixed depths, then one question
about one fact.  Temperature 0, thinking off, 12 tokens, logprobs with top 20.  Per request: exact match of the 5 digits, the log-probability
of the first generated token and the top-20 list of the first position (for a KL between two labels: longqa_cmp.py).
Prompt lengths are counted by the server (usage.prompt_tokens); the text is cut by characters (about 3.6 per token, calibrated once)."""
import os
import json, sys, random, http.client, pathlib, time
label = sys.argv[1]; targets = [int(x) for x in sys.argv[2:]] or [8192, 16384]
docs = sorted(pathlib.Path(os.environ.get("DOCS_DIR", "strata/docs")).glob("*.md"))
text = "\n\n".join(p.read_text(errors="replace") for p in docs)
rng = random.Random(1218)
names = ["Aurora", "Basalt", "Cobalt", "Dahlia", "Ember", "Fjord", "Garnet", "Harbor", "Indigo", "Juniper"]
facts = {n: "%05d" % rng.randrange(10000, 99999) for n in names}
def chat(content):
    c = http.client.HTTPConnection("127.0.0.1", 18044, timeout=1800)
    body = {"model": "strata", "messages": [{"role": "user", "content": content}], "temperature": 0, "max_tokens": 24,
            "chat_template_kwargs": {"enable_thinking": False}, "reasoning_effort": "none", "logprobs": True, "top_logprobs": 20}
    t = time.time(); c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"}); r = c.getresponse(); d = json.loads(r.read())
    if r.status != 200: raise RuntimeError(str(d)[:300])
    return d, time.time() - t
cpt = 3.6
for target in targets:
    for qi, ask in enumerate(names):
        nonce = f"Document set {label}-{target}-{qi}-{rng.randrange(10**9)}.\n\n"
        n_chars = int(target * cpt)
        body = text[:n_chars]
        # the 10 facts at depths 5 %, 14 %, ... 86 % of the body, on line boundaries
        parts, pos = [], 0
        for i, n in enumerate(names):
            at = body.find("\n", int(len(body) * (0.05 + 0.09 * i)))
            at = len(body) if at < 0 else at
            parts.append(body[pos:at]); parts.append(f"\nThe serial number of unit {n} is {facts[n]}.\n"); pos = at
        parts.append(body[pos:])
        q = f"\n\nQuestion: according to the text above, what is the serial number of unit {ask}? Reply with exactly the five digits and nothing else."
        d, sec = chat(nonce + "".join(parts) + q)
        ch = d["choices"][0]; content = (ch["message"].get("content") or "").strip()
        lp = (ch.get("logprobs") or {}).get("content") or []
        # the first position whose token holds a digit: the answer itself (the model may open with words or markup)
        first = next((x for x in lp if any(ch.isdigit() for ch in x.get("token", ""))), lp[0] if lp else {})
        print(json.dumps({"label": label, "target": target, "q": ask, "want": facts[ask], "got": content, "ok": facts[ask] in content,
                          "prompt_tokens": d["usage"]["prompt_tokens"], "sec": round(sec, 2), "first_token": first.get("token"),
                          "first_logprob": first.get("logprob"), "top": [[x["token"], x["logprob"]] for x in first.get("top_logprobs", [])],
                          "seq_logprob": sum(x.get("logprob", 0) for x in lp)}), flush=True)
