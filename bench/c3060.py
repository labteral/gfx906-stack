# c3060.py LABEL TOKENIZER_DIR ENGINE_LOG [targets...] -- client for the single-RTX-3060 community benchmark protocol of
# 2026-10-09 (Strata docs/bench-results, scripts/strata_bench_run.py make/body), run inside the Strata image:
# synthetic code filler with a per-request nonce, reasoning_effort none, temperature 0, 256 new tokens, a 512-token warmup
# (128 tokens) and a 4096 preparation request first, 3 reps per target.  Speeds come from the engine log line of each
# request (engine prompt ms and engine decode tok/s), as the community harness read them from the engine.
# Env: PORT (server port on 127.0.0.1, default 8000)
import json, os, re, sys, time, http.client, pathlib
sys.path[:0] = ["/opt/strata/terminal", "/opt/strata/terminal/tools"]
from strata_tokenizer import Tokenizer
from serve.frontend import ChatTemplate, openai_to_messages
label, tdir, elog = sys.argv[1], pathlib.Path(sys.argv[2]), sys.argv[3]
targets = [int(x) for x in sys.argv[4:]] or [512, 4096, 32768]
vocab = json.loads((tdir / "vocab.json").read_text()); tokens = [None] * len(vocab)
for t, n in vocab.items(): tokens[n] = t
tok = Tokenizer(tokens, (tdir / "merges.txt").read_text().splitlines(), json.loads((tdir / "token_type.json").read_text()))
tpl = ChatTemplate(tdir / "chat_template.jinja")
filler = tok.encode("\n".join(f"def task_{i:05d}(value: int) -> int: return (value * {(i % 97)+1} + {i}) % 100003" for i in range(18000)))
def body(text, m=256):
    return {"model": "strata", "messages": [{"role": "user", "content": text}], "temperature": 0, "reasoning_effort": "none",
            "max_tokens": m, "stream": True, "stream_options": {"include_usage": True}}
def count(b):
    msgs, tools, kw = openai_to_messages(b)
    return len(tok.encode(tpl.render(msgs, tools, **kw), parse_special=True))
def make(target, rep, depth=50):
    name = f"{target}-code-{rep}-{depth}"; prefix = f"Unique benchmark identifier {label}-{name}.\n"
    expected = f"amber-quartz-{target}-{rep}-{depth}"
    ending = "\nExplain the module in detail, covering testing, arithmetic, complexity and naming. Write at least 600 words."
    needle = f"\n# The code word to remember is {expected}.\n"
    if target >= 32768: ending = "\nFirst print the remembered code word exactly. Then explain the module in detail in at least 600 words."
    else: needle = ""
    n = max(1, target - count(body(prefix + needle + ending))); best = None
    for _ in range(8):
        if needle:
            cut = int(n * depth / 100); content = prefix + tok.decode(filler[:cut]) + needle + tok.decode(filler[cut:n]) + ending
        else: content = prefix + tok.decode(filler[:n]) + ending
        a = count(body(content))
        if a <= target and (best is None or a > best[0]): best = a, content
        if a == target: break
        n += target - a
    return best
def send(b):
    c = http.client.HTTPConnection("127.0.0.1", int(os.environ.get("PORT", "8000")), timeout=1800); t0 = time.time(); first = None
    c.request("POST", "/v1/chat/completions", json.dumps(b), {"Content-Type": "application/json"}); r = c.getresponse()
    for line in r:
        if first is None and b'"content"' in line and b'"content":""' not in line: first = time.time() - t0
    return first, time.time() - t0
def engine_line(before):
    lines = pathlib.Path(elog).read_text(errors="replace").splitlines()[before:]
    for l in reversed(lines):
        m = re.search(r"prompt (\d+) tokens = (\d+) reused \+ (\d+) read in ([\d.]+) ms .*?, (\d+) generated in ([\d.]+) ms \(([\d.]+) tok/s\), drafts accepted (\d+) of (\d+)", l)
        if m: return m.groups()
    return None
def run(name, target, rep, m):
    actual, content = make(target, rep)
    before = len(pathlib.Path(elog).read_text(errors="replace").splitlines())
    ttft, total = send(body(content, m)); time.sleep(0.5); g = engine_line(before)
    if g:
        pt, reused, read, pms, gen, gms, dtok, acc, off = g
        print(json.dumps({"label": label, "req": name, "target": target, "actual": actual, "prompt_tokens": int(pt), "reused": int(reused),
              "prompt_tok_s": round(int(read) * 1000 / float(pms), 1), "decode_tok_s": float(dtok), "generated": int(gen),
              "drafts": f"{acc}/{off}", "ttft_s": round(ttft or 0, 2), "total_s": round(total, 2)}), flush=True)
    else: print(json.dumps({"label": label, "req": name, "error": "no engine line"}), flush=True)
run("warmup", 512, 900, 128); run("preparation-4096", 4096, 901, 256)
for rep in range(3):
    for t in targets: run(f"speed-{t}-r{rep}", t, rep, 256)
