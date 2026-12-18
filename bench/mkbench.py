# mkbench.py NAME -> $WORK_DIR/flash/bench-NAME.json: tools/bench.py config that launches serve.sh NAME (Flash-Next server),
# with the same knobs as the RTX 3090 reference (c2, cold prefill 4K/32K, temperature 0.6, no thinking).
# Env: WORK_DIR (default: this script's directory), PORT (default 8000), MODEL_NAME (must match the server config)
import json, sys, os
name = sys.argv[1]
w = os.environ.get("WORK_DIR") or os.path.dirname(os.path.abspath(__file__))
d = os.path.join(w, "flash"); os.makedirs(d, exist_ok=True)
port = os.environ.get("PORT", "8000")
cfg = {"name": name, "base_url": f"http://127.0.0.1:{port}", "model": os.environ.get("MODEL_NAME", "qwen3.8-flash-next"),
       "launch": ["bash", os.path.join(w, "serve.sh"), name],
       "stop": ["docker", "stop", "-t", "60", "flashsrv"], "health_timeout_s": 3600,
       "concurrency": 2, "prefill_lengths": [4096, 32768], "temperature": 0.6,
       "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}
json.dump(cfg, open(f"{d}/bench-{name}.json", "w"), indent=1)
print(f"{d}/bench-{name}.json")
