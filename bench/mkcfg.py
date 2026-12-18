# mkcfg.py NAME EXE [engine args...] -> /work/flash/cfg-NAME.json (Strata serve.server config, container paths)
# Env: FLASH_DIR (dir with the IQ3_S GGUF shards), FLASH_PACK (native pack dir), MODEL_NAME, PORT (default 8000), CFG_ENV
import json, sys, os
name, exe, extra = sys.argv[1], sys.argv[2], sys.argv[3:]
M = os.environ.get("FLASH_DIR", "/models/Qwen3.8-Flash-Next-IQ3_S")
PACK = os.environ.get("FLASH_PACK", "/models/qwen3.8-flash-next-iq3s-pack")
args = ["--pack", PACK,
        "--native", f"{M}/Qwen3.8-Flash-Next-IQ3_S-00001-of-00002.gguf",
        "--ple-gguf", f"{M}/Qwen3.8-Flash-Next-IQ3_S-00002-of-00002.gguf",
        "--ple-io", "ram", "--expert-profile", "/opt/strata/terminal/data/expert-profile.bin",
        "--expert-cache", "auto", "--max-context", "262144"] + extra
cfg = {"exe": exe, "args": args, "cwd": "/tmp", "lib_dirs": [os.path.dirname(exe), "/opt/strata/components/engine/0.1.80-linux-x86_64-hip-gfx906"],
       "tokenizer": f"{PACK}/tokenizer", "model_name": os.environ.get("MODEL_NAME", "qwen3.8-flash-next"),
       "log": f"/work/logs/flash/{name}.engine.log", "host": "0.0.0.0", "port": int(os.environ.get("PORT", "8000")), "gpu": 0, "engine_ready_s": 3600,
       "open_browser": False}
os.makedirs("/work/flash", exist_ok=True); os.makedirs("/work/logs/flash", exist_ok=True)
env=os.environ.get("CFG_ENV","").split()
if env: cfg["env"]=dict(kv.split("=",1) for kv in env)
json.dump(cfg, open(f"/work/flash/cfg-{name}.json", "w"), indent=1)
print(f"/work/flash/cfg-{name}.json")
