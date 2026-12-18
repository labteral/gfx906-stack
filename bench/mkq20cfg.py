# mkq20cfg.py NAME EXE -> /work/flash/cfg-NAME.json: Strata serve.server config for Flash-Next Q2_0 with the launch arguments
# of the 2026-10-09 single-RTX-3060 community benchmark (used by run3060.sh; container paths).
# Env: FLASH_Q20_DIR (Q2_0 GGUF shards), FLASH_Q20_PACK (native pack), FLASH_MTP (MTP runtime dir), PORT (default 8000)
import json, sys, os
name, exe = sys.argv[1], sys.argv[2]
Q = os.environ.get("FLASH_Q20_DIR") or "/models/Qwen3.8-Flash-Next-Q2_0"
PK = os.environ.get("FLASH_Q20_PACK") or "/models/qwen3.8-flash-next-q20-pack"
MTP = os.environ.get("FLASH_MTP") or "/models/Qwen3.8-Flash-Next-IQ3_S/rt"
args = ["--pack", PK, "--native", f"{Q}/Qwen3.8-Flash-Next-Q2_0-00001-of-00002.gguf",
        "--ple-gguf", f"{Q}/Qwen3.8-Flash-Next-Q2_0-00002-of-00002.gguf",
        "--expert-profile", "/opt/strata/terminal/data/expert-profile.bin", "--expert-cache", "auto", "--prefill", "auto",
        "--spec", "4", "--spec-min-p", "0.5", "--mtp", MTP, "--max-context", "131072", "--kv", "int8", "--kv-resident", "32768"]
cfg = {"exe": exe, "args": args, "cwd": "/tmp", "lib_dirs": [os.path.dirname(exe), "/opt/strata/components/engine/0.1.80-linux-x86_64-hip-gfx906"],
       "tokenizer": f"{PK}/tokenizer", "model_name": "strata", "log": f"/work/logs/flash/{name}.engine.log",
       "host": "0.0.0.0", "port": int(os.environ.get("PORT") or "8000"), "gpu": 0, "parallel": 1, "fit_max_tokens": False, "lazy_load": False, "engine_ready_s": 3600, "open_browser": False}
json.dump(cfg, open(f"/work/flash/cfg-{name}.json", "w"), indent=1)
