#!/usr/bin/env python3
"""mkcfg.py NAME MODEL [PARALLEL] [BATCHMTP 0|1] [CTX] [EXTRA ENGINE ARGS...]
Strata serve.server config (3060-protocol launch settings: INT8 KV, expert cache auto, prefill auto, MTP --spec 4)
for MODEL iq2 (GSQ-RCO IQ2_S from bench/prep_iq2s.sh, all in VRAM), iq4 (UD-IQ4_XS) or q20 (Qwen3.8-Flash-Next Q2_0),
conversation parking off.  Writes cfg/cfg-NAME.json (container paths: this directory = /work, models = /models,
engine builds = /b).
Env: ENGINE (engine binary, default /b/strata.final; q20: /b/strata-flash.final), PORT (default 8000), SENV (engine env),
     QWEN4_DIR, QWEN4_SMALL_DIR, PLE, FLASH_Q20_DIR, FLASH_Q20_PACK, FLASH_MTP (container paths, as in bench/README.md)."""
import json, sys, os
name, model = sys.argv[1], sys.argv[2]
par = int(sys.argv[3]) if len(sys.argv) > 3 else 1
bmtp = len(sys.argv) > 4 and sys.argv[4] == "1"
ctx = int(sys.argv[5]) if len(sys.argv) > 5 else 131072
extra = sys.argv[6:]
E = "/opt/strata/components/shapes/q4_lite/engine/0.1.80-linux-x86_64-hip-gfx906-q4-lite"
common = ["--expert-cache", "auto", "--prefill", "auto", "--spec", "4", "--max-context", str(ctx), "--kv", "int8",
          "--conversation-cache-mib", "0"]
if ctx > 32768: common += ["--kv-resident", "32768"]
Q4 = os.environ.get("QWEN4_DIR") or "/models/Qwen4-35B-A3B-UD-IQ4_XS"
PLE = os.environ.get("PLE") or f"{Q4}/Qwen4-35B-A3B-PLE-Q4.gguf"
if model == "iq4":
    Q = Q4
    m = ["--pack", f"{Q}/pack", "--native", f"{Q}/trunk40.gguf", "--expert-profile", "/opt/strata/terminal/data/qwen4_strp_ranks.bin",
         "--mtp", f"{Q}/mtp", "--ple-gguf", PLE, "--ple-io", "ram"]
    tok = f"{Q}/pack/tokenizer"
elif model == "q20":   # Qwen3.8-Flash-Next Q2_0, the model of the published single-RTX-3060 run
    Q = os.environ.get("FLASH_Q20_DIR") or "/models/Qwen3.8-Flash-Next-Q2_0"
    PK = os.environ.get("FLASH_Q20_PACK") or "/models/qwen3.8-flash-next-q20-pack"
    m = ["--pack", PK, "--native", f"{Q}/Qwen3.8-Flash-Next-Q2_0-00001-of-00002.gguf",
         "--ple-gguf", f"{Q}/Qwen3.8-Flash-Next-Q2_0-00002-of-00002.gguf",
         "--expert-profile", "/opt/strata/terminal/data/expert-profile.bin", "--spec-min-p", "0.5",
         "--mtp", os.environ.get("FLASH_MTP") or "/models/Qwen3.8-Flash-Next-IQ3_S/rt"]
    tok = f"{PK}/tokenizer"
    E = "/opt/strata/components/engine/0.1.80-linux-x86_64-hip-gfx906"
    os.environ.setdefault("ENGINE", "/b/strata-flash.final")
else:
    S = os.environ.get("QWEN4_SMALL_DIR") or "/models/qwen4-small"
    m = ["--pack", f"{S}/iq2s-pack", "--native", f"{S}/iq2s-trunk40.gguf", "--native-dense-gguf", f"{S}/iq2s-trunk40.gguf",
         "--expert-profile", f"{S}/iq2s-uniform-profile.bin", "--mtp", f"{S}/iq2s-mtp-rt", "--ple-gguf", PLE, "--ple-io", "ram"]
    tok = f"{S}/iq2s-pack/tokenizer"
args = m + common + (["--batch-mtp"] if bmtp else []) + extra
cfg = {"exe": os.environ.get("ENGINE", "/b/strata.final"), "args": args, "cwd": "/tmp", "lib_dirs": [E], "tokenizer": tok,
       "model_name": "strata", "log": f"/work/logs/{name}.engine.log", "host": "0.0.0.0", "port": int(os.environ.get("PORT") or "8000"), "gpu": 0,
       "parallel": par, "fit_max_tokens": False, "lazy_load": False, "engine_ready_s": 3600, "open_browser": False}
envs = os.environ.get("SENV", "").split()
if envs: cfg["env"] = dict(e.split("=", 1) for e in envs)
here = os.path.dirname(os.path.abspath(__file__))
os.makedirs(f"{here}/cfg", exist_ok=True); os.makedirs(f"{here}/logs", exist_ok=True)
json.dump(cfg, open(f"{here}/cfg/cfg-{name}.json", "w"), indent=1)
print(f"cfg/cfg-{name}.json")
