# mkq4cfg.py NAME iq4|iq2s -> /work/flash/cfg-NAME.json: Strata serve.server config for Qwen4-35B-A3B (UD-IQ4_XS with the CPU
# expert pool, or the IQ2_S prepared by prep_iq2s.sh with every expert in VRAM), own build, MTP --spec 4 (container paths).
# Env: QWEN4_DIR, QWEN4_SMALL_DIR, PLE (PLE GGUF), BIN (engine binary, default /b/strata.final), PORT (default 8000)
import json, os, sys
name, variant = sys.argv[1], sys.argv[2]
Q = os.environ.get("QWEN4_DIR") or "/models/Qwen4-35B-A3B-UD-IQ4_XS"
PLE = os.environ.get("PLE") or f"{Q}/Qwen4-35B-A3B-PLE-Q4.gguf"
E = "/opt/strata/components/shapes/q4_lite/engine/0.1.80-linux-x86_64-hip-gfx906-q4-lite"
if variant == "iq4":
    m = ["--pack", f"{Q}/pack", "--native", f"{Q}/trunk40.gguf",
         "--expert-profile", "/opt/strata/terminal/data/qwen4_strp_ranks.bin", "--mtp", f"{Q}/mtp"]
    tok = f"{Q}/pack/tokenizer"
else:
    S = os.environ.get("QWEN4_SMALL_DIR") or "/models/qwen4-small"
    m = ["--pack", f"{S}/iq2s-pack", "--native", f"{S}/iq2s-trunk40.gguf", "--native-dense-gguf", f"{S}/iq2s-trunk40.gguf",
         "--expert-profile", f"{S}/iq2s-uniform-profile.bin", "--mtp", f"{S}/iq2s-mtp-rt"]
    tok = f"{S}/iq2s-pack/tokenizer"
args = m + ["--ple-gguf", PLE, "--ple-io", "ram", "--expert-cache", "auto",
            "--max-context", "65536", "--kv", "q4_0", "--spec", "4", "--prefill", "2048", "--kv-grow"]
cfg = {"exe": os.environ.get("BIN") or "/b/strata.final", "args": args, "cwd": "/tmp", "lib_dirs": [E], "tokenizer": tok, "model_name": "qwen4",
       "log": f"/work/logs/flash/{name}.engine.log", "host": "0.0.0.0", "port": int(os.environ.get("PORT") or "8000"), "gpu": 0, "engine_ready_s": 3600, "open_browser": False}
json.dump(cfg, open(f"/work/flash/cfg-{name}.json", "w"), indent=1)
