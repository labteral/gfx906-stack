#!/usr/bin/env python3
"""Write the Strata server configuration for Qwen4-35B-A3B on one gfx906 card.

Environment (defaults in brackets):
  MODEL_DIR   folder with trunk40.gguf, pack/, mtp/ and mmproj-BF16.gguf, prepared as in Strata's docs/QWEN4_35B.md [/models/qwen4]
  PLE_GGUF    the PLE table (Qwen4-35B-A3B-PLE-Q4.gguf)                                              [$MODEL_DIR/Qwen4-35B-A3B-PLE-Q4.gguf]
  SERVE_DIR   where the pinned engine binary lives and the JSON is written                           [/opt/gfx906-serve]
  CONTEXT     maximum context in tokens                                                              [262144]
"""
import json
import os

model = os.environ.get("MODEL_DIR", "/models/qwen4")
ple = os.environ.get("PLE_GGUF", f"{model}/Qwen4-35B-A3B-PLE-Q4.gguf")
serve = os.environ.get("SERVE_DIR", "/opt/gfx906-serve")
context = os.environ.get("CONTEXT", "262144")
engine_dir = "/opt/strata/components/shapes/q4_lite/engine/0.1.80-linux-x86_64-hip-gfx906-q4-lite"

cfg = {
    "exe": f"{serve}/strata",
    "args": [
        "--pack", f"{model}/pack",
        "--native", f"{model}/trunk40.gguf",
        "--native-dense-gguf", f"{model}/trunk40.gguf",
        "--ple-gguf", ple, "--ple-io", "ram",
        "--expert-profile", "/opt/strata/terminal/data/qwen4_strp_ranks.bin",
        "--expert-cache", "auto",
        "--gpu", "0",
        "--mtp", f"{model}/mtp",
        "--max-context", context,
        "--kv", "int8", "--kv-resident", "20480",
        "--spec", "4", "--spec-min-p", "0.5",
        "--prefill", "auto:16384",
        "--vision",
    ],
    "cwd": "/opt/strata/terminal",
    "tokenizer": f"{model}/pack/tokenizer",
    "model_name": "qwen4-35b-a3b",
    "arch": "qwen4exp_q4_lite",
    "lib_dirs": [engine_dir],
    "host": "0.0.0.0",
    "port": 8080,
    "open_browser": False,
    "api_monitor": False,
    "fit_max_tokens": True,
    "vision": {
        "exe": f"{engine_dir}/strata-vision",
        "mmproj": f"{model}/mmproj-BF16.gguf",
        "model": f"{model}/trunk40.gguf",
        "gpu": False,
        "max_tokens": 300,
    },
    "log": "/tmp/strata-engine.log",
}
out = f"{serve}/strata-qwen4.json"
json.dump(cfg, open(out, "w"), indent=2)
print(out)
