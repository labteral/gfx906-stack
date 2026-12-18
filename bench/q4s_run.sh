#!/bin/bash
# q4s_run.sh NAME BIN(image|own) MODEL [extra]  -- strata-q4-lite host bench of a .strata file (Compact / Compact-v3 from
# dl_small.sh) on the 62-token prompt, 256 tokens, MTP --spec 3.  "own" uses $BUILD_DIR/build-q4host/strata-q4-lite.
# Env: WORK_DIR (default: this script's directory), BUILD_DIR (default $HOME/gfx906-build),
#      QWEN4_SMALL_DIR (container path, default /models/qwen4-small), PLE (PLE GGUF, container path)
name=$1; which=$2; model=$3; shift 3
cd "${WORK_DIR:-$(cd "$(dirname "$0")" && pwd)}" || exit 1; mkdir -p logs/q4s
BUILD_DIR=${BUILD_DIR:-$HOME/gfx906-build}; S=${QWEN4_SMALL_DIR:-/models/qwen4-small}
PLE=${PLE:-/models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-PLE-Q4.gguf}
IDS=$(cat qwen4_prompt.tok | tr -d " \n")
if [ $which = own ]; then B=/b/build-q4host/strata-q4-lite; else B='${E}strata-q4-lite'; fi
timeout 1200 ./gdrun -v "$BUILD_DIR":/b --entrypoint bash mixa3607/strata-gfx906:v0.2.31-rocm-10.1 -c "E=\$(ls -d /opt/strata/components/shapes/q4_lite/engine/*/); export LD_LIBRARY_PATH=\$E; $B --model $S/$model --ple-gguf $PLE --mtp $S/Qwen4-35B-A3B-MTP.strata --spec 3 --ids $IDS --gen 256 $*" > logs/q4s/$name.log 2>&1
echo "$name rc=$? $(grep -E '^experts:' logs/q4s/$name.log | cut -c1-90) | $(grep -E '^SUMMARY' logs/q4s/$name.log | cut -c1-120) | $(grep -oE 'verify [0-9.]+ ms/round, mtp [0-9.]+' logs/q4s/$name.log)"
