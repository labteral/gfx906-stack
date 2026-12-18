#!/bin/bash
# run_flash.sh NAME -- one Flash-Next IQ3_S bench-mode run (own build), 62-token prompt, 256 tokens, MTP --spec 4;
# prints decode tok/s, verify wait/pool, acceptance and output hash (log in logs/hp/NAME.log)
# Env: WORK_DIR (default: this script's directory), BUILD_DIR (default $HOME/gfx906-build), FLASH_BIN (container path,
#      default /b/strata-flash.final), FLASH_DIR / FLASH_PACK (container paths of the IQ3_S GGUF shards and native pack)
cd "${WORK_DIR:-$(cd "$(dirname "$0")" && pwd)}" || exit 1; mkdir -p logs/hp
BUILD_DIR=${BUILD_DIR:-$HOME/gfx906-build}
M=${FLASH_DIR:-/models/Qwen3.8-Flash-Next-IQ3_S}; PK=${FLASH_PACK:-/models/qwen3.8-flash-next-iq3s-pack}
./drun -v "$BUILD_DIR":/b --entrypoint bash mixa3607/strata-gfx906:v0.2.31-rocm-10.1 -c "export LD_LIBRARY_PATH=/opt/strata/components/engine/0.1.80-linux-x86_64-hip-gfx906; ${FLASH_BIN:-/b/strata-flash.final} --pack $PK --native $M/Qwen3.8-Flash-Next-IQ3_S-00001-of-00002.gguf --ple-gguf $M/Qwen3.8-Flash-Next-IQ3_S-00002-of-00002.gguf --ple-io ram --expert-profile /opt/strata/terminal/data/expert-profile.bin --expert-cache auto --max-context 262144 --kv int8 --kv-resident 32768 --pool-workers 14 --vram-reserve-mib 700 --mtp $M/rt --spec 4 --prefill 2048 --max-new 256 --gpu 0 --tokens-file /work/qwen4_prompt.tok" > logs/hp/$1.log 2>&1
echo "$1 rc=$? $(grep -E '^decode ' logs/hp/$1.log | grep -oE '[0-9.]+ tok/s') $(grep -oE 'wait for rings [0-9.]+ +pool [0-9.]+' logs/hp/$1.log) $(grep -oE '\([0-9.]+\), [0-9.]+ tokens per round' logs/hp/$1.log) out=$(grep '^output' logs/hp/$1.log | md5sum | cut -c1-8)"
grep -oE "expert arena: cudaHostRegister PORTABLE ok; [a-zA-Z_ 2]{0,30}|loaded [0-9.]+ GiB at [0-9.]+ GiB/s" logs/hp/$1.log | tr '\n' ' '; echo
