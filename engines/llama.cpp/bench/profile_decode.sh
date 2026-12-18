#!/bin/bash
# profile_decode.sh NAME GGUF [extra llama-bench args] - kernel trace of llama.cpp HIP decode
# (llama-bench tg only) with rocprofv3, then per-kernel time per token and effective
# bandwidth (kernel_bw.py; bytes per token per weight type from gguf_bytes.py).
# GPU lock then CPU lock.  Env: WORK, MODELS, CI_ROOT, OUT, BUILD_SUFFIX, NTOK (128),
#   BENCH_ARGS (llama-bench test args, default "-p 0 -n $NTOK -r 1"; e.g. "-p 4 -n 0 -r 32" for
#   MTP-verify-sized batches, then set NSTEPS=32 so kernel_bw.py reports per batch)
set -uo pipefail
NAME=$1; GGUF=$2; shift 2
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(cd "$HERE/../../.." && pwd)
CI_ROOT=${CI_ROOT:-$HOME/gfx906-ci}
export WORK=${WORK:-$CI_ROOT/work} MODELS=${MODELS:-/models} CPUS=${CPUS:-0-29}
OUT=${OUT:-$CI_ROOT/llamacpp-prof}; mkdir -p "$OUT"
NTOK=${NTOK:-128}; SUF=${BUILD_SUFFIX:-}
export PATH=$REPO/bench/bin:$REPO/ci:$PATH
RUN_IN_EXTRA="-v $OUT:/o -e HOME=/o" gpu-run -- flock "${GFX906_CPU_LOCK:-/tmp/gfx906-cpu.lock}" run_in.sh hip \
  "cd /o && rocprofv3 --kernel-trace --stats -d /o/$NAME -o run --output-format csv -- \
   /w/build-hip$SUF/bin/llama-bench -m /models/$GGUF -ngl 99 -fa 1 ${BENCH_ARGS:--p 0 -n $NTOK -r 1} -t 14 $* 2>&1 | grep -E '^\|'" > "$OUT/$NAME.bench.txt" 2>&1
python3 "$HERE/gguf_bytes.py" $(ls "$MODELS/$(dirname "$GGUF")"/*.gguf | head -1) > "$OUT/$NAME.bytes.json"
python3 "$HERE/kernel_bw.py" "$OUT/$NAME/run_kernel_trace.csv" "$OUT/$NAME.bytes.json" "${NSTEPS:-$NTOK}" | tee "$OUT/$NAME.kernels.md"
