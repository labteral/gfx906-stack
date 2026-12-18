#!/bin/bash
# bench_qwen4.sh - llama.cpp baseline of Qwen4-35B-A3B on one gfx906 card, HIP and Vulkan.
#   1. llama-bench pp512 / tg128 (-fa 1, -ngl 99, REPS repetitions) per model and backend
#   2. llama-server, one 512-token chat completion (greedy, ignore_eos) per model and backend,
#      without and (if MTP_ARGS is set for the model) with MTP speculative decoding
# Every run takes the GPU lock and then the CPU lock (bench/bin/gpu-run + /tmp/gfx906-cpu.lock):
# the n-cpu-moe runs use the CPU for the experts.  Results: $OUT/{bench,server}-*.txt, summary.tsv
#
# Env: MODELS (host model dir, /models), WORK (llama.cpp builds, $CI_ROOT/work), BUILD_SUFFIX ("" or "-p"),
#      OUT (default $CI_ROOT/llamacpp-<date>), REPS (3), BACKENDS ("hip vulkan"), CPUS (0-29 for the
#      container; the n-cpu-moe models need the CPU), THREADS (14), SERVER (1), CTX (8192),
#      MODELS_LIST (lines "name|gguf path under /models|extra llama args|mtp args"; default below)
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(cd "$HERE/../../.." && pwd)
CI_ROOT=${CI_ROOT:-$HOME/gfx906-ci}
export WORK=${WORK:-$CI_ROOT/work} MODELS=${MODELS:-/models} CPUS=${CPUS:-0-29}
OUT=${OUT:-$CI_ROOT/llamacpp-$(date +%Y%m%d-%H%M)}; mkdir -p "$OUT"
REPS=${REPS:-3}; THREADS=${THREADS:-14}; SUF=${BUILD_SUFFIX:-}; CTX=${CTX:-8192}
export PATH=$REPO/bench/bin:$REPO/ci:$PATH
CPU_LOCK=${GFX906_CPU_LOCK:-/tmp/gfx906-cpu.lock}
MTP=/models/Qwen4-35B-A3B-MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf
read -r -d '' DEFAULT_LIST <<EOF
gsq-iq2s|Qwen4-35B-A3B-GSQ-RCO-IQ2_S/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf||--spec-type draft-mtp --spec-draft-n-max 3
ud-iq2xxs|Qwen4-35B-A3B-UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf||--spec-type draft-mtp -md $MTP --spec-draft-n-max 3
ud-iq1m|Qwen4-35B-A3B-UD-IQ1_M/Qwen4-35B-A3B-UD-IQ1_M-00001-of-00002.gguf||--spec-type draft-mtp -md $MTP --spec-draft-n-max 3
ud-q4kxl-ncmoe16|Qwen4-35B-A3B-UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf|--n-cpu-moe 16|--spec-type draft-mtp -md $MTP --spec-draft-n-max 3
EOF
LIST=${MODELS_LIST:-$DEFAULT_LIST}

run() {  # backend cmd -> runs in the backend container under GPU+CPU lock
  local be=$1; shift
  gpu-run -- flock "$CPU_LOCK" run_in.sh "$be" "$*"
}
dev_of() { [ "$1" = hip ] && echo ROCm0 || echo Vulkan0; }

printf 'model\tbackend\ttest\tvalue\n' > "$OUT/summary.tsv"
while IFS='|' read -r name gguf extra mtp; do
  [ -n "$name" ] || continue
  [ -f "$MODELS/$gguf" ] || { echo "skip $name: $MODELS/$gguf missing"; continue; }
  for be in ${BACKENDS:-hip vulkan}; do
    B=/w/build-$be$SUF/bin; dev=$(dev_of $be)
    f=$OUT/bench-$name-$be.txt
    run $be "$B/llama-bench -m /models/$gguf -dev $dev -ngl 99 $extra -fa 1 -p 512 -n 128 -r $REPS -t $THREADS -o md 2>&1" > "$f" 2>&1
    for t in pp512 tg128; do
      v=$(grep -E "\| *$t *\|" "$f" | awk -F'|' '{gsub(/ /,"",$(NF-1)); print $(NF-1)}' | head -1)
      printf '%s\t%s\t%s\t%s\n' "$name" "$be" "$t" "${v:-FAIL}" | tee -a "$OUT/summary.tsv"
    done
    [ "${SERVER:-1}" = 1 ] || continue
    for mode in plain mtp; do
      margs=""; [ $mode = mtp ] && { [ -n "$mtp" ] || continue; margs="$mtp"; }
      f=$OUT/server-$name-$be-$mode.txt
      run $be "$B/llama-server -m /models/$gguf -dev $dev -ngl 99 $extra -fa on -c $CTX -np 1 -t $THREADS --port 18080 --host 127.0.0.1 $margs > /tmp/server.log 2>&1 & sp=\$!
        python3 /s/engines/llama.cpp/bench/chat512.py http://127.0.0.1:18080 3 || tail -20 /tmp/server.log; kill \$sp; wait; grep -E 'draft acceptance|statistics|n_draft|accept' /tmp/server.log | tail -3" > "$f" 2>&1
      v=$(grep -oE 'decode_tps_median=[0-9.]+' "$f" | cut -d= -f2)
      printf '%s\t%s\tchat512-%s\t%s\n' "$name" "$be" "$mode" "${v:-FAIL}" | tee -a "$OUT/summary.tsv"
    done
  done
done <<< "$LIST"
echo "results in $OUT"
