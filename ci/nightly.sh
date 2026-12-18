#!/bin/bash
# nightly.sh - gfx906 correctness/perf CI on real hardware (a VM with the GPU passed through).
#
# Produces $CI_ROOT/<YYYYmmdd-HHMM>/ with raw logs and SUMMARY.md (+ symlink latest).
# Every GPU- or CPU-heavy step takes the shared lock /tmp/gfx906-gpu.lock through
# bench/bin/gpu-run and releases it afterwards (other users can measure in between);
# containers are niced and pinned to $CPUS.
#   0. health snapshot (read-only)                      ci/gpu_health.sh
#   1. ROCm smoke: rocminfo + rocm_smoke (hipBLAS/rocBLAS SGEMM/HGEMM, HBM BW)
#   2. build llama.cpp $LLAMA_REF (HIP gfx906 + Vulkan/RADV)   ci/build_llama.sh
#   3. test-backend-ops -m test, ROCm0 and Vulkan0 vs CPU, chunked per op
#   4. llama-bench: Llama-3.1-8B Q4_K_M; Qwen4-35B-A3B UD-Q4_K_XL with --n-cpu-moe
#   5. health snapshot again + kernel-log delta, SUMMARY.md
# Env: CI_ROOT ($HOME/gfx906-ci), MODELS (/models), SKIP="smoke build tbo bench", LLAMA_REF,
#      CPUS (16-29), THREADS (14), TBO_OPS (regex filter of ops), TBO_CHUNK (10)
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); SUP=$(cd "$HERE/.." && pwd)
export PATH=$SUP/bench/bin:$HERE:$PATH
CI_ROOT=${CI_ROOT:-$HOME/gfx906-ci}
R=$CI_ROOT/$(date +%Y%m%d-%H%M); mkdir -p "$R"
export WORK=${WORK:-$CI_ROOT/work} MODELS=${MODELS:-/models} CPUS=${CPUS:-16-29}
THREADS=${THREADS:-14}; SKIP=" ${SKIP:-} "; CHUNK=${TBO_CHUNK:-10}
LLAMA8B=${LLAMA8B:-test/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf}
QWEN35=${QWEN35:-qwen4-35b-a3b-ud-q4kxl/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf}
QWEN_NCMOE=${QWEN_NCMOE:-"28 32 99"}   # --n-cpu-moe values tried in order; first that runs is kept
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$R/nightly.log"; }
skip() { [[ "$SKIP" == *" $1 "* ]]; }
KLOG0=$(sudo -n journalctl -k -b --no-pager 2>/dev/null | wc -l)

log "results in $R"
gpu_health.sh "$R/health-pre.txt"; log "health pre rc=$?"

# ---- 1. ROCm smoke ----------------------------------------------------------------
if ! skip smoke; then
  [ -x "$HERE/bin/rocm_smoke" ] || { mkdir -p "$HERE/bin"; flock /tmp/gfx906-gpu.lock nice -n 19 docker run --rm --cpuset-cpus="$CPUS" \
     -u "$(id -u):$(id -g)" -v "$SUP":/s --entrypoint hipcc "${ROCM_IMG:-mixa3607/rocm-gfx906:10.1-complete}" \
     -O3 -w --offload-arch=gfx906 /s/ci/rocm_smoke.cpp -lhipblas -lrocblas -o /s/ci/bin/rocm_smoke; }
  gpu-run -- bash -c "run_in.sh rocm rocminfo > $R/rocminfo.txt 2>&1; run_in.sh rocm /s/ci/bin/rocm_smoke > $R/rocm_smoke.txt 2>&1"
  log "rocm smoke: $(grep -c '= PASS' $R/rocm_smoke.txt) pass, $(grep -c '= FAIL' $R/rocm_smoke.txt) fail"
fi

# ---- 2. build llama.cpp --------------------------------------------------------------
if ! skip build; then
  log "building llama.cpp (${LLAMA_REF:-origin/master})"
  build_llama.sh all > "$R/build.txt" 2>&1; log "build rc=$? $(head -1 $R/build.txt)"
fi
cp "$WORK/llama.sha" "$R/llama.sha" 2>/dev/null

devname() {  # ggml device name of the GPU for backend $1
  gpu-run -- run_in.sh "$1" "/w/build-$1/bin/llama-bench --list-devices 2>&1" 2>/dev/null \
    | grep -oE '^ *(ROCm|HIP|Vulkan)[0-9]+' | head -1 | tr -d ' '
}

# ---- 3. test-backend-ops ----------------------------------------------------------------
if ! skip tbo; then
  for be in hip vulkan; do
    [ -x "$WORK/build-$be/bin/test-backend-ops" ] || { log "tbo $be: no binary"; continue; }
    dev=$(devname $be); [ -n "$dev" ] || { log "tbo $be: no device"; continue; }
    # op list from the test binary itself (mode support prints one line per test case)
    ops=$(gpu-run -- run_in.sh $be "/w/build-$be/bin/test-backend-ops support -b $dev 2>/dev/null" \
          | grep -oE '^ +[A-Z_0-9]+\(' | tr -d ' (' | sort -u | grep -E "${TBO_OPS:-.}")
    log "tbo $be ($dev): $(echo $ops | wc -w) ops, chunks of $CHUNK"
    : > "$R/tbo-$be.txt"
    for chunk in $(echo $ops | tr ' ' '\n' | xargs -n $CHUNK | tr ' ' ','); do
      gpu-run -- timeout 1800 run_in.sh $be "/w/build-$be/bin/test-backend-ops test -b $dev -o $chunk 2>&1" >> "$R/tbo-$be.txt" 2>&1 \
        || echo "CHUNK_RC=$? ops=$chunk" >> "$R/tbo-$be.txt"
    done
    grep -E '\bFAIL\b' "$R/tbo-$be.txt" | sed -E 's/^ +//' > "$R/tbo-$be-failures.txt"
    log "tbo $be: OK=$(grep -cE '\bOK\b' $R/tbo-$be.txt) FAIL=$(wc -l < $R/tbo-$be-failures.txt) crashed_chunks=$(grep -c CHUNK_RC $R/tbo-$be.txt)"
  done
fi

# ---- 4. llama-bench ------------------------------------------------------------------------
bench_line() { grep -E '\| *(pp|tg)[0-9]+' "$1" | awk -F'|' '{gsub(/ +/," ",$(NF-2)); gsub(/ +/," ",$(NF-1)); printf "%s=%s;", $(NF-2), $(NF-1)}'; }
if ! skip bench; then
  for be in hip vulkan; do
    [ -x "$WORK/build-$be/bin/llama-bench" ] || continue
    dev=$(devname $be)
    f=$R/bench-$be-llama8b.txt
    gpu-run -- timeout 1800 run_in.sh $be "/w/build-$be/bin/llama-bench -m /models/$LLAMA8B -dev $dev -ngl 99 -fa 0,1 -p 512 -n 128 -r 3 -t $THREADS -o md 2>&1" > "$f" 2>&1
    log "bench $be llama8b: $(bench_line $f)"
    [ -f "$MODELS/$QWEN35" ] || { log "qwen35 model missing"; continue; }
    for nc in $QWEN_NCMOE; do
      f=$R/bench-$be-qwen35-ncmoe$nc.txt
      gpu-run -- timeout 2400 run_in.sh $be "/w/build-$be/bin/llama-bench -m /models/$QWEN35 -dev $dev -ngl 99 --n-cpu-moe $nc -fa 1 -p 512 -n 128 -r 2 -t $THREADS -mmp 0 -o md 2>&1" > "$f" 2>&1
      if grep -qE '\| *tg128' "$f"; then log "bench $be qwen35 ncmoe=$nc: $(bench_line $f)"; break; fi
      log "bench $be qwen35 ncmoe=$nc failed: $(grep -iE 'error|failed|out of memory|unknown' $f | head -1)"
    done
  done
fi

# ---- 5. health again + summary ------------------------------------------------------------
gpu_health.sh "$R/health-post.txt"; hrc=$?
sudo -n journalctl -k -b --no-pager 2>/dev/null | tail -n +$((KLOG0 + 1)) | grep -iE 'amdgpu|kfd|drm' | grep -v 'hogged CPU' > "$R/klog-delta.txt"
log "health post rc=$hrc, new amdgpu kernel lines: $(wc -l < $R/klog-delta.txt)"
python3 "$HERE/summarize_ci.py" "$R" > "$R/SUMMARY.md"
ln -sfn "$R" "$CI_ROOT/latest"
log "summary: $R/SUMMARY.md"
