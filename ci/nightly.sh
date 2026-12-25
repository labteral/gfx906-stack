#!/bin/bash
# nightly.sh - gfx906 correctness/perf CI on real hardware (a VM with the GPU passed through).
#
# Produces $CI_ROOT/<YYYYmmdd-HHMM>/ with raw logs and SUMMARY.md (+ symlink latest).
# Every GPU step takes the shared GPU lock /tmp/gfx906-gpu.lock through
# bench/bin/gpu-run and releases it afterwards (other users can measure in between);
# compiles take the CPU lock /tmp/gfx906-cpu.lock instead; containers are niced and
# pinned to $CPUS.
#   0. health snapshot (read-only)                      ci/gpu_health.sh
#   1. ROCm smoke: rocminfo + rocm_smoke (hipBLAS/rocBLAS SGEMM/HGEMM, HBM BW)
#   2. build llama.cpp $LLAMA_REF (HIP gfx906 + Vulkan/RADV)   ci/build_llama.sh
#   3. test-backend-ops -m test, ROCm0 and Vulkan0 vs CPU, chunked per op
#   4. llama-bench: Qwen4-35B-A3B UD-Q4_K_XL with --n-cpu-moe; optional LLAMA8B
#   5. Strata: short Qwen4-35B-A3B UD-IQ4_XS bench (bench/ab_run.sh, STRATA_REPS runs)
#      + a --deterministic --spec-follow --window-hashes run compared byte for byte
#      with a stored reference (created on the first run, kept in $STRATA_REF)
#   6. health snapshot again + kernel-log delta, SUMMARY.md
# Env: CI_ROOT ($HOME/gfx906-ci), MODELS (/models), SKIP="smoke build tbo bench strata", LLAMA_REF,
#      CPUS (16-29), THREADS (14), TBO_OPS (regex filter of ops), TBO_CHUNK (10),
#      STRATA_IMG (default local/strata-gfx906:<UPSTREAM>-p<N> if built, else the community image),
#      STRATA_BIN (engine inside the image; default: the image's q4_lite engine), STRATA_REPS (2),
#      STRATA_REF (reference window hashes, default $CI_ROOT/strata-ref/qwen4-iq4xs-<image tag>.wh),
#      QWEN4_DIR / PACK / MODEL / PLE / MTPDIR (passed to bench/ab_run.sh), STRATA_FOLLOW (/work/follow.tok),
#      STRATA_WORK_DIR (bench dir mounted at /work: ab_run.sh, qwen4_prompt.tok, follow.tok; default bench/),
#      SERVICE (optional systemd unit of a server that holds the VRAM, e.g. the one of serve/: the llama.cpp
#      build runs first, then everything else runs in one batch under serve/gpu-exclusive.sh - GPU lock
#      taken once, the service stopped and restarted at the end - instead of per-step locks)
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); SUP=$(cd "$HERE/.." && pwd)
export PATH=$SUP/bench/bin:$HERE:$PATH
CI_ROOT=${CI_ROOT:-$HOME/gfx906-ci}
R=${NIGHTLY_R:-$CI_ROOT/$(date +%Y%m%d-%H%M)}; mkdir -p "$R"
export WORK=${WORK:-$CI_ROOT/work} MODELS=${MODELS:-/models} CPUS=${CPUS:-16-29}
THREADS=${THREADS:-14}; SKIP=" ${SKIP:-} "; CHUNK=${TBO_CHUNK:-10}
LLAMA8B=${LLAMA8B:-}
QWEN35=${QWEN35:-Qwen4-35B-A3B-UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf}
QWEN_NCMOE=${QWEN_NCMOE:-"16 20 28 99"}   # --n-cpu-moe values tried in order; first that runs is kept (16 = most expert layers that fit in 16 GB at llama-bench defaults; 12 OOMs)
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$R/nightly.log"; }
skip() { [[ "$SKIP" == *" $1 "* ]]; }
suffix=${LLAMA_PATCHES:+-p}
build_all() {
  local rc
  build_llama.sh all > "$R/build.txt" 2>&1; rc=$?
  log "build rc=$rc $(head -1 "$R/build.txt")"
  return "$rc"
}

# SERVICE: build without the GPU first (the service keeps serving), then rerun this script for the
# GPU phases in one batch with the GPU to itself; inside that batch the lock is already held, so the
# per-step gpu-run becomes a plain call.
if [ -n "${SERVICE:-}" ] && [ -z "${GFX906_GPU_EXCLUSIVE:-}" ]; then
  if ! skip build; then
    log "building llama.cpp (${LLAMA_REF:-origin/master}) before taking the GPU from $SERVICE"
    build_all || exit 1
  fi
  log "GPU phases under serve/gpu-exclusive.sh (SERVICE=$SERVICE)"
  GFX906_GPU_EXCLUSIVE=1 NIGHTLY_R="$R" SKIP="$SKIP build" SERVICE="$SERVICE" exec "$SUP/serve/gpu-exclusive.sh" "$0"
fi
if [ -n "${GFX906_GPU_EXCLUSIVE:-}" ]; then
  gpu-run() { [ "${1:-}" = "--" ] && shift; "$@"; }
fi
KLOG0=$(sudo -n journalctl -k -b --no-pager 2>/dev/null | wc -l)

log "results in $R"
gpu_health.sh "$R/health-pre.txt"; log "health pre rc=$?"

# ---- 1. ROCm smoke ----------------------------------------------------------------
smoke_rc=0
if ! skip smoke; then
  # Never run a cached binary from an older checkout or a failed build.
  : > "$R/rocm_smoke.txt"
  : > "$R/rocminfo.txt"
  mkdir -p "$HERE/bin" && flock "${GFX906_CPU_LOCK:-/tmp/gfx906-cpu.lock}" nice -n 19 docker run --rm --cpuset-cpus="$CPUS" \
     -u "$(id -u):$(id -g)" -v "$SUP":/s --entrypoint hipcc "${ROCM_IMG:-mixa3607/rocm-gfx906:10.1-complete}" \
     -O3 -w --offload-arch=gfx906 /s/ci/rocm_smoke.cpp -lhipblas -lrocblas -o /s/ci/bin/rocm_smoke > "$R/smoke-build.txt" 2>&1 || smoke_rc=$?
  if [ "$smoke_rc" = 0 ]; then
    gpu-run -- bash -c 'run_in.sh rocm rocminfo > "$1/rocminfo.txt" 2>&1 && run_in.sh rocm /s/ci/bin/rocm_smoke > "$1/rocm_smoke.txt" 2>&1' _ "$R" || smoke_rc=$?
    if [ "$smoke_rc" = 0 ] && ! grep -qx 'smoke_failures=0' "$R/rocm_smoke.txt"; then smoke_rc=1; fi
  fi
  echo "$smoke_rc" > "$R/smoke.rc"
  log "rocm smoke: rc=$smoke_rc, $(grep -c '= PASS' "$R/rocm_smoke.txt") pass, $(grep -c '= FAIL' "$R/rocm_smoke.txt") fail"
fi

# ---- 2. build llama.cpp --------------------------------------------------------------
if ! skip build; then
  log "building llama.cpp (${LLAMA_REF:-origin/master})"
  build_all || exit 1
fi
cp "$WORK/llama.sha" "$R/llama.sha" 2>/dev/null

devname() {  # ggml device name of the GPU for backend $1
  gpu-run -- run_in.sh "$1" "/w/build-$1$suffix/bin/llama-bench --list-devices 2>&1" 2>/dev/null \
    | grep -oE '^ *(ROCm|HIP|Vulkan)[0-9]+' | head -1 | tr -d ' '
}

# ---- 3. test-backend-ops ----------------------------------------------------------------
if ! skip tbo; then
  for be in hip vulkan; do
    bin=build-$be$suffix/bin
    [ -x "$WORK/$bin/test-backend-ops" ] || { log "tbo $be: no binary"; continue; }
    dev=$(devname $be); [ -n "$dev" ] || { log "tbo $be: no device"; continue; }
    # op list from the test binary itself (mode support prints one line per test case)
    ops=$(gpu-run -- run_in.sh $be "/w/$bin/test-backend-ops support -b $dev 2>/dev/null" \
          | grep -oE '^ +[A-Z_0-9]+\(' | tr -d ' (' | sort -u | grep -E "${TBO_OPS:-.}")
    log "tbo $be ($dev): $(echo $ops | wc -w) ops, chunks of $CHUNK"
    : > "$R/tbo-$be.txt"
    for chunk in $(echo $ops | tr ' ' '\n' | xargs -n $CHUNK | tr ' ' ','); do
      gpu-run -- timeout 1800 run_in.sh $be "/w/$bin/test-backend-ops test -b $dev -o $chunk 2>&1" >> "$R/tbo-$be.txt" 2>&1 \
        || echo "CHUNK_RC=$? ops=$chunk" >> "$R/tbo-$be.txt"
      sed -i 's/\x1b\[[0-9;]*m//g' "$R/tbo-$be.txt"   # test-backend-ops colours OK/FAIL
    done
    grep -E ': FAIL$' "$R/tbo-$be.txt" | sed -E 's/^ +//' > "$R/tbo-$be-failures.txt"
    log "tbo $be: OK=$(grep -cE ': OK$' $R/tbo-$be.txt) FAIL=$(wc -l < $R/tbo-$be-failures.txt) crashed_chunks=$(grep -c CHUNK_RC $R/tbo-$be.txt)"
  done
fi

# ---- 4. llama-bench ------------------------------------------------------------------------
bench_line() { grep -E '\| *(pp|tg)[0-9]+' "$1" | awk -F'|' '{gsub(/ +/," ",$(NF-2)); gsub(/ +/," ",$(NF-1)); printf "%s=%s;", $(NF-2), $(NF-1)}'; }
if ! skip bench; then
  for be in hip vulkan; do
    bin=build-$be$suffix/bin
    [ -x "$WORK/$bin/llama-bench" ] || continue
    dev=$(devname $be); [ -n "$dev" ] || { log "bench $be: no device"; continue; }
    if [ -n "$LLAMA8B" ]; then
      f=$R/bench-$be-llama8b.txt
      gpu-run -- timeout 1800 run_in.sh $be "/w/$bin/llama-bench -m /models/$LLAMA8B -dev $dev -ngl 99 -fa 0,1 -p 512 -n 128 -r 3 -t $THREADS -o md 2>&1" > "$f" 2>&1
      log "bench $be llama8b: $(bench_line "$f")"
    fi
    [ -f "$MODELS/$QWEN35" ] || { log "qwen35 model missing"; continue; }
    for nc in $QWEN_NCMOE; do
      f=$R/bench-$be-qwen35-ncmoe$nc.txt
      gpu-run -- timeout 2400 run_in.sh $be "/w/$bin/llama-bench -m /models/$QWEN35 -dev $dev -ngl 99 --n-cpu-moe $nc -fa 1 -p 512 -n 128 -r 2 -t $THREADS -o md 2>&1" > "$f" 2>&1
      if grep -qE '\| *tg128' "$f"; then log "bench $be qwen35 ncmoe=$nc: $(bench_line $f)"; break; fi
      log "bench $be qwen35 ncmoe=$nc failed: $(grep -iE 'error|failed|out of memory|unknown' $f | head -1)"
    done
  done
fi

# ---- 5. Strata ----------------------------------------------------------------------------
if ! skip strata; then
  pin=$(awk 'NF && $1 !~ /^#/ {print $1; exit}' "$SUP/engines/strata/UPSTREAM" 2>/dev/null)
  np=$(ls "$SUP"/engines/strata/patches/*.patch 2>/dev/null | wc -l)
  own="local/strata-gfx906:${pin}-p${np}"
  SIMG=${STRATA_IMG:-$(docker image inspect "$own" >/dev/null 2>&1 && echo "$own" || echo mixa3607/strata-gfx906:v0.2.31-rocm-10.1)}
  REF=${STRATA_REF:-$CI_ROOT/strata-ref/qwen4-iq4xs-$(echo "${SIMG##*:}" | tr '/:' '__').wh}
  mkdir -p "$R/strata" "$(dirname "$REF")"
  QENV=""; for v in QWEN4_DIR PACK MODEL PLE MTPDIR; do [ -n "${!v:-}" ] && QENV="$QENV -e $v=${!v}"; done
  [ -n "${STRATA_BIN:-}" ] && QENV="$QENV -e BIN=$STRATA_BIN"
  # bench/ab_run.sh runs inside the image; its logs go to the results dir, not into the repo
  srun() { WORK_DIR="${STRATA_WORK_DIR:-$SUP/bench}" gpu-run -- flock "${GFX906_CPU_LOCK:-/tmp/gfx906-cpu.lock}" timeout 900 "$SUP/bench/drun" --cpuset-cpus="${STRATA_CPUS:-0-29}" -v "$R/strata":/o $QENV \
             --entrypoint bash "$SIMG" -c "sed 's#/work/logs/ab#/o#g' /work/ab_run.sh > /tmp/ab.sh; bash /tmp/ab.sh $*"; }
  log "strata: image $SIMG ($(docker image inspect "$SIMG" --format '{{.Id}}' 2>/dev/null | cut -c8-19))"
  for i in $(seq 1 "${STRATA_REPS:-2}"); do srun "bench$i 1" >> "$R/strata/bench.txt" 2>&1; done
  grep -hE ' rc=' "$R/strata/summary.txt" 2>/dev/null | tee "$R/strata/runs.txt" | sed 's/^/  /' >> "$R/nightly.log"
  srun "parity 1 --deterministic --spec-follow ${STRATA_FOLLOW:-/work/follow.tok} --window-hashes /o/wh.txt --adapt-every 0" >> "$R/strata/parity-run.txt" 2>&1
  if [ ! -s "$R/strata/wh.txt" ]; then
    log "strata parity: no window hashes produced (models or follow file missing?) - see strata/parity-run.txt"
  elif [ ! -s "$REF" ]; then
    cp "$R/strata/wh.txt" "$REF"; log "strata parity: no reference yet, stored $REF ($(md5sum < "$REF" | cut -c1-8))"
  elif cmp -s "$REF" "$R/strata/wh.txt"; then
    log "strata parity: window hashes IDENTICAL to reference ($(md5sum < "$REF" | cut -c1-8))"
  else
    log "strata parity: window hashes DIFFER from reference $REF"
    python3 "$SUP/bench/whcmp.py" "$REF" "$R/strata/wh.txt" > "$R/strata/whcmp.txt" 2>&1 && sed 's/^/  /' "$R/strata/whcmp.txt" >> "$R/nightly.log"
  fi
  med=$(grep -oE 'decode=[0-9.]+' "$R/strata/runs.txt" | grep -v parity | cut -d= -f2 | sort -n | awk '{a[NR]=$1} END{if(NR) print a[int((NR+1)/2)]}')
  log "strata: decode median ${med:-n/a} tok/s over ${STRATA_REPS:-2} runs"
fi

# ---- 6. health again + summary ------------------------------------------------------------
gpu_health.sh "$R/health-post.txt"; hrc=$?
sudo -n journalctl -k -b --no-pager 2>/dev/null | tail -n +$((KLOG0 + 1)) | grep -iE 'amdgpu|kfd|drm' | grep -v 'hogged CPU' > "$R/klog-delta.txt"
log "health post rc=$hrc, new amdgpu kernel lines: $(wc -l < $R/klog-delta.txt)"
python3 "$HERE/summarize_ci.py" "$R" > "$R/SUMMARY.md" || exit 1
ln -sfn "$R" "$CI_ROOT/latest"
log "summary: $R/SUMMARY.md"
exit "$smoke_rc"
