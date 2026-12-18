#!/bin/bash
# run_repro.sh - build doorbell_repro and run it plain and under several
# profiler configurations; one line per case in $OUT/summary.tsv.
# Run it under the shared GPU lock for the whole matrix: ../bench/bin/gpu-run -- profiling/run_repro.sh
# Env: OUT (default $CI_ROOT/profiling-<date>, CI_ROOT default $HOME/gfx906-ci), IMG, CASES (regex filter),
#      DRUN (docker run helper with /dev/kfd, default ../bench/drun)
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
SUP=$(cd "$HERE/.." && pwd)
IMG=${IMG:-mixa3607/rocm-gfx906:10.1-complete}
CI_ROOT=${CI_ROOT:-$HOME/gfx906-ci}
OUT=${OUT:-$CI_ROOT/profiling-$(date +%Y%m%d-%H%M)}
DRUN=${DRUN:-$SUP/bench/drun}
CASES=${CASES:-.}
mkdir -p "$OUT" "$HERE/bin"
U="$(id -u):$(id -g)"
nice -n 19 docker run --rm --cpuset-cpus=${CPUS:-16-29} -u "$U" -v "$SUP":/s --entrypoint bash "$IMG" -c \
  "hipcc -O2 -w --offload-arch=gfx906 /s/profiling/doorbell_repro.hip -o /s/profiling/bin/doorbell_repro" || exit 1

# name | profiler prefix (inside container, may be empty) | repro args
# repro host watchdog 20 s, device wait bail-out 30 s, outer timeout 120 s.
read -r -d '' MATRIX <<'EOF'
plain-stream-host-w1||--release host --waiters 1 --pre 8 --tail 8 --iters 10 --host-timeout 10 --dev-timeout 15
kt-stream-host-w1|rocprofv3 --kernel-trace -d /o/kt-stream-host-w1 -o run --output-format csv --|--release host --waiters 1 --pre 8 --tail 8 --iters 10 --host-timeout 10 --dev-timeout 15
plain-graph-host-w1||--graph --release host --waiters 1 --pre 8 --tail 8 --iters 10 --host-timeout 10 --dev-timeout 15
kt-graph-host-w1|rocprofv3 --kernel-trace -d /o/kt-graph-host-w1 -o run --output-format csv --|--graph --release host --waiters 1 --pre 8 --tail 8 --iters 10 --host-timeout 10 --dev-timeout 15
plain-stream-host-w8||--release host --waiters 8 --pre 8 --tail 8 --iters 10 --host-timeout 10 --dev-timeout 15
kt-stream-host-w8|rocprofv3 --kernel-trace -d /o/kt-stream-host-w8 -o run --output-format csv --|--release host --waiters 8 --pre 8 --tail 8 --iters 10 --host-timeout 10 --dev-timeout 15
plain-graph-host-w8||--graph --release host --waiters 8 --pre 8 --tail 8 --iters 10 --host-timeout 10 --dev-timeout 15
kt-graph-host-w8|rocprofv3 --kernel-trace -d /o/kt-graph-host-w8 -o run --output-format csv --|--graph --release host --waiters 8 --pre 8 --tail 8 --iters 10 --host-timeout 10 --dev-timeout 15
plain-stream-hostfunc-w1||--release hostfunc --waiters 1 --pre 8 --tail 8 --iters 10 --host-timeout 10 --dev-timeout 15
kt-stream-hostfunc-w1|rocprofv3 --kernel-trace -d /o/kt-stream-hostfunc-w1 -o run --output-format csv --|--release hostfunc --waiters 1 --pre 8 --tail 8 --iters 10 --host-timeout 10 --dev-timeout 15
plain-graph-hostfunc-w1||--graph --release hostfunc --waiters 1 --pre 8 --tail 8 --iters 10 --host-timeout 10 --dev-timeout 15
kt-graph-hostfunc-w1|rocprofv3 --kernel-trace -d /o/kt-graph-hostfunc-w1 -o run --output-format csv --|--graph --release hostfunc --waiters 1 --pre 8 --tail 8 --iters 10 --host-timeout 10 --dev-timeout 15
plain-stream-hostfunc-w8||--release hostfunc --waiters 8 --pre 8 --tail 8 --iters 10 --host-timeout 10 --dev-timeout 15
kt-stream-hostfunc-w8|rocprofv3 --kernel-trace -d /o/kt-stream-hostfunc-w8 -o run --output-format csv --|--release hostfunc --waiters 8 --pre 8 --tail 8 --iters 10 --host-timeout 10 --dev-timeout 15
plain-graph-hostfunc-w8||--graph --release hostfunc --waiters 8 --pre 8 --tail 8 --iters 10 --host-timeout 10 --dev-timeout 15
kt-graph-hostfunc-w8|rocprofv3 --kernel-trace -d /o/kt-graph-hostfunc-w8 -o run --output-format csv --|--graph --release hostfunc --waiters 8 --pre 8 --tail 8 --iters 10 --host-timeout 10 --dev-timeout 15
plain-stream-kernel-w1||--release kernel --waiters 1 --pre 8 --tail 8 --iters 10 --host-timeout 10 --dev-timeout 15
kt-stream-kernel-w1|rocprofv3 --kernel-trace -d /o/kt-stream-kernel-w1 -o run --output-format csv --|--release kernel --waiters 1 --pre 8 --tail 8 --iters 10 --host-timeout 10 --dev-timeout 15
plain-graph-kernel-w1||--graph --release kernel --waiters 1 --pre 8 --tail 8 --iters 10 --host-timeout 10 --dev-timeout 15
kt-graph-kernel-w1|rocprofv3 --kernel-trace -d /o/kt-graph-kernel-w1 -o run --output-format csv --|--graph --release kernel --waiters 1 --pre 8 --tail 8 --iters 10 --host-timeout 10 --dev-timeout 15
plain-stream-kernel-w8||--release kernel --waiters 8 --pre 8 --tail 8 --iters 10 --host-timeout 10 --dev-timeout 15
kt-stream-kernel-w8|rocprofv3 --kernel-trace -d /o/kt-stream-kernel-w8 -o run --output-format csv --|--release kernel --waiters 8 --pre 8 --tail 8 --iters 10 --host-timeout 10 --dev-timeout 15
plain-graph-kernel-w8||--graph --release kernel --waiters 8 --pre 8 --tail 8 --iters 10 --host-timeout 10 --dev-timeout 15
kt-graph-kernel-w8|rocprofv3 --kernel-trace -d /o/kt-graph-kernel-w8 -o run --output-format csv --|--graph --release kernel --waiters 8 --pre 8 --tail 8 --iters 10 --host-timeout 10 --dev-timeout 15
plain-stream-synckernel-w1||--release synckernel --waiters 1 --pre 8 --tail 8 --iters 10 --host-timeout 10 --dev-timeout 15
kt-stream-synckernel-w1|rocprofv3 --kernel-trace -d /o/kt-stream-synckernel-w1 -o run --output-format csv --|--release synckernel --waiters 1 --pre 8 --tail 8 --iters 10 --host-timeout 10 --dev-timeout 15
plain-graph-synckernel-w1||--graph --release synckernel --waiters 1 --pre 8 --tail 8 --iters 10 --host-timeout 10 --dev-timeout 15
kt-graph-synckernel-w1|rocprofv3 --kernel-trace -d /o/kt-graph-synckernel-w1 -o run --output-format csv --|--graph --release synckernel --waiters 1 --pre 8 --tail 8 --iters 10 --host-timeout 10 --dev-timeout 15
plain-stream-synckernel-w8||--release synckernel --waiters 8 --pre 8 --tail 8 --iters 10 --host-timeout 10 --dev-timeout 15
kt-stream-synckernel-w8|rocprofv3 --kernel-trace -d /o/kt-stream-synckernel-w8 -o run --output-format csv --|--release synckernel --waiters 8 --pre 8 --tail 8 --iters 10 --host-timeout 10 --dev-timeout 15
plain-graph-synckernel-w8||--graph --release synckernel --waiters 8 --pre 8 --tail 8 --iters 10 --host-timeout 10 --dev-timeout 15
kt-graph-synckernel-w8|rocprofv3 --kernel-trace -d /o/kt-graph-synckernel-w8 -o run --output-format csv --|--graph --release synckernel --waiters 8 --pre 8 --tail 8 --iters 10 --host-timeout 10 --dev-timeout 15
plain-stream-kernel-hostfunc-w1||--release kernel-hostfunc --waiters 1 --pre 8 --tail 8 --iters 10 --host-timeout 10 --dev-timeout 15
kt-stream-kernel-hostfunc-w1|rocprofv3 --kernel-trace -d /o/kt-stream-kernel-hostfunc-w1 -o run --output-format csv --|--release kernel-hostfunc --waiters 1 --pre 8 --tail 8 --iters 10 --host-timeout 10 --dev-timeout 15
plain-graph-kernel-hostfunc-w1||--graph --release kernel-hostfunc --waiters 1 --pre 8 --tail 8 --iters 10 --host-timeout 10 --dev-timeout 15
kt-graph-kernel-hostfunc-w1|rocprofv3 --kernel-trace -d /o/kt-graph-kernel-hostfunc-w1 -o run --output-format csv --|--graph --release kernel-hostfunc --waiters 1 --pre 8 --tail 8 --iters 10 --host-timeout 10 --dev-timeout 15
plain-stream-kernel-hostfunc-w8||--release kernel-hostfunc --waiters 8 --pre 8 --tail 8 --iters 10 --host-timeout 10 --dev-timeout 15
kt-stream-kernel-hostfunc-w8|rocprofv3 --kernel-trace -d /o/kt-stream-kernel-hostfunc-w8 -o run --output-format csv --|--release kernel-hostfunc --waiters 8 --pre 8 --tail 8 --iters 10 --host-timeout 10 --dev-timeout 15
plain-graph-kernel-hostfunc-w8||--graph --release kernel-hostfunc --waiters 8 --pre 8 --tail 8 --iters 10 --host-timeout 10 --dev-timeout 15
kt-graph-kernel-hostfunc-w8|rocprofv3 --kernel-trace -d /o/kt-graph-kernel-hostfunc-w8 -o run --output-format csv --|--graph --release kernel-hostfunc --waiters 8 --pre 8 --tail 8 --iters 10 --host-timeout 10 --dev-timeout 15
kt-thr16|env ROCPROFILER_ASYNC_SIGNAL_HANDLER_THREADS=16 rocprofv3 --kernel-trace -d /o/kt-thr16 -o run --output-format csv --|--graph --release synckernel --waiters 8 --pre 8 --tail 8 --iters 10 --host-timeout 10 --dev-timeout 15
kt-thr64|env ROCPROFILER_ASYNC_SIGNAL_HANDLER_THREADS=64 rocprofv3 --kernel-trace -d /o/kt-thr64 -o run --output-format csv --|--graph --release synckernel --waiters 8 --pre 8 --tail 8 --iters 10 --host-timeout 10 --dev-timeout 15
hiptrace-dl|rocprofv3 --hip-runtime-trace -d /o/hiptrace-dl -o run --output-format csv --|--graph --release synckernel --waiters 8 --pre 8 --tail 8 --iters 10 --host-timeout 10 --dev-timeout 15
memcpy-dl|rocprofv3 --memory-copy-trace -d /o/memcpy-dl -o run --output-format csv --|--graph --release synckernel --waiters 8 --pre 8 --tail 8 --iters 10 --host-timeout 10 --dev-timeout 15
kt-serial-dl|rocprofv3 --kernel-trace --kernel-serialization -d /o/kt-serial-dl -o run --output-format csv --|--graph --release synckernel --waiters 8 --pre 8 --tail 8 --iters 10 --host-timeout 10 --dev-timeout 15
sys-sample-dl|rocprof-sys-sample -o /o/sys-sample-dl --|--graph --release synckernel --waiters 8 --pre 8 --tail 8 --iters 10 --host-timeout 10 --dev-timeout 15
sys-sample-kt-dl|env ROCPROFSYS_ROCM_DOMAINS=hip_runtime_api,kernel_dispatch rocprof-sys-sample -o /o/sys-sample-kt-dl --|--graph --release synckernel --waiters 8 --pre 8 --tail 8 --iters 10 --host-timeout 10 --dev-timeout 15
EOF

printf 'case\trc\tseconds\tresult\n' > "$OUT/summary.tsv"
run_case() {
  local name=$1 prof=$2 args=$3
  echo "$name" | grep -qE "$CASES" || return 0
  local t0=$(date +%s%N)
  timeout -k 10 ${CASE_TIMEOUT:-90} "$DRUN" -u "$U" -v "$SUP":/s -v "$OUT":/o -w /o \
      -e HOME=/o --entrypoint bash "$IMG" -c "$prof /s/profiling/bin/doorbell_repro $args" > "$OUT/$name.log" 2>&1
  local rc=$?
  local dt=$(awk -v a="$t0" -v b="$(date +%s%N)" 'BEGIN{printf "%.1f", (b-a)/1e9}')
  local res=$(grep -E '^(RESULT|HANG)' "$OUT/$name.log" | tail -1)
  [ $rc = 124 ] && res="${res:-TIMEOUT(outer 120s) no result line}"
  printf '%s\t%s\t%s\t%s\n' "$name" "$rc" "$dt" "${res:-see log}" | tee -a "$OUT/summary.tsv"
}
while IFS='|' read -r name prof args; do
  [ -n "$name" ] && run_case "$name" "$prof" "$args"
done <<< "$MATRIX"
echo "summary: $OUT/summary.tsv"
