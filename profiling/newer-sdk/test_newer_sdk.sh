#!/bin/bash
# test_newer_sdk.sh [SDK_REF] - (env BUILD_ROCR=1: also ROCr from the same commit) does a newer rocprofiler-sdk fix the --kernel-trace
# deadlock without the DEBUG_HIP_FORCE_GRAPH_QUEUES=1 recipe?
#  1. build the throw-away image (Dockerfile here) with rocprofiler-sdk @ SDK_REF
#  2. doorbell_repro (graph + fork/join, 10 layers): image SDK vs new SDK
#  3. Strata (image engine, Qwen4 bench arm, 32 tokens) under the new SDK, default
#     graph scheduling, with hang detection (../strata_rocprof_probe.sh)
# The build takes the CPU lock (/tmp/gfx906-cpu.lock); GPU runs take the GPU lock.
# Env: OUT (default $CI_ROOT/newer-sdk-<date>), JOBS, CPUS, STRATA (1 = run step 3)
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); PROF=$(cd "$HERE/.." && pwd); REPO=$(cd "$PROF/.." && pwd)
SDK_REF=${1:-6cdcc6a08813ca7940f0ba5b5fb48ae70116b712}
CI_ROOT=${CI_ROOT:-$HOME/gfx906-ci}
OUT=${OUT:-$CI_ROOT/newer-sdk-$(date +%Y%m%d-%H%M)}; mkdir -p "$OUT"
TAG=local/rocprofiler-sdk-new:${SDK_REF:0:10}-rocr${BUILD_ROCR:-1}
export PATH=$REPO/bench/bin:$PATH
echo "== 1. build $TAG"
flock "${GFX906_CPU_LOCK:-/tmp/gfx906-cpu.lock}" nice -n 19 docker buildx build --load --progress=plain --build-arg SDK_REF="$SDK_REF" --build-arg BUILD_ROCR="${BUILD_ROCR:-1}" \
  --build-arg JOBS="${JOBS:-8}" --build-arg CPUS="${CPUS:-16-29}" -t "$TAG" "$HERE" > "$OUT/build.log" 2>&1 \
  || { echo BUILD FAILED; tail -40 "$OUT/build.log"; exit 1; }
rm -rf "$OUT/sdk"; c=$(docker create "$TAG"); docker cp "$c":/opt/rocprofiler-sdk-new "$OUT/sdk" >/dev/null; docker rm "$c" >/dev/null
echo "SDK commit: $(cat "$OUT/sdk/SDK_COMMIT")"; "$OUT/sdk/bin/rocprofv3" --version 2>/dev/null | head -3
echo "== 2. doorbell_repro"
docker run --rm --entrypoint bash "$TAG" -c "ls /opt/rocprofiler-sdk-new/lib | grep -E \"hsa-runtime64.so.1$|rocprofiler-sdk.so.1$\"" | sed "s/^/  installed: /"
mkdir -p "$PROF/bin"
flock "${GFX906_CPU_LOCK:-/tmp/gfx906-cpu.lock}" nice -n 19 docker run --rm --cpuset-cpus="${CPUS:-16-29}" -u "$(id -u):$(id -g)" -v "$PROF":/p --entrypoint hipcc "$TAG" \
  -O2 -w --offload-arch=gfx906 /p/doorbell_repro.hip -o /p/bin/doorbell_repro
ARGS="--graph --fork --layers 10 --release host --pre 4 --tail 4 --iters 5 --host-timeout 8 --dev-timeout 10"
gpu-run -- bash -c '
  OUT=$1; TAG=$2; PROF=$3; shift 3; ARGS="$*"
  # the new SDK needs the ROCr of the same commit; libamdhip64 has an RPATH to the image ROCr,
  # so LD_LIBRARY_PATH is not enough: preload it (old SDK + new ROCr still hangs: the fix is in the SDK)
  NEWENV="LD_PRELOAD=/opt/rocprofiler-sdk-new/lib/libhsa-runtime64.so.1 LD_LIBRARY_PATH=/opt/rocprofiler-sdk-new/lib:/opt/rocm/lib"
  for sdk in image new; do for env in "" "DEBUG_HIP_FORCE_GRAPH_QUEUES=1" "ROCPROFILER_ASYNC_SIGNAL_HANDLER_THREADS=64"; do
    R=rocprofv3; [ $sdk = new ] && R="env $NEWENV /opt/rocprofiler-sdk-new/bin/rocprofv3"
    n=$sdk-${env%%=*}; n=${n%-}
    timeout -k 5 60 docker run --rm --device=/dev/kfd --device=/dev/dri --group-add 44 --group-add 990 -u $(id -u):$(id -g) \
      -v "$PROF":/p:ro -v "$OUT":/o -w /o -e HOME=/o --entrypoint bash "$TAG" -c \
      "env $env $R --kernel-trace -d /o/$n -o run --output-format csv -- /p/bin/doorbell_repro $ARGS" > "$OUT/$n.log" 2>&1
    rc=$?; k=$(cat "$OUT/$n"/*kernel_trace.csv 2>/dev/null | wc -l)
    echo "$n rc=$rc kernel_trace_lines=$k $(grep -E "^(RESULT|HANG)" "$OUT/$n.log")"
  done; done' rt "$OUT" "$TAG" "$PROF" $ARGS | tee "$OUT/repro.txt"
if [ "${STRATA:-1}" = 1 ]; then
  echo "== 3. Strata under the new SDK (no FORCE_GRAPH_QUEUES)"
  OUT="$OUT" HANG_S=${HANG_S:-180} BIN_MOUNT="-v $OUT/sdk:/opt/rocprofiler-sdk-new:ro" \
    "$PROF/strata_rocprof_probe.sh" strata-newsdk \
    "env LD_PRELOAD=/opt/rocprofiler-sdk-new/lib/libhsa-runtime64.so.1 LD_LIBRARY_PATH=/opt/rocprofiler-sdk-new/lib:/opt/rocm/lib /opt/rocprofiler-sdk-new/bin/rocprofv3 --kernel-trace -d /o/strata-newsdk -o run --output-format csv --" \
    | tee "$OUT/strata.txt"
  grep -cE "still waiting" "$OUT/strata-newsdk.log" 2>/dev/null | sed 's/^/async-handler "still waiting" lines: /'
  wc -l "$OUT"/strata-newsdk/*kernel_trace.csv 2>/dev/null
fi
echo "results in $OUT"
