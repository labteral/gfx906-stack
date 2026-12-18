#!/bin/bash
# strata_rocprof_probe.sh NAME "<profiler prefix>" [extra engine args...]
# Runs the Strata q4_lite engine (image v0.2.31 or $BIN) for a short decode under
# a profiler prefix.  If it has not finished after $HANG_S seconds, dumps all host
# thread stacks with rocgdb (inside the same container) and kills it.
# (rocgdb does not start in the ROCm 10.1 images; the per-thread kernel wait
# channels in NAME.threads.txt and the engine log are what remains.)
# Takes the GPU lock itself.  Results in $OUT/NAME.{log,threads.txt,stacks.txt,engine.log}.
# Env: MODELS (/models), WORK_DIR (../bench, must contain ab_run.sh and the prompt),
#      QWEN4_DIR/PACK/MODEL/PLE/MTPDIR (passed to ab_run.sh), BIN, BIN_MOUNT, IMG, MAXNEW (32),
#      HANG_S (150), OUT (default $CI_ROOT/profiling-strata, CI_ROOT default $HOME/gfx906-ci)
# Example: strata_rocprof_probe.sh kt "rocprofv3 --kernel-trace -d /o/kt -o run --output-format csv --"
set -uo pipefail
NAME=$1; PROF=$2; shift 2
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(cd "$HERE/.." && pwd)
CI_ROOT=${CI_ROOT:-$HOME/gfx906-ci}
OUT=${OUT:-$CI_ROOT/profiling-strata}
export MODELS=${MODELS:-/models} WORK_DIR=${WORK_DIR:-$REPO/bench}
IMG=${IMG:-mixa3607/strata-gfx906:v0.2.31-rocm-10.1}
HANG_S=${HANG_S:-150}
mkdir -p "$OUT"
C=strata-prof-$NAME-$$
export PATH=$REPO/bench/bin:$PATH
gpu-run --max-wait ${MAXWAIT:-1800} -- bash -c '
  C=$1; OUT=$2; IMG=$3; PROF=$4; NAME=$5; HANG_S=$6; shift 6
  docker run -d --name "$C" --device=/dev/kfd --device=/dev/dri --group-add 44 --group-add 990 --ipc=host \
    --ulimit memlock=-1 --security-opt seccomp=unconfined --cap-add SYS_PTRACE \
    -v "$MODELS":/models:ro -v "$WORK_DIR":/work:ro -v "$OUT":/o ${BIN_MOUNT:-} \
    ${QWEN4_DIR:+-e QWEN4_DIR=$QWEN4_DIR} ${PACK:+-e PACK=$PACK} ${MODEL:+-e MODEL=$MODEL} ${PLE:+-e PLE=$PLE} ${MTPDIR:+-e MTPDIR=$MTPDIR} \
    -e MAXNEW=${MAXNEW:-32} -e PROF_CMD="$PROF" ${BIN:+-e BIN=$BIN} \
    --entrypoint bash "$IMG" -c "sed \"s#/work/logs/ab#/o/ab#g\" /work/ab_run.sh > /tmp/ab.sh; bash /tmp/ab.sh $NAME 1 $* ; cp /o/ab/$NAME.r1.log /o/$NAME.engine.log" >/dev/null
  t0=$(date +%s)
  while [ "$(docker inspect -f "{{.State.Running}}" "$C" 2>/dev/null)" = true ]; do
    if [ $(( $(date +%s) - t0 )) -ge "$HANG_S" ]; then
      echo "HANG after ${HANG_S}s: dumping stacks" | tee "$OUT/$NAME.result"
      pid=$(docker exec "$C" pgrep -f -n "strata --pack" || docker exec "$C" pgrep -n strata)
      docker exec "$C" bash -c "cat /proc/$pid/status | grep -E \"State|Threads\"; for t in /proc/$pid/task/*; do echo \"\$(cat \$t/comm) \$(cat \$t/wchan) \$(cat \$t/stat | cut -d\" \" -f3)\"; done | sort | uniq -c" > "$OUT/$NAME.threads.txt" 2>&1
      timeout 120 docker exec "$C" /opt/rocm/bin/rocgdb -p "$pid" -batch -ex "set pagination off" -ex "info threads" -ex "thread apply all bt 25" > "$OUT/$NAME.stacks.txt" 2>&1
      docker kill "$C" >/dev/null
      break
    fi
    sleep 2
  done
  docker logs "$C" > "$OUT/$NAME.log" 2>&1
  [ -f "$OUT/$NAME.result" ] || echo "FINISHED in $(( $(date +%s) - t0 ))s rc=$(docker inspect -f "{{.State.ExitCode}}" "$C")" > "$OUT/$NAME.result"
  docker rm -f "$C" >/dev/null 2>&1
  cat "$OUT/$NAME.result"
' probe "$C" "$OUT" "$IMG" "$PROF" "$NAME" "$HANG_S" "$@"
