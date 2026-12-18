#!/bin/bash
# strata_serve_prof.sh NAME - kernel trace of Strata's decode with rocprofv3 using
# the working recipe of README.md.  Takes the shared GPU lock (bench/bin/gpu-run).
#
# The engine runs in --serve mode (Qwen4-35B-A3B UD-IQ4_XS, the bench/ab_run.sh
# standard arm), answers NREQ GEN requests; once every request is answered and the
# GPU is idle it gets KILL_SIG, so rocprofv3 finalizes from its signal handler while
# HSA is still alive (a normal exit crashes the profiler during HSA teardown and
# writes nothing: "hsa_amd_profiling_get_dispatch_time ... INVALID_SIGNAL").
#
# Env: MODELS (host model dir, default /models), WORK_DIR (bench dir with the prompt,
#      default ../bench), QWEN4_DIR / PACK / MODEL / PLE / MTPDIR / PROF (as in bench/ab_run.sh),
#      TOKFILE (prompt token file inside the container, default /work/qwen4_prompt.tok),
#      OUT (default $CI_ROOT/profiling-strata, CI_ROOT default $HOME/gfx906-ci),
#      IMG (default mixa3607/strata-gfx906:v0.2.31-rocm-10.1), BIN (engine inside the image),
#      MAXNEW (256), NREQ (2), IDLE_S (60), PERIOD ("start:dur:1", optional -P window),
#      KILL_SIG (default INT; empty = let the engine exit by itself), EXTRA_ENV (docker -e ...)
set -uo pipefail
NAME=${1:?usage: strata_serve_prof.sh NAME}
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(cd "$HERE/.." && pwd)
CI_ROOT=${CI_ROOT:-$HOME/gfx906-ci}
OUT=${OUT:-$CI_ROOT/profiling-strata}; mkdir -p "$OUT"
MODELS=${MODELS:-/models}; WORK_DIR=${WORK_DIR:-$REPO/bench}
IMG=${IMG:-mixa3607/strata-gfx906:v0.2.31-rocm-10.1}
Q=${QWEN4_DIR:-/models/Qwen4-35B-A3B-UD-IQ4_XS}
PACK=${PACK:-$Q/pack}; MODEL=${MODEL:-$Q/trunk40.gguf}; PLE=${PLE:-$Q/Qwen4-35B-A3B-PLE-Q4.gguf}
MTPDIR=${MTPDIR:-$Q/mtp}; PROF=${PROF:-/opt/strata/terminal/data/qwen4_strp_ranks.bin}
TOKFILE=${TOKFILE:-/work/qwen4_prompt.tok}
P=""; [ -n "${PERIOD:-}" ] && P="-P $PERIOD"
SIG=${KILL_SIG-INT}
export PATH=$REPO/bench/bin:$PATH
gpu-run -- timeout -k 10 "${TIMEOUT_S:-400}" docker run --rm --device=/dev/kfd --device=/dev/dri --group-add 44 --group-add 990 --ipc=host \
  --ulimit memlock=-1 --security-opt seccomp=unconfined -v "$MODELS":/models:ro -v "$WORK_DIR":/work:ro -v "$OUT":/o \
  -e DEBUG_HIP_FORCE_GRAPH_QUEUES=1 ${EXTRA_ENV:-} --entrypoint bash "$IMG" -c "
    ulimit -l unlimited
    E=\$(dirname \$(find /opt/strata/components/shapes/q4_lite -type f -name strata | head -1)); export LD_LIBRARY_PATH=\$E
    ids=\$(tr -d ' \n' < $TOKFILE)
    { for i in \$(seq 1 ${NREQ:-2}); do echo \"GEN ${MAXNEW:-256} ckpt=0 \$ids\"; done; sleep ${IDLE_S:-60}; } | \
    rocprofv3 --kernel-trace --stats $P -d /o/$NAME -o run --output-format csv -- ${BIN:-\$E/strata} \
      --pack $PACK --native $MODEL --ple-gguf $PLE --ple-io ram \
      --expert-profile $PROF --expert-cache auto --max-context 262144 \
      --kv q4_0 --spec 4 --prefill 2048 --gpu 0 --kv-grow --mtp $MTPDIR --serve \
      > /o/$NAME.serve.out 2> /o/$NAME.serve.err &
    pp=\$!
    if [ -n \"$SIG\" ]; then
      for t in \$(seq 1 300); do [ \$(grep -c ^DONE /o/$NAME.serve.out 2>/dev/null) -ge ${NREQ:-2} ] && break; sleep 1; done
      sleep 3; pid=\$(pgrep -f -n 'strata --pack'); echo signalling \$pid with $SIG
      kill -$SIG \$pid
    fi
    wait \$pp; echo rc=\$?" > "$OUT/$NAME.result" 2>&1
cat "$OUT/$NAME.result"
grep -E '^F[0-9]{4}' "$OUT/$NAME.serve.err" | head -2
wc -l "$OUT/$NAME"/*kernel_trace.csv 2>/dev/null
