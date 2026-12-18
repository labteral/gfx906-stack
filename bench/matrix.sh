#!/bin/bash
# matrix.sh TAG REPS "name|binary|ENV=.. ENV=..|engine args" ...   interleaved arms, then window-hash parity per arm
# Env: WORK_DIR (default: this script's directory), BUILD_DIR (host dir with the engine binaries, default $HOME/gfx906-build)
# gdrun = drun under the shared GPU lock.  WH_BASE: baseline window-hash file for whcmp.py (default logs/wh_m1_base.txt)
WORK_DIR=${WORK_DIR:-$(cd "$(dirname "$0")" && pwd)}; BUILD_DIR=${BUILD_DIR:-$HOME/gfx906-build}
cd "$WORK_DIR"
tag=$1; reps=$2; shift 2
run_arm() {  # arm suffix [extra args...]
  local arm=$1 sfx=$2; shift 2
  IFS="|" read n b e a <<< "$arm"; local ea=(); for kv in $e; do ea+=(-e "$kv"); done
  ./gdrun -v "$BUILD_DIR":/b -e BIN=/b/$b "${ea[@]}" -e TOKFILE=${TOKFILE:-/work/qwen4_prompt.tok} -e MAXNEW=${MAXNEW:-256} --entrypoint bash mixa3607/strata-gfx906:v0.2.31-rocm-10.1 /work/ab_run.sh ${tag}_${sfx}$n 1 $a "$@" | tail -1
}
for r in $(seq 1 $reps); do for arm in "$@"; do run_arm "$arm" "" ; done; done
if [ "${WH:-1}" = 1 ]; then
for arm in "$@"; do
  n=${arm%%|*}
  run_arm "$arm" "wh_" --spec-follow /work/follow.tok --window-hashes /work/logs/wh_${tag}_$n.txt --adapt-every 0
  echo "  wh $n: $(md5sum < logs/wh_${tag}_$n.txt | cut -c1-8) $(python3 whcmp.py ${WH_BASE:-logs/wh_m1_base.txt} logs/wh_${tag}_$n.txt | sed 's/.*argmax/argmax/')"
done
fi
