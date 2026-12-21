#!/bin/bash
# lockrun.sh gpu|gpucpu CMD...      -- run one command (e.g. one sweep.sh / serve_batch.sh / llama_np.sh run) under ONE
# lockrun.sh gpu|gpucpu -f CMDFILE  -- hold of the shared GPU lock (gpucpu: also the CPU lock, for runs that compute experts
#                                      on the CPU), with LOCKED=1 so the scripts do not take the locks again; with -f every
#                                      non-empty line of CMDFILE is run in order (a group of runs).  knob.sh reset at the end.
# Env: GFX906_GPU_LOCK (/tmp/gfx906-gpu.lock), GFX906_CPU_LOCK (/tmp/gfx906-cpu.lock)
mode=$1; shift
[ "$1" = -f ] && set -- -f "$(cd "$(dirname "$2")" && pwd)/$(basename "$2")"   # absolute before the cd
cd "$(dirname "$0")" || exit 1
exec 8>"${GFX906_GPU_LOCK:-/tmp/gfx906-gpu.lock}"; flock 8
[ "$mode" = gpucpu ] && { exec 9>"${GFX906_CPU_LOCK:-/tmp/gfx906-cpu.lock}"; flock 9; }
export LOCKED=1
if [ "$1" = -f ]; then
  echo "[$mode] locks $(date -Is): group $2"
  while IFS= read -r l; do [ -n "$l" ] && bash -c "$l"; done < "$2"
else
  echo "[$mode] locks $(date -Is): $*"
  bash -c "$*"
fi
./knob.sh reset; echo "[$mode] released $(date -Is)"
