#!/bin/bash
# run_in.sh hip|vulkan|rocm "<shell command>"
# Run a command in the HIP build image (with /dev/kfd), the Vulkan image (RADV,
# /dev/dri only) or the plain ROCm image, CPU-pinned and niced.  Does NOT take
# the GPU lock: wrap with bench/bin/gpu-run.
# Mounts: $WORK -> /w (ro), $MODELS -> /models (ro), support repo -> /s (ro)
set -u
HERE=$(cd "$(dirname "$0")" && pwd); SUP=$(cd "$HERE/.." && pwd)
WORK=${WORK:-$HOME/gfx906-ci/work}; MODELS=${MODELS:-/models}; CPUS=${CPUS:-16-29}
HIP_IMG=${HIP_IMG:-local/strata-gfx906-build:rocm10.1}
VK_IMG=${VK_IMG:-local/gfx906-vulkan-build:u2604}
ROCM_IMG=${ROCM_IMG:-mixa3607/rocm-gfx906:10.1-complete}
kind=$1; shift
common=(--rm --cpuset-cpus="$CPUS" -u "$(id -u):$(id -g)" --group-add 44 --group-add 990
        -v "$WORK":/w:ro -v "$MODELS":/models:ro -v "$SUP":/s:ro ${RUN_IN_EXTRA:-})
kfd=(--device=/dev/kfd --device=/dev/dri --ipc=host --ulimit memlock=-1 --security-opt seccomp=unconfined)
case $kind in
  hip)    exec nice -n 19 docker run "${common[@]}" "${kfd[@]}" --entrypoint bash "$HIP_IMG" -c "$*" ;;
  rocm)   exec nice -n 19 docker run "${common[@]}" "${kfd[@]}" --entrypoint bash "$ROCM_IMG" -c "$*" ;;
  vulkan) exec nice -n 19 docker run "${common[@]}" --device=/dev/dri "$VK_IMG" bash -c "$*" ;;
  *) echo "usage: run_in.sh hip|vulkan|rocm CMD" >&2; exit 2 ;;
esac
