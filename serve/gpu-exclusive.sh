#!/bin/bash
# gpu-exclusive.sh CMD...  - run CMD with the GPU to itself: take the shared GPU lock, stop the serving
# service while CMD runs (it holds most of the VRAM) and start it again afterwards if it was running.
# Environment: SERVICE (default qwen4-gfx906.service), GPU_LOCK (default /tmp/gfx906-gpu.lock).
SERVICE=${SERVICE:-qwen4-gfx906.service}
GPU_LOCK=${GPU_LOCK:-/tmp/gfx906-gpu.lock}
exec flock "$GPU_LOCK" bash -c '
  svc=$1; shift
  was=0
  if systemctl is-active --quiet "$svc"; then was=1; sudo -n systemctl stop "$svc"; fi
  "$@"; rc=$?
  [ $was = 1 ] && sudo -n systemctl start "$svc"
  exit $rc' _ "$SERVICE" "$@"
