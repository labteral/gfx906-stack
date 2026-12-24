#!/bin/bash
# gpu-exclusive.sh CMD...  - run CMD with the GPU to itself on a card that is also serving.
# Takes the shared GPU lock, stops the serving service while CMD runs (it holds most of the VRAM) and starts it
# again afterwards. When several callers queue on the lock, the service is restarted only after the last one, so
# back-to-back batches do not reload the model in between.
# CMD is killed after GPU_HOLD_MAX seconds (default 2700), so a hung job cannot keep the card and the service down.
# Environment: SERVICES (space-separated units of which at most one runs; default qwen4-gfx906.service),
#              GPU_LOCK (default /tmp/gfx906-gpu.lock), GPU_HOLD_MAX.
SERVICES=${SERVICES:-${SERVICE:-qwen4-gfx906.service}}
GPU_LOCK=${GPU_LOCK:-/tmp/gfx906-gpu.lock}
STATE=${GPU_LOCK}.d
# A batch started from inside another batch inherits its open lock files and would wait for itself for ever:
# close every inherited descriptor that points to a lock file.
for fd in /proc/$$/fd/*; do
  case "$(readlink "$fd" 2>/dev/null)" in "$GPU_LOCK"|/tmp/gfx906-cpu.lock) n=${fd##*/}; eval "exec $n>&-" ;; esac
done
mkdir -p "$STATE/waiters"
me=$STATE/waiters/$$
: > "$me"
trap 'rm -f "$me"' EXIT
flock -o "$GPU_LOCK" bash -c '
  services=$1 state=$2 me=$3; shift 3
  rm -f "$me"
  for svc in $services; do
    if systemctl is-active --quiet "$svc" || [ "$(systemctl show -p ActiveState --value "$svc")" = activating ]; then
      echo "$svc" > "$state/wanted"
      sudo -n systemctl stop "$svc"
    fi
    sudo -n systemctl reset-failed "$svc" 2>/dev/null
  done
  timeout --kill-after=30 "${GPU_HOLD_MAX:-2700}" "$@"; rc=$?
  if [ $rc = 124 ] || [ $rc = 137 ]; then echo "gpu-exclusive: command killed after ${GPU_HOLD_MAX:-2700} s" >&2; fi
  if [ -e "$state/wanted" ]; then
    waiting=0
    for w in "$state"/waiters/*; do
      [ -e "$w" ] || continue
      if kill -0 "$(basename "$w")" 2>/dev/null; then waiting=1; else rm -f "$w"; fi
    done
    if [ $waiting = 0 ]; then
      svc=$(cat "$state/wanted"); rm -f "$state/wanted"
      [ -n "$svc" ] || svc=${services%% *}
      sudo -n systemctl start "$svc"
    fi
  fi
  exit $rc' _ "$SERVICES" "$STATE" "$me" "$@"
