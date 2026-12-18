#!/bin/bash
# pwr_ab.sh - power_dpm_force_performance_level A/B (auto / high / profile_peak, 2 rounds) on the standard arm (ab_run.sh);
# always restores auto on exit.  Needs sudo.  Run it under the GPU lock (flock /tmp/gfx906-gpu.lock ./pwr_ab.sh).
# Env: WORK_DIR (default: this script's directory), BUILD_DIR (host dir with the engine binary, default $HOME/gfx906-build),
#      BIN (binary inside the container, default /b/strata.final), CARD (default card1), TAG, EXTRA_ENV (extra docker -e args)
CARD=${CARD:-card1}; BUILD_DIR=${BUILD_DIR:-$HOME/gfx906-build}
P=/sys/class/drm/$CARD/device/power_dpm_force_performance_level
trap 'echo auto | sudo tee $P > /dev/null; echo "restored: $(cat $P)"' EXIT
cd "${WORK_DIR:-$(cd "$(dirname "$0")" && pwd)}" || exit 1
echo "available: $(cat /sys/class/drm/$CARD/device/pp_power_profile_mode 2>/dev/null | head -2 | tr '\n' ' ')"
for r in 1 2; do for lvl in auto high profile_peak; do
  echo $lvl | sudo tee $P > /dev/null
  ( while :; do grep '\*' /sys/class/drm/$CARD/device/pp_dpm_mclk | awk '{print $2}'; sleep 0.5; done ) > /tmp/mclk.$lvl & mp=$!
  ./drun -v "$BUILD_DIR":/b -e BIN=${BIN:-/b/strata.final} ${EXTRA_ENV:-} --entrypoint bash mixa3607/strata-gfx906:v0.2.31-rocm-10.1 /work/ab_run.sh pwr${TAG:-}_${lvl}_$r 1 | tail -1
  kill $mp; echo "  level=$(cat $P) mclk seen: $(sort /tmp/mclk.$lvl | uniq -c | tr '\n' ' ')"
done; done
