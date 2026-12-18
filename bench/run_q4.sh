#!/bin/bash
# run_q4.sh NAME -- one standard-arm Qwen4 run (ab_run.sh) with an own build; prints the summary line and the expert arena line
# Env: WORK_DIR (default: this script's directory), BUILD_DIR (default $HOME/gfx906-build), BIN (default /b/strata.final)
cd "${WORK_DIR:-$(cd "$(dirname "$0")" && pwd)}" || exit 1
./drun -v "${BUILD_DIR:-$HOME/gfx906-build}":/b -e BIN=${BIN:-/b/strata.final} --entrypoint bash mixa3607/strata-gfx906:v0.2.31-rocm-10.1 /work/ab_run.sh $1 1 | tail -1
grep -oE "expert arena: .*|loaded [0-9.]+ GiB at [0-9.]+ GiB/s" logs/ab/$1.r1.log | cut -c1-150 | tr '\n' ' '
echo
