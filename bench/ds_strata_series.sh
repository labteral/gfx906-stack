#!/bin/bash
# strata-dsv41 (gfx906 experimental build) measurement series on DeepSeek-V4.1-Flash-1214 Mix-128G
# Env: WORK_DIR (default: this script's directory), BUILD_DIR (host dir with build-dsv41/, default $HOME/gfx906-build),
#      DS_PACK (strata-dsv41 pack dir inside the container, default /models/dsv41-pack)
WORK_DIR=${WORK_DIR:-$(cd "$(dirname "$0")" && pwd)}; BUILD_DIR=${BUILD_DIR:-$HOME/gfx906-build}
DS_PACK=${DS_PACK:-/models/dsv41-pack}
cd "$WORK_DIR"
run() { # name ids_file n max_ctx [extra]
  local name=$1 f=$2 n=$3 ctx=$4; shift 4
  timeout 2400 ./drun -v "$BUILD_DIR":/b --entrypoint /b/build-dsv41/strata-dsv41 mixa3607/strata-gfx906:v0.2.31-rocm-10.1 \
    --pack "$DS_PACK" --ids "$(tr -d '[] \n' < $f)" --n $n --max-context $ctx --dspark none --cpu-threads 15 "$@" > logs/ds/$name.log 2>&1
  echo "$name rc=$? $(grep -E '^prompt:|^decode:' logs/ds/$name.log | tr '\n' ' ')" >> logs/ds/strata-series.txt
}
: > logs/ds/strata-series.txt
run dsv41-e6-short ds/prompt_short.ids 256 4096 --experts 6
run dsv41-e5-short ds/prompt_short.ids 256 4096 --experts 5
run dsv41-e6-p4k ds/p4k.ids 16 8192 --experts 6
run dsv41-e6-p32k ds/p32k.ids 16 40960 --experts 6
echo SERIES_DONE >> logs/ds/strata-series.txt
