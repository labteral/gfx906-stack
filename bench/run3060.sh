#!/bin/bash
# run3060.sh NAME EXE -- serve Flash-Next Q2_0 (config from mkq20cfg.py) and run the single-RTX-3060 community protocol
# (c3060.py); writes flash/c3060-NAME.jsonl.  Run it under the GPU lock.
# Env: WORK_DIR (default: this script's directory), MODELS (default /models), PORT (default 8000),
#      FLASH_Q20_PACK (container path of the Q2_0 native pack, default /models/qwen3.8-flash-next-q20-pack)
name=$1; exe=$2
export WORK_DIR=${WORK_DIR:-$(cd "$(dirname "$0")" && pwd)} PORT=${PORT:-8000}; MODELS=${MODELS:-/models}
cd "$WORK_DIR" || exit 1; mkdir -p flash logs/flash
IMG=mixa3607/strata-gfx906:v0.2.31-rocm-10.1; PY=/opt/strata/terminal/python/bin/python3
docker run --rm -v "$MODELS":/models -v "$WORK_DIR":/work -e PORT -e FLASH_Q20_DIR -e FLASH_Q20_PACK -e FLASH_MTP --entrypoint $PY $IMG /work/mkq20cfg.py $name $exe
rm -f logs/flash/$name.engine.log
bash serve.sh $name > /dev/null
for i in $(seq 1 360); do curl -s 127.0.0.1:$PORT/v1/models | grep -q strata && break; sleep 5; done
docker run --rm --network host -v "$MODELS":/models -v "$WORK_DIR":/work -e PORT -w /opt/strata/terminal --entrypoint $PY \
  $IMG /work/c3060.py $name ${FLASH_Q20_PACK:-/models/qwen3.8-flash-next-q20-pack}/tokenizer /work/logs/flash/$name.engine.log > flash/c3060-$name.jsonl 2>&1
grep -E "expert cache [0-9]+ slots|decode expert cache hit rate" logs/flash/$name.engine.log | tail -2 | cut -c1-200
docker stop -t 30 flashsrv > /dev/null
echo DONE $name
