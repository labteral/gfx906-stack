#!/bin/bash
# serve.sh NAME  -- start Strata's OpenAI-compatible server on 127.0.0.1:$PORT with /work/flash/cfg-NAME.json
# (written by mkcfg.py / mkq20cfg.py / mkq4cfg.py) in a detached container "flashsrv"; stop it with docker stop flashsrv
# Env: MODELS (default /models), WORK_DIR (default: this script's directory), BUILD_DIR (default $HOME/gfx906-build),
#      PORT (default 8000), IMAGE, EXTRA_DOCKER
name=$1
MODELS=${MODELS:-/models}; WORK_DIR=${WORK_DIR:-$(cd "$(dirname "$0")" && pwd)}; BUILD_DIR=${BUILD_DIR:-$HOME/gfx906-build}; PORT=${PORT:-8000}
docker rm -f flashsrv >/dev/null 2>&1
exec docker run -d -i --name flashsrv --device=/dev/kfd --device=/dev/dri --group-add 44 --group-add 990 --ipc=host \
  --ulimit memlock=-1 --security-opt seccomp=unconfined -v "$MODELS":/models -v "$WORK_DIR":/work \
  -p 127.0.0.1:$PORT:$PORT -v "$BUILD_DIR":/b ${EXTRA_DOCKER:-} -w /opt/strata/terminal \
  --entrypoint /opt/strata/terminal/python/bin/python3 ${IMAGE:-mixa3607/strata-gfx906:v0.2.31-rocm-10.1} \
  -m serve.server --engine strata --config /work/flash/cfg-$name.json --host 0.0.0.0 --port $PORT --no-api-key
