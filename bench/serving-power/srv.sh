#!/bin/bash
# srv.sh start NAME  -- start Strata's OpenAI-compatible server (container ssp-srv, 127.0.0.1:$PORT) with cfg/cfg-NAME.json
#                      (written by mkcfg.py), wait until ready
# srv.sh stop        -- graceful stop (no requests must be in flight)
# The caller holds the GPU lock (and the CPU lock for CPU-expert runs).
# Env: MODELS (default /models), BUILD_DIR (host dir with the engine binaries, mounted at /b, default $HOME/gfx906-build),
#      PORT (default 8000, must match mkcfg.py)
DIR=$(cd "$(dirname "$0")" && pwd)
MODELS=${MODELS:-/models}; BUILD_DIR=${BUILD_DIR:-$HOME/gfx906-build}; PORT=${PORT:-8000}
IMG=mixa3607/strata-gfx906:v0.2.31-rocm-10.1
case $1 in
start)
  name=$2; rm -f $DIR/logs/$name.engine.log
  docker rm -f ssp-srv > /dev/null 2>&1
  docker run -d -i --name ssp-srv --device=/dev/kfd --device=/dev/dri --group-add 44 --group-add 990 --ipc=host \
    --ulimit memlock=-1 --security-opt seccomp=unconfined -v "$MODELS":/models -v "$DIR":/work -v "$BUILD_DIR":/b \
    -p 127.0.0.1:$PORT:$PORT -w /opt/strata/terminal --entrypoint /opt/strata/terminal/python/bin/python3 $IMG \
    -m serve.server --engine strata --config /work/cfg/cfg-$name.json --host 0.0.0.0 --port $PORT --no-api-key > /dev/null || exit 1
  t0=$(date +%s)
  for i in $(seq 1 240); do
    curl -s -m 5 127.0.0.1:$PORT/v1/models | grep -q strata && { echo "ready $name in $(( $(date +%s)-t0 )) s"; exit 0; }
    docker inspect -f '{{.State.Running}}' ssp-srv 2>/dev/null | grep -q true || { echo "server died"; docker logs --tail 30 ssp-srv; exit 1; }
    sleep 3
  done
  echo "timeout"; exit 1 ;;
stop)
  docker stop -t 60 ssp-srv > /dev/null 2>&1; docker rm -f ssp-srv > /dev/null 2>&1; echo stopped ;;
esac
