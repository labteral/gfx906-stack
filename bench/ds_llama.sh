#!/bin/bash
# ds_llama.sh NAME [extra llama-server args] -- llama-server (mixa3607 gfx906) for DeepSeek-V4.1-Flash-1214 Mix-128G, experts on the CPU
# Env: MODELS (host model dir, default /models), WORK_DIR (default: this script's directory), PORT (default 8080),
#      DS_GGUF (first GGUF shard, path inside the container)
name=$1; shift
WORK_DIR=${WORK_DIR:-$(cd "$(dirname "$0")" && pwd)}; MODELS=${MODELS:-/models}; PORT=${PORT:-8080}
DS_GGUF=${DS_GGUF:-/models/DeepSeek-V4.1-Flash-1214-Mix-128G/DeepSeek-V4.1-Flash-1214-Mix-128G-00001-of-00005.gguf}
docker rm -f dssrv >/dev/null 2>&1
mkdir -p "$WORK_DIR/logs/ds"
docker run -d -i --name dssrv --device=/dev/kfd --device=/dev/dri --group-add 44 --group-add 990 --ipc=host --ulimit memlock=-1 \
  --security-opt seccomp=unconfined -v "$MODELS":/models -p 127.0.0.1:$PORT:$PORT \
  --entrypoint /app/llama-server mixa3607/llama.cpp-gfx906:v1.2.0-rocm-10.1 \
  -m "$DS_GGUF" \
  --host 0.0.0.0 --port $PORT -a deepseek-v4.1-flash -np 1 "$@"
