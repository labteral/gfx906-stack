#!/bin/bash
# Start the Strata OpenAI server for Qwen4-35B-A3B on one gfx906 card, with the optimized engine binary
# ($SERVE_DIR/strata, built from this repository's patch series) inside the community Strata image.
# Environment: STRATA_API_KEY (required), MODELS (host folder mounted at the same path, default /models),
# SERVE_DIR (default /opt/gfx906-serve), PORT (default 8080), IMAGE.
set -euo pipefail
: "${STRATA_API_KEY:?set STRATA_API_KEY}"
MODELS=${MODELS:-/models}
SERVE_DIR=${SERVE_DIR:-/opt/gfx906-serve}
PORT=${PORT:-8080}
IMAGE=${IMAGE:-mixa3607/strata-gfx906:v0.2.31-rocm-10.1}
VIDEO=$(getent group video | cut -d: -f3)
RENDER=$(getent group render | cut -d: -f3)
docker rm -f qwen4-gfx906 >/dev/null 2>&1 || true
# the image's health check reads the key from API_KEY; without it a working server is reported as unhealthy
export API_KEY=$STRATA_API_KEY
exec docker run --rm --name qwen4-gfx906 \
  --device=/dev/kfd --device=/dev/dri --group-add "$VIDEO" --group-add "$RENDER" \
  --ipc=host --ulimit memlock=-1 --security-opt seccomp=unconfined \
  -e STRATA_API_KEY -e API_KEY \
  -v "$MODELS:$MODELS:ro" -v "$SERVE_DIR:$SERVE_DIR:ro" \
  -p "0.0.0.0:$PORT:8080" -w /opt/strata/terminal \
  --entrypoint /opt/strata/terminal/python/bin/python3 "$IMAGE" \
  -m serve.server --engine strata --config "$SERVE_DIR/strata-qwen4.json" \
  --host 0.0.0.0 --port 8080 --api-key "$STRATA_API_KEY"
