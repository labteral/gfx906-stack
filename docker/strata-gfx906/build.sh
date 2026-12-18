#!/bin/bash
# build.sh - build the Strata gfx906 image from engines/strata/UPSTREAM + patches.
#   docker/strata-gfx906/build.sh [extra docker build args...]
# Tag: local/strata-gfx906:<upstream short commit>-p<number of patches>  (override: TAG)
# Env: JOBS (8), CPUS (16-29), BUILD_DSV41 (1), ROCM_IMAGE, STRATA_REPO, TAG,
#      NO_LOCK=1 to skip the shared CPU lock (/tmp/gfx906-cpu.lock, held while compiling;
#      builds never take the GPU lock /tmp/gfx906-gpu.lock)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(cd "$HERE/../.." && pwd)
pin() { awk 'NF && $1 !~ /^#/ {print $1; exit}' "$1"; }
STRATA_COMMIT=$(pin "$REPO/engines/strata/UPSTREAM")
DSV41_COMMIT=$(pin "$REPO/engines/strata-dsv41/UPSTREAM")
NP=$(ls "$REPO"/engines/strata/patches/*.patch | wc -l)
TAG=${TAG:-local/strata-gfx906:${STRATA_COMMIT}-p${NP}}
JOBS=${JOBS:-8}; CPUS=${CPUS:-16-29}

CTX=$(mktemp -d); trap 'rm -rf "$CTX"' EXIT
mkdir -p "$CTX/patches/strata" "$CTX/patches/dsv41"
cp "$REPO"/engines/strata/patches/*.patch "$CTX/patches/strata/"
cp "$REPO"/engines/strata-dsv41/*.patch "$CTX/patches/dsv41/" 2>/dev/null || true
cp -r "$HERE/scripts" "$HERE/Dockerfile" "$CTX/"
echo "building $TAG: Strata $STRATA_COMMIT + $NP patches, strata-dsv41 $DSV41_COMMIT (BUILD_DSV41=${BUILD_DSV41:-1}), -j$JOBS on CPUs $CPUS"

cmd=(docker buildx build --load --progress=plain -t "$TAG"
     --build-arg ROCM_IMAGE="${ROCM_IMAGE:-mixa3607/rocm-gfx906:10.1-complete}"
     --build-arg STRATA_REPO="${STRATA_REPO:-https://github.com/Niko1221/Strata.git}"
     --build-arg STRATA_COMMIT="$STRATA_COMMIT" --build-arg DSV41_COMMIT="$DSV41_COMMIT"
     --build-arg BUILD_DSV41="${BUILD_DSV41:-1}" --build-arg JOBS="$JOBS" --build-arg CPUS="$CPUS"
     "$@" "$CTX")
# 1) sources stage (network + git am, light on CPU) without the lock
"${cmd[@]:0:5}" --target sources -t "${TAG}-sources" "${cmd[@]:5}"
# 2) compile + package under the shared CPU lock (compiles are pinned/niced inside the stage)
if [ "${NO_LOCK:-0}" = 1 ]; then "${cmd[@]}"; else flock "${GFX906_CPU_LOCK:-/tmp/gfx906-cpu.lock}" nice -n 19 "${cmd[@]}"; fi
docker image rm "${TAG}-sources" >/dev/null 2>&1 || true
docker image inspect "$TAG" --format '{{.Id}}'
docker run --rm --entrypoint cat "$TAG" /opt/strata/SOURCE.txt
