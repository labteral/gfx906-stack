#!/bin/bash
# build_llama.sh - fetch llama.cpp (master or $LLAMA_REF) and build the HIP
# (ROCm 10.1, gfx906) and Vulkan (Mesa RADV) backends in containers.
# No GPU needed.  Usage: build_llama.sh [hip|vulkan|all]   (default all)
# Env: WORK (default $HOME/gfx906-ci/work), LLAMA_REF (default origin/master),
#      JOBS (default 8), CPUS (default 16-29), HIP_IMG, VK_IMG
# House rule: every compile phase runs under the shared CPU lock /tmp/gfx906-cpu.lock
# (flock; not the GPU lock), with nice 19, at most -j8 and pinned to CPUs 16-29; the
# lock is released between phases.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WORK=${WORK:-$HOME/gfx906-ci/work}
REF=${LLAMA_REF:-origin/master}
JOBS=${JOBS:-8}
CPUS=${CPUS:-16-29}          # CPU set for builds (keeps 0-15 free for benchmark runs)
LOCK=${GFX906_CPU_LOCK:-/tmp/gfx906-cpu.lock}
HIP_IMG=${HIP_IMG:-local/strata-gfx906-build:rocm10.1}   # rocm-gfx906:10.1-complete + cmake/ninja/ccache
VK_IMG=${VK_IMG:-local/gfx906-vulkan-build:u2604}
WHAT=${1:-all}
U="$(id -u):$(id -g)"
mkdir -p "$WORK" "$WORK/ccache"
SRC=$WORK/llama.cpp
if [ ! -d "$SRC/.git" ]; then
  git clone --quiet https://github.com/ggml-org/llama.cpp "$SRC"
fi
git -C "$SRC" fetch --quiet origin
git -C "$SRC" checkout --quiet --detach "$REF"
SHA=$(git -C "$SRC" rev-parse --short=10 HEAD)
echo "llama.cpp $REF = $SHA ($(git -C "$SRC" log -1 --format=%cd --date=short))"
echo "$SHA" > "$WORK/llama.sha"

COMMON="-DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF \
 -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON \
 -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -G Ninja"
TARGETS="test-backend-ops llama-bench"

if [ "$WHAT" = hip ] || [ "$WHAT" = all ]; then
  flock "$LOCK" nice -n 19 docker run --rm --cpuset-cpus="$CPUS" -u "$U" -e CCACHE_DIR=/w/ccache -v "$WORK":/w --entrypoint bash "$HIP_IMG" -c "
    set -e; cd /w/llama.cpp
    export HIPCXX=\$(hipconfig -l)/clang HIP_PATH=\$(hipconfig -R)
    cmake -S . -B /w/build-hip $COMMON -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx906 -DGPU_TARGETS=gfx906 -DCMAKE_HIP_COMPILER_LAUNCHER=ccache > /w/build-hip.cmake.log 2>&1
    nice -n 19 cmake --build /w/build-hip -j $JOBS --target $TARGETS > /w/build-hip.log 2>&1" \
    && echo "hip build OK ($WORK/build-hip/bin)" || { echo "hip build FAILED"; tail -30 "$WORK/build-hip.log"; exit 1; }
fi

if [ "$WHAT" = vulkan ] || [ "$WHAT" = all ]; then
  docker image inspect "$VK_IMG" >/dev/null 2>&1 || flock "$LOCK" nice -n 19 docker build --cpuset-cpus="$CPUS" -q -t "$VK_IMG" -f "$HERE/docker/vulkan-build.Dockerfile" "$HERE/docker"
  flock "$LOCK" nice -n 19 docker run --rm --cpuset-cpus="$CPUS" -u "$U" -e CCACHE_DIR=/w/ccache -v "$WORK":/w "$VK_IMG" bash -c "
    set -e; cd /w/llama.cpp
    cmake -S . -B /w/build-vulkan $COMMON -DGGML_VULKAN=ON > /w/build-vulkan.cmake.log 2>&1
    nice -n 19 cmake --build /w/build-vulkan -j $JOBS --target $TARGETS > /w/build-vulkan.log 2>&1" \
    && echo "vulkan build OK ($WORK/build-vulkan/bin)" || { echo "vulkan build FAILED"; tail -30 "$WORK/build-vulkan.log"; exit 1; }
fi
