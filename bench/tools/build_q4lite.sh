#!/bin/bash
# Build q4_lite strata engine (gfx906) exactly like ML-gfx906 recipe; run inside local/strata-gfx906-build image
set -eo pipefail
SRC=${SRC:-/b/src}; BUILD=${BUILD:-/b/build-q4lite}
export CCACHE_DIR=/b/ccache CCACHE_MAXSIZE=8G
cmake -S $SRC/engine -B $BUILD -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER="$ROCM_PATH/llvm/bin/clang" -DCMAKE_CXX_COMPILER="$ROCM_PATH/llvm/bin/clang++" \
  -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
  -DCMAKE_C_FLAGS="-w" -DCMAKE_CXX_FLAGS="-w" -DSTRATA_PORTABLE=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx906 -DCMAKE_HIP_COMPILER="$ROCM_PATH/llvm/bin/clang++" \
  -DCMAKE_HIP_COMPILER_LAUNCHER=ccache -DCMAKE_HIP_FLAGS="${HIPFLAGS:-} -w" \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT="$ROCM_PATH" -DCMAKE_PREFIX_PATH="$ROCM_PATH" \
  -DSTRATA_HIP_GFX906=ON -DSTRATA_ENABLE_HIP=OFF -DSTRATA_BUILD_INKLING=OFF -DSTRATA_BUILD_HY4=OFF \
  -DSTRATA_GEOMETRY=q4_lite -DSTRATA_BUILD_TESTS=OFF > $BUILD.cmake.log 2>&1 || { tail -30 $BUILD.cmake.log; exit 1; }
cmake --build $BUILD --target strata --parallel ${JOBS:-$(nproc)}
