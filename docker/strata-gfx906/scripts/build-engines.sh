#!/bin/bash
# build-engines.sh - (inside the "build" stage) compile and package the gfx906
# engines exactly like the community ML-gfx906 recipe, plus strata-dsv41.
# Output: /out/components/{engine,shapes/q4_lite/engine}/..., /out/dsv41/, /out/SOURCE.txt
# Env: ROCM_ARCH (gfx906), JOBS (8), CPUS (16-29), BUILD_DSV41 (1), STRATA_PICTURE_READER (cpu)
set -eo pipefail
ROCM_ARCH=${ROCM_ARCH:-gfx906}; JOBS=${JOBS:-8}; CPUS=${CPUS:-16-29}
READER=${STRATA_PICTURE_READER:-cpu}
cd /src

# every compile runs pinned, niced and with at most $JOBS jobs
B() { taskset -c "$CPUS" nice -n 19 cmake --build "$@" --parallel "$JOBS"; }

COMMON=(
  -G Ninja -DCMAKE_BUILD_TYPE=Release
  -DCMAKE_C_COMPILER="$ROCM_PATH/llvm/bin/clang" -DCMAKE_CXX_COMPILER="$ROCM_PATH/llvm/bin/clang++"
  -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache
  -DCMAKE_C_FLAGS="-w" -DCMAKE_CXX_FLAGS="-w" -DSTRATA_PORTABLE=ON
)
HIP=(
  "${COMMON[@]}"
  -DCMAKE_HIP_ARCHITECTURES="$ROCM_ARCH" -DCMAKE_HIP_COMPILER="$ROCM_PATH/llvm/bin/clang++"
  -DCMAKE_HIP_COMPILER_LAUNCHER=ccache -DCMAKE_HIP_FLAGS="-w"
  -DCMAKE_HIP_COMPILER_ROCM_ROOT="$ROCM_PATH" -DCMAKE_PREFIX_PATH="$ROCM_PATH"
)
GFX906=(-DSTRATA_HIP_GFX906=ON -DSTRATA_ENABLE_HIP=OFF -DSTRATA_BUILD_INKLING=OFF -DSTRATA_BUILD_HY4=OFF -DSTRATA_BUILD_TESTS=OFF)

targets_of() {  # the community recipe's rule: strata_kq only when ninja knows it
  if grep -qE '^build [^:]*libstrata_kq\.so' "$1/build.ninja" 2>/dev/null; then echo "strata strata_kq"; else echo strata; fi
}

echo "== engine (default geometry)"
cmake -S engine -B build "${HIP[@]}" "${GFX906[@]}" > build.cmake.log 2>&1 || { tail -40 build.cmake.log; exit 1; }
B build --target $(targets_of build)

echo "== engine (q4_lite geometry)"
cmake -S engine -B build-q4lite "${HIP[@]}" "${GFX906[@]}" -DSTRATA_GEOMETRY=q4_lite > build-q4lite.cmake.log 2>&1 || { tail -40 build-q4lite.cmake.log; exit 1; }
B build-q4lite --target $(targets_of build-q4lite)

echo "== strata-q4-lite (host of the .strata tiers)"
cmake -S engine/src/q4lite -B build-q4lite-host "${HIP[@]}" -DQ4LITE_HIP=ON -DQ4LITE_HIP_ARCH="$ROCM_ARCH" \
  -DQ4LITE_VENDORED_ZSTD=ON -DCMAKE_CXX_FLAGS="-DSTRATA_GGUF_MAIN_DISABLED=1" > build-q4lite-host.cmake.log 2>&1 || { tail -40 build-q4lite-host.cmake.log; exit 1; }
B build-q4lite-host --target strata-q4-lite
[ -x build-q4lite-host/strata-q4-lite ] || { echo "strata-q4-lite was not built"; exit 1; }

echo "== picture reader ($READER)"
case "$READER" in cpu|gpu|both) ;; *) echo "STRATA_PICTURE_READER must be cpu, gpu or both" >&2; exit 1;; esac
if [ "$READER" != gpu ]; then
  cmake -S terminal/tools/vision -B build-vision-cpu "${COMMON[@]}" > /dev/null
  B build-vision-cpu --target strata-vision
fi
if [ "$READER" != cpu ]; then
  cmake -S terminal/tools/vision -B build-vision "${HIP[@]}" -DSTRATA_VISION_HIP=ON -DSTRATA_VISION_HIP_ARCHS="$ROCM_ARCH" > /dev/null
  B build-vision --target strata-vision
fi

if [ "${BUILD_DSV41:-1}" = 1 ]; then
  echo "== strata-dsv41"
  cmake -S /dsv41 -B /dsv41/build "${HIP[@]}" "${GFX906[@]}" -DSTRATA_BUILD_DSV41=ON -DSTRATA_NATIVE_EXPERTS=ON \
    > /dsv41/build.cmake.log 2>&1 || { tail -40 /dsv41/build.cmake.log; exit 1; }
  B /dsv41/build --target strata-dsv41
fi

echo "== package"
version="$(sed -n 's/^[[:space:]]*project([^)]*VERSION[[:space:]]*\([0-9][0-9.]*\).*/\1/p' engine/CMakeLists.txt | head -1)"
build_id="$(cat SOURCE_COMMIT)"
vision_archs=""; [ "$READER" = cpu ] || vision_archs=", \"vision_archs\": \"$ROCM_ARCH\""
stage_reader() {
  [ "$READER" != gpu ] && cp build-vision-cpu/bin/strata-vision "$1/"
  [ "$READER" != cpu ] && cp build-vision/bin/strata-vision-hip "$1/"
  true
}
ALLOW=(--allow-lib libhipblas.so.3 --allow-lib libhipblaslt.so.1 --allow-lib librocblas.so.5 --allow-lib libamdhip64.so.7)

mkdir -p /stage /out/components/engine
cp build/strata /stage/; [ -f build/libstrata_kq.so ] && cp build/libstrata_kq.so /stage/ || true
stage_reader /stage
echo "{\"version\": \"${version:-dev}\", \"source\": \"gfx906-stack docker build $build_id\", \"archs\": \"$ROCM_ARCH\", \"portable\": true, \"vision\": \"$READER\"$vision_archs}" > /stage/BUILD.json
python3 tools/packaging/stage_tuning.py --stage /stage --archs "$ROCM_ARCH" --rocm "$ROCM_PATH"
python3 tools/packaging/package_engine.py --src /stage --backend hip --arch "$ROCM_ARCH" \
  --version "${version:-dev}" --variant "$ROCM_ARCH" --out /out/components/engine --build-id "$build_id" "${ALLOW[@]}"

mkdir -p /stage-q4lite /out/components/shapes/q4_lite/engine
cp build-q4lite/strata build-q4lite-host/strata-q4-lite /stage-q4lite/
[ -f build-q4lite/libstrata_kq.so ] && cp build-q4lite/libstrata_kq.so /stage-q4lite/ || true
stage_reader /stage-q4lite
echo "{\"version\": \"${version:-dev}\", \"source\": \"gfx906-stack docker build $build_id\", \"archs\": \"$ROCM_ARCH\", \"portable\": true, \"vision\": \"$READER\"$vision_archs, \"shape\": \"q4_lite\"}" > /stage-q4lite/BUILD.json
python3 tools/packaging/stage_tuning.py --stage /stage-q4lite --archs "$ROCM_ARCH" --rocm "$ROCM_PATH"
python3 tools/packaging/package_engine.py --src /stage-q4lite --backend hip --arch "$ROCM_ARCH" --shape q4_lite \
  --version "${version:-dev}" --variant "${ROCM_ARCH}-q4-lite" --out /out/components/shapes/q4_lite/engine \
  --build-id "$build_id" --tree \
  --notes "AMD $ROCM_ARCH build (gfx906-stack $build_id): engine at q4_lite (GGUF) and strata-q4-lite (.strata tiers)" "${ALLOW[@]}"

mkdir -p /out/dsv41
[ "${BUILD_DSV41:-1}" = 1 ] && cp /dsv41/build/strata-dsv41 /out/dsv41/
cp SOURCE.txt /out/SOURCE.txt
ccache -s | head -12 || true
