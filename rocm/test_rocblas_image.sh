#!/bin/bash
# test_rocblas_image.sh [BASE_IMAGE [ROCM_TAG]] - build Dockerfile.rocblas-gfx906 over an
# upstream ROCm image and verify it on the GPU: ci/rocm_smoke (hipBLAS/rocBLAS
# SGEMM/HGEMM/GemmEx correctness + throughput) in the base image (expected to fail:
# no gfx906 rocBLAS code) and in the fixed image, on the real agent (sramecc+) and on
# the same card presented as sramecc- (bench/bin/fake-kfd-topology).
# Builds take the CPU lock (/tmp/gfx906-cpu.lock, niced, CPUs 16-29, -j8); GPU runs take the GPU lock.
# Env: OUT (default $CI_ROOT/rocblas-image-<date>), JOBS, CPUS, TAG
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(cd "$HERE/.." && pwd)
BASE=${1:-rocm/dev-ubuntu-24.04:7.1-complete}; ROCM_TAG=${2:-rocm-7.1.0}
CI_ROOT=${CI_ROOT:-$HOME/gfx906-ci}
OUT=${OUT:-$CI_ROOT/rocblas-image-$(date +%Y%m%d-%H%M)}; mkdir -p "$OUT"
TAG=${TAG:-local/rocm-gfx906-rocblas:${ROCM_TAG#rocm-}}
export PATH=$REPO/bench/bin:$PATH
docker image inspect "$BASE" >/dev/null 2>&1 || nice -n 19 docker pull -q "$BASE"
echo "== build $TAG from $BASE ($ROCM_TAG)"
t0=$(date +%s)
flock "${GFX906_CPU_LOCK:-/tmp/gfx906-cpu.lock}" nice -n 19 docker buildx build --load --progress=plain -f "$HERE/Dockerfile.rocblas-gfx906" \
  --build-arg BASE="$BASE" --build-arg ROCM_TAG="$ROCM_TAG" --build-arg JOBS="${JOBS:-8}" --build-arg CPUS="${CPUS:-16-29}" \
  -t "$TAG" "$HERE" > "$OUT/build.log" 2>&1 || { echo "BUILD FAILED"; tail -40 "$OUT/build.log"; exit 1; }
echo "build took $(( $(date +%s) - t0 )) s"
for img in "$BASE" "$TAG"; do
  docker run --rm -v "$HERE":/m:ro --entrypoint bash "$img" -c \
    'L=$(ls ${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH/}librocblas.so.*.* /opt/rocm/lib/librocblas.so.*.* 2>/dev/null | head -1); echo "$L";
     python3 /m/tgtid_scan.py "$L" | python3 -c "import sys,json; r=json.loads(sys.stdin.read()); print(\"gfx906 entries:\", r.get(\"gfx906_tids\"), r[\"verdict\"])";
     D=${ROCBLAS_TENSILE_LIBPATH:-$(dirname $L)/rocblas/library}; echo "Tensile gfx906 files: $(ls $D 2>/dev/null | grep -c gfx906)"; ls $D | grep gfx906 | head -2;
     python3 /m/tgtid_scan.py $D 2>/dev/null | grep -c . | sed "s/^/scanned code objects: /"' | sed "s|^|$img: |"
done | tee "$OUT/scan.txt"
# rocm_smoke built with each image's own hipcc
fake-kfd-topology --sramecc - "$OUT/topo-minus" 2>/dev/null
for img in "$BASE" "$TAG"; do
  n=$(echo "$img" | tr '/:' '__')
  flock "${GFX906_CPU_LOCK:-/tmp/gfx906-cpu.lock}" nice -n 19 docker run --rm --cpuset-cpus="${CPUS:-16-29}" -u "$(id -u):$(id -g)" -v "$REPO/ci":/c:ro -v "$OUT":/o \
    --entrypoint bash "$img" -c "hipcc -O3 -w --offload-arch=gfx906 /c/rocm_smoke.cpp -lhipblas -lrocblas -o /o/smoke-$n" > "$OUT/smoke-build-$n.log" 2>&1
  for topo in real minus; do
    M=""; [ $topo = minus ] && M="-v $OUT/topo-minus:/sys/devices/virtual/kfd/kfd/topology:ro"
    gpu-run -- timeout 300 docker run --rm --device=/dev/kfd --device=/dev/dri --group-add 44 --group-add 990 $M -v "$OUT":/o \
      --entrypoint /o/smoke-$n "$img" > "$OUT/smoke-$n-$topo.txt" 2>&1
    echo "$img $topo rc=$? $(grep -E 'gcnArchName|sgemm_4096|hgemm_4096|smoke_failures|FAIL' "$OUT/smoke-$n-$topo.txt" | tr '\n' ' ' | cut -c1-240)"
  done
done | tee "$OUT/runtime.txt"
echo "results in $OUT"
