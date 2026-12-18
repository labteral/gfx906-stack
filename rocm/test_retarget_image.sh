#!/bin/bash
# test_retarget_image.sh - end-to-end check of Dockerfile.retarget on an image that
# really has the TheRock#9127 problem:
#   1. build local/gfx906-sramecc-plus-test: the ROCm 10.1 image plus, under
#      /opt/sramecc-test, sramecc_probe built ONLY for gfx906:sramecc+ in three
#      packagings (uncompressed fat binary, --offload-compress fat binary, and a
#      compressed standalone code object loaded with hipModuleLoad, like Tensile)
#   2. build the fix image with Dockerfile.retarget (FIX_PATH=/opt/sramecc-test)
#   3. run every probe in both images on the real agent (sramecc+) and on the same
#      card presented as sramecc- (bench/bin/fake-kfd-topology)
# Expected: before = OK on sramecc+, FAIL on sramecc-; after = OK on both.
# Builds take the CPU lock (/tmp/gfx906-cpu.lock, niced, CPUs 16-29); GPU runs take the GPU lock.
# Env: OUT (default $CI_ROOT/retarget-image-<date>), ROCM_IMG
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(cd "$HERE/.." && pwd)
CI_ROOT=${CI_ROOT:-$HOME/gfx906-ci}
OUT=${OUT:-$CI_ROOT/retarget-image-$(date +%Y%m%d-%H%M)}; mkdir -p "$OUT"
ROCM_IMG=${ROCM_IMG:-mixa3607/rocm-gfx906:10.1-complete}
BASE=local/gfx906-sramecc-plus-test; FIXED=$BASE-anyecc
CPU_LOCK=${GFX906_CPU_LOCK:-/tmp/gfx906-cpu.lock}   # builds; GPU runs use bench/bin/gpu-run
export PATH=$REPO/bench/bin:$PATH

CTX=$(mktemp -d); trap 'rm -rf "$CTX"' EXIT
cp "$HERE/sramecc_probe.hip" "$CTX/"
cat > "$CTX/Dockerfile" <<EOF
FROM $ROCM_IMG
COPY sramecc_probe.hip /tmp/
RUN mkdir -p /opt/sramecc-test && cd /opt/sramecc-test && \\
    taskset -c ${CPUS:-16-29} hipcc -O3 -w --offload-arch=gfx906:sramecc+ --no-offload-compress /tmp/sramecc_probe.hip -o probe_plain && \\
    taskset -c ${CPUS:-16-29} hipcc -O3 -w --offload-arch=gfx906:sramecc+ --offload-compress /tmp/sramecc_probe.hip -o probe_ccob && \\
    taskset -c ${CPUS:-16-29} hipcc -O3 -w --genco --offload-arch=gfx906:sramecc+ --offload-compress /tmp/sramecc_probe.hip -o module_ccob.co
EOF
echo "== 1. affected test image"
flock "$CPU_LOCK" nice -n 19 docker buildx build --load -q -t $BASE "$CTX" > "$OUT/build-base.log" 2>&1 || { cat "$OUT/build-base.log"; exit 1; }
echo "== 2. Dockerfile.retarget"
flock "$CPU_LOCK" nice -n 19 docker buildx build --load --progress=plain -f "$HERE/Dockerfile.retarget" \
  --build-arg BASE=$BASE --build-arg TOOLS="$ROCM_IMG" --build-arg FIX_PATH=/opt/sramecc-test -t $FIXED "$HERE" > "$OUT/build-fix.log" 2>&1 \
  || { tail -30 "$OUT/build-fix.log"; exit 1; }
docker run --rm --entrypoint cat $FIXED /opt/gfx906-retarget.log | tee "$OUT/retarget.log"
for img in $BASE $FIXED; do
  docker run --rm -v "$HERE":/m:ro --entrypoint python3 $img /m/tgtid_scan.py /opt/sramecc-test \
    | python3 -c 'import sys,json; [print("  %-40s %s" % (json.loads(l)["path"], json.loads(l).get("gfx906_tids") or json.loads(l).get("tid"))) for l in sys.stdin]' | sed "s|^|$img |"
done | tee "$OUT/scan.txt"
echo "== 3. runtime"
fake-kfd-topology --sramecc - "$OUT/topo-minus" 2>/dev/null
gpu-run -- bash -c '
  OUT=$1; shift
  for img in "$@"; do for topo in real minus; do
    M=""; [ $topo = minus ] && M="-v $OUT/topo-minus:/sys/devices/virtual/kfd/kfd/topology:ro"
    for p in "probe_plain" "probe_ccob" "probe_plain /opt/sramecc-test/module_ccob.co"; do
      r=$(timeout 60 docker run --rm --device=/dev/kfd --device=/dev/dri --group-add 44 --group-add 990 $M -w /opt/sramecc-test \
          --entrypoint bash $img -c "./$p 2>&1; echo rc=\$?" 2>&1 | tr "\n" " ")
      printf "%-36s %-6s %-48s %s\n" "$img" $topo "$p" "$r"
    done
  done; done' rt "$OUT" $BASE $FIXED 2>&1 | sed 's|/opt/sramecc-test/||' | tee "$OUT/runtime.txt"
echo "results in $OUT"
