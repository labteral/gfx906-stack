#!/bin/bash
# run_matrix.sh - static target-ID inventory of every GPU code object we use
# (ROCm image libraries incl. TheRock .kpack archives, llama.cpp and Strata images,
# own Strata builds).  No GPU needed; light CPU (still niced, CPUs 16-29).
# Output: $OUT/<label>.jsonl, <label>-kpack.tsv, <label>-datafiles.txt, MATRIX.md
# Env: OUT (default $CI_ROOT/matrix-<date>, CI_ROOT default $HOME/gfx906-ci),
#      BUILD_DIR (own Strata builds, default $HOME/gfx906-build), ROCM_IMG, IMAGES (extra "label|image|paths" entries, ";"-separated)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
CI_ROOT=${CI_ROOT:-$HOME/gfx906-ci}
OUT=${OUT:-$CI_ROOT/matrix-$(date +%Y%m%d-%H%M)}
BUILD_DIR=${BUILD_DIR:-$HOME/gfx906-build}
ROCM_IMG=${ROCM_IMG:-mixa3607/rocm-gfx906:10.1-complete}
mkdir -p "$OUT"
U="$(id -u):$(id -g)"
DR=(nice -n 19 docker run --rm --cpuset-cpus=${CPUS:-16-29} -u "$U" -v "$HERE":/m:ro -v "$OUT":/o)

# label | image | paths to scan inside the container (all images derive from the ROCm image,
# so clang-offload-bundler / llvm-objdump / librocm_kpack are available in each)
TARGETS=(
  "rocm-10.1|$ROCM_IMG|/opt/rocm/core-10.1"
  "llama.cpp-v1.2.0|mixa3607/llama.cpp-gfx906:v1.2.0-rocm-10.1|/app"
  "strata-v0.2.31|mixa3607/strata-gfx906:v0.2.31-rocm-10.1|/opt/strata/components /opt/strata/dsv41"
)
# IMAGES: one extra entry "label|image|path1 path2", or several separated by ';'
IFS=';' read -r -a extra <<<"${IMAGES:-}"; for e in "${extra[@]}"; do [ -n "$e" ] && TARGETS+=("$e"); done
for t in "${TARGETS[@]}"; do
  IFS='|' read -r label img paths <<<"$t"
  docker image inspect "$img" >/dev/null 2>&1 || { echo "skip $label (no image $img)"; continue; }
  echo "== $label ($img)"
  docker image inspect "$img" --format '{{.Id}}' > "$OUT/$label.image-id"
  "${DR[@]}" --entrypoint bash "$img" -c "
    p=''; for x in $paths; do [ -e \$x ] && p=\"\$p \$x\"; done
    python3 /m/tgtid_scan.py --label '$label' --jsonl /o/$label.jsonl \$p
    K=/opt/rocm/core-10.1/.kpack
    if [ -d \$K ]; then
      /opt/rocm/llvm/bin/clang -O2 -w /m/kpack_ls.c -I/opt/rocm/include -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib -lrocm_kpack -o /tmp/kpack_ls \
        && /tmp/kpack_ls \$K/*.kpack > /o/$label-kpack.tsv 2>&1 || true
    fi
    { ls /opt/rocm/core-10.1/lib/rocblas/library 2>/dev/null | sed 's/^/rocblas-library: /';
      ls /opt/rocm/core-10.1/lib/hipblaslt/library 2>/dev/null | sed -E 's/.*(gfx[0-9a-z]+).*/hipblaslt-library-arch: \1/' | sort | uniq -c;
      ls /opt/rocm/core-10.1/share/miopen/db 2>/dev/null | grep -i gfx906 | sed 's/^/miopen-db: /'; } > /o/$label-datafiles.txt || true
  "
done

# own Strata builds (host files, scanned with the ROCm image's tools)
if [ -d "$BUILD_DIR" ]; then
  echo "== own-strata-build ($BUILD_DIR)"
  "${DR[@]}" -v "$BUILD_DIR":/b:ro --entrypoint bash "$ROCM_IMG" -c "
    ls /b/strata.* /b/strata-flash.final /b/build-*/strata /b/build-*/strata-dsv41 2>/dev/null | xargs -r python3 /m/tgtid_scan.py --label own-strata-build --jsonl /o/own-strata-build.jsonl"
fi

python3 "$HERE/matrix_summarize.py" "$OUT" > "$OUT/MATRIX.md"
echo "written $OUT/MATRIX.md"
