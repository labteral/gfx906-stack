#!/bin/bash
# verify.sh [IMAGE] - check a Strata gfx906 image on the card with the repo's bench:
#   * REPS standard-arm runs of bench/ab_run.sh (Qwen4-35B-A3B UD-IQ4_XS, 62-token
#     prompt, 256 tokens, MTP --spec 4) with the image's own q4_lite engine
#     (BIN inside the image; default: the q4_lite component) -> decode tok/s
#   * one parity run: --deterministic --spec-follow follow.tok --window-hashes
#     --adapt-every 0, compared with REF_WH (a window-hash file, or its md5 prefix)
# Interleaves IMAGE with BASE_IMAGE (default: the community image) when BASE_IMAGE != none.
# Every run takes the GPU lock and then the CPU lock (/tmp/gfx906-gpu.lock, /tmp/gfx906-cpu.lock).
# Env: MODELS (/models), WORK_DIR (bench dir with ab_run.sh, qwen4_prompt.tok and follow.tok;
#      default ../../bench), QWEN4_DIR/PACK/MODEL/PLE/MTPDIR (see bench/ab_run.sh), REPS (3),
#      REF_WH, BASE_IMAGE, OUT (default $CI_ROOT/strata-image-verify-<date>)
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(cd "$HERE/../.." && pwd)
pin() { awk 'NF && $1 !~ /^#/ {print $1; exit}' "$1"; }
IMG=${1:-local/strata-gfx906:$(pin "$REPO/engines/strata/UPSTREAM")-p$(ls "$REPO"/engines/strata/patches/*.patch | wc -l)}
BASE_IMAGE=${BASE_IMAGE:-mixa3607/strata-gfx906:v0.2.31-rocm-10.1}
CI_ROOT=${CI_ROOT:-$HOME/gfx906-ci}
OUT=${OUT:-$CI_ROOT/strata-image-verify-$(date +%Y%m%d-%H%M)}; mkdir -p "$OUT"
export MODELS=${MODELS:-/models} WORK_DIR=${WORK_DIR:-$REPO/bench}
QENV=(); for v in QWEN4_DIR PACK MODEL PLE MTPDIR DENSE PROF; do [ -n "${!v:-}" ] && QENV+=(-e "$v=${!v}"); done
run() {  # image name args...
  local img=$1 name=$2; shift 2
  # GPU lock, then the CPU lock (the engine's expert pool runs on the CPU)
  flock /tmp/gfx906-gpu.lock flock "${GFX906_CPU_LOCK:-/tmp/gfx906-cpu.lock}" "$REPO/bench/drun" -v "$OUT":/o "${QENV[@]}" --entrypoint bash "$img" -c \
    "sed 's#/work/logs/ab#/o#g' /work/ab_run.sh > /tmp/ab.sh; bash /tmp/ab.sh $name 1 $*" > /dev/null 2>&1
  grep -E "^$name r1 " "$OUT/summary.txt" | tail -1
}
imgs=("$IMG"); [ "$BASE_IMAGE" != none ] && imgs+=("$BASE_IMAGE")
echo "image: $IMG ($(docker image inspect "$IMG" --format '{{.Id}}' | cut -c8-19))"
docker run --rm --entrypoint cat "$IMG" /opt/strata/SOURCE.txt 2>/dev/null | head -3
for r in $(seq 1 "${REPS:-3}"); do
  for i in "${!imgs[@]}"; do run "${imgs[$i]}" "bench-i$i-r$r"; done
done | tee "$OUT/bench.txt"
for i in "${!imgs[@]}"; do
  run "${imgs[$i]}" "parity-i$i" --deterministic --spec-follow /work/follow.tok --window-hashes /o/wh-i$i.txt --adapt-every 0 >/dev/null
  h=$(md5sum < "$OUT/wh-i$i.txt" 2>/dev/null | cut -c1-8)
  echo "window hashes ${imgs[$i]}: ${h:-none}"
done | tee "$OUT/parity.txt"
if [ -n "${REF_WH:-}" ]; then
  ref=$REF_WH; [ -f "$REF_WH" ] && ref=$(md5sum < "$REF_WH" | cut -c1-8)
  h=$(md5sum < "$OUT/wh-i0.txt" 2>/dev/null | cut -c1-8)
  [ "$h" = "$ref" ] && echo "PARITY OK: $IMG window hashes $h == reference $ref" || echo "PARITY FAIL: $IMG $h != reference $ref"
fi | tee -a "$OUT/parity.txt"
for i in "${!imgs[@]}"; do
  m=$(grep -E "^bench-i$i-" "$OUT/bench.txt" | grep -oE 'decode=[0-9.]+' | cut -d= -f2 | sort -n | awk '{a[NR]=$1} END{if(NR) printf "%s (n=%d, %s-%s)", a[int((NR+1)/2)], NR, a[1], a[NR]}')
  echo "decode median ${imgs[$i]}: $m tok/s"
done | tee -a "$OUT/parity.txt"
echo "results in $OUT"
