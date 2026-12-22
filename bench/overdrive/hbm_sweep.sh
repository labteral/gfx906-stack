#!/bin/bash
# hbm_sweep.sh POINTS_FILE - HBM2 timing sweep with amdmemtweak and a correctness gate (cards without memory ECC).
# Run under the GPU lock. Each line of POINTS_FILE: "NAME key=value [key=value ...]" (amdmemtweak option names in
# lower case, e.g. rcdrd=15 rp=15); the first line must be "stock" (no keys). Never include rdrdscl (a lower value
# hangs the GPU). Per point: apply the timings on top of stock, run vram_test (sequential and random read-back),
# deterministic engine runs with a short and a long prompt (hashes must equal the stock ones), then two speed runs.
# Stops at the first failing point and writes the stock timings back.
# Environment: AMT (amdmemtweak binary), STOCK_T ("key=value ..." stock values of every key the sweep touches),
#   VRAM_TEST, TEST_IMAGE, OD_APPLY / OD_RESET (optional commands to apply/reset an overdrive point around the sweep),
#   and the model/engine variables of od_sweep.sh (WORK, MODEL_DIR, PLE, ENGINE, BUILD_DIR, IMAGE, TOK, TOK_LONG).
set -u
POINTS=$1
CARD=${CARD:-card1}
D=/sys/class/drm/$CARD/device
H=$(ls -d $D/hwmon/hwmon* | head -1)
WORK=${WORK:-$(cd "$(dirname "$0")/.." && pwd)}
BUILD_DIR=${BUILD_DIR:-$HOME/gfx906-build}
MODEL_DIR=${MODEL_DIR:-/models/qwen4}
PLE=${PLE:-$MODEL_DIR/Qwen4-35B-A3B-PLE-Q4.gguf}
OUT=${OUT:-$WORK/logs/hbm}
ENGINE=${ENGINE:-/b/strata}
IMAGE=${IMAGE:-mixa3607/strata-gfx906:v0.2.31-rocm-10.1}
AMT=${AMT:?set AMT to the amdmemtweak binary}
: "${STOCK_T:?set STOCK_T to the stock timings of the keys the sweep touches, e.g. \"rcdrd=16 rp=16\"}"
mkdir -p "$OUT"

amt() { local args=(); for kv in "$@"; do args+=("--${kv%%=*}" "${kv#*=}"); done; sudo "$AMT" --i ${GPU_INDEX:-0} "${args[@]}" >/dev/null; }
restore() { amt $STOCK_T; [ -n "${OD_RESET:-}" ] && $OD_RESET >/dev/null; echo "stock timings restored"; }
trap restore EXIT
[ -n "${OD_APPLY:-}" ] && $OD_APPLY

run() {  # name tokfile deterministic(0/1)
  local name=$1 tok=$2 det=$3 extra=()
  [ "$det" = 1 ] && extra=(--deterministic --window-hashes /work/${OUT#$WORK/}/$name.wh)
  local log=$OUT/$name.log
  timeout 900 $WORK/drun -v "$BUILD_DIR":/b --entrypoint bash $IMAGE -c "
    E=\$(dirname \$(find /opt/strata/components/shapes/q4_lite -type f -name strata | head -1)); export LD_LIBRARY_PATH=\$E
    $ENGINE --pack $MODEL_DIR/pack --native $MODEL_DIR/trunk40.gguf --ple-gguf $PLE --ple-io ram \
      --expert-profile /opt/strata/terminal/data/qwen4_strp_ranks.bin --expert-cache auto --max-context 262144 --kv q4_0 --spec 4 \
      --prefill 2048 --max-new 256 --tokens-file /work/$tok --gpu 0 --kv-grow --mtp $MODEL_DIR/mtp ${extra[*]:-}" > $log 2>&1
  local rc=$?
  local dec pre wh
  dec=$(grep -E '^decode ' $log | sed -E 's/.*-> *([0-9.]+) tok\/s.*/\1/')
  pre=$(grep -E '^prefill ' $log | sed -E 's/.*-> *([0-9.]+) tok\/s.*/\1/')
  wh=$( [ -f $OUT/$name.wh ] && md5sum < $OUT/$name.wh | cut -c1-8 )
  echo "$name rc=$rc decode=$dec prefill=$pre wh=${wh:-} Tmem=$(( $(cat $H/temp3_input) / 1000 ))"
}
hash_of() { echo "$1" | sed -E 's/.* wh=([0-9a-f]*) .*/\1/'; }

t_start=$(date +%s)
errs() { sudo journalctl -k --since "@$t_start" --no-pager 2>/dev/null | grep -ciE "amdgpu.*(timeout|reset|fault|hang)|ring .* timeout"; }
ref_s=""; ref_l=""
while read -r name keys; do
  [ -z "${name:-}" ] && continue
  case "$name" in \#*) continue ;; esac
  amt $STOCK_T
  [ -n "$keys" ] && amt $keys
  echo "== $name: ${keys:-stock timings}"
  ok=1
  if [ -n "${VRAM_TEST:-}" ]; then
    timeout 400 $WORK/drun -v "$(dirname "$VRAM_TEST")":/vt --entrypoint /vt/"$(basename "$VRAM_TEST")" ${TEST_IMAGE:-$IMAGE} ${VRAM_GIB:-13} ${VRAM_SEC:-60} > $OUT/${name}_vram.log 2>&1 || ok=0
    echo "${name}_vram $(tail -1 $OUT/${name}_vram.log)"
  fi
  if [ $ok = 1 ]; then
    for i in 1 2; do
      line=$(run ${name}_s$i ${TOK:-prompt_62.tok} 1); echo "$line"; h=$(hash_of "$line")
      echo "$line" | grep -q "rc=0 " || ok=0
      [ -z "$ref_s" ] && ref_s=$h
      [ -n "$h" ] && [ "$h" = "$ref_s" ] || ok=0
    done
    line=$(run ${name}_l1 ${TOK_LONG:-prompt_32k.tok} 1); echo "$line"; h=$(hash_of "$line")
    echo "$line" | grep -q "rc=0 " || ok=0
    [ -z "$ref_l" ] && ref_l=$h
    [ -n "$h" ] && [ "$h" = "$ref_l" ] || ok=0
  fi
  [ "$(errs)" = 0 ] || ok=0
  if [ $ok = 1 ]; then
    for i in 1 2 3; do run ${name}_spd$i ${TOK:-prompt_62.tok} 0; done
    echo "$name OK"
  else
    echo "$name BAD - stopping the sweep"; break
  fi
done < "$POINTS"
