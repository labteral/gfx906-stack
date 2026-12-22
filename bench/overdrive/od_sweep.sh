#!/bin/bash
# od_sweep.sh POINTS_FILE - overdrive sweep on a gfx906 card with a bitwise correctness gate.
# Run under the GPU lock (serve/gpu-exclusive.sh bench/overdrive/od_sweep.sh points.txt). Needs the overdrive bit
# in amdgpu.ppfeaturemask (pp_od_clk_voltage present, see od_enable.sh). Always writes the stock values back on exit.
#
# Environment:
#   STOCK      "sclk_mhz mclk_mhz vddc_mv" of the card's stock curve point 2 (required), e.g. "1801 1000 1110"
#   MODEL_DIR  Qwen4 folder prepared for Strata (pack/, trunk40.gguf, mtp/), as a path inside the container;
#              bench/drun mounts $MODELS at /models                                     [/models/qwen4]
#   PLE        the PLE table GGUF                                                      [$MODEL_DIR/Qwen4-35B-A3B-PLE-Q4.gguf]
#   TOK        prompt token file inside WORK (short prompt = decode load; a 32K prompt = hot prefill load)
#   ENGINE     engine binary path inside the container                                 [/b/strata]
#   BUILD_DIR  host folder mounted at /b                                               [$HOME/gfx906-build]
#   DET        deterministic runs per point [2]; SOAK_MIN soak minutes per point [0]; VRAM_TEST path of vram_test
#   CARD [card1], MODELS [/models], WORK [the bench/ folder], OUT [$WORK/logs/od], IMAGE, TEST_IMAGE
#
# POINTS_FILE: one point per line "NAME SCLK_MHZ MCLK_MHZ VDDC_MV" ("-" keeps the stock value of a field).
# Per point: apply, then run the Strata Qwen4 IQ2_S bench twice with --deterministic --window-hashes (the hash
# must equal the stock reference: any wrong bit changes it), then twice in normal mode for speed and power.
# A point with a hash mismatch, an engine error or a new amdgpu error in dmesg is marked BAD and the sweep stops.
set -u
POINTS=$1
CARD=${CARD:-card1}
D=/sys/class/drm/$CARD/device
H=$(ls -d $D/hwmon/hwmon* | head -1)
OD=$D/pp_od_clk_voltage
WORK=${WORK:-$(cd "$(dirname "$0")/.." && pwd)}
MODELS=${MODELS:-/models}
BUILD_DIR=${BUILD_DIR:-$HOME/gfx906-build}
MODEL_DIR=${MODEL_DIR:-/models/qwen4}
PLE=${PLE:-$MODEL_DIR/Qwen4-35B-A3B-PLE-Q4.gguf}
OUT=${OUT:-$WORK/logs/od}
ENGINE=${ENGINE:-/b/strata}
IMAGE=${IMAGE:-mixa3607/strata-gfx906:v0.2.31-rocm-10.1}
mkdir -p "$OUT"
[ -e "$OD" ] || { echo "no $OD (overdrive not enabled)"; exit 2; }

# Stock values: STOCK="SCLK MCLK MV" (required; `echo r` does not restore the voltage curve on Vega 20, so the
# reset writes them back explicitly).
if [ -z "${STOCK:-}" ]; then echo 'set STOCK="sclk_mhz mclk_mhz vddc_mv", the stock point 2 of the card, for example STOCK="1801 1000 1110"'; exit 2; fi
read -r stock_sclk stock_mclk stock_mv <<< "$STOCK"
reset_od() {
  for c in r "s 1 $stock_sclk" "m 1 $stock_mclk" "vc 2 $stock_sclk $stock_mv" c; do echo "$c" | sudo tee $OD >/dev/null; done
}
show_point2() { awk '/^OD_VDDC_CURVE:/{f=1;next} /^OD_/{f=0} f && /^2:/{print $2, $3}' $OD; }
trap 'reset_od; echo "overdrive reset: point 2 = $(show_point2)"' EXIT
echo "stock: sclk=$stock_sclk mclk=$stock_mclk vddc(point 2)=$stock_mv mV"

run() {  # name deterministic(0/1) -> prints one result line
  local name=$1 det=$2 extra=()
  [ "$det" = 1 ] && extra=(--deterministic --window-hashes /work/${OUT#$WORK/}/$name.wh)
  local log=$OUT/$name.log mon=$OUT/$name.mon
  ( while :; do echo "$(cat $H/power1_input 2>/dev/null || cat $H/power1_average) $(cat $H/temp2_input) $(cat $H/temp3_input) $(grep '\*' $D/pp_dpm_sclk | awk '{print $2}') $(grep '\*' $D/pp_dpm_mclk | awk '{print $2}') $(cat $H/in0_input)"; sleep 0.1; done > $mon ) & local mp=$!
  timeout 900 $WORK/drun -v "$BUILD_DIR":/b --entrypoint bash $IMAGE -c "
    E=\$(dirname \$(find /opt/strata/components/shapes/q4_lite -type f -name strata | head -1)); export LD_LIBRARY_PATH=\$E
    $ENGINE --pack $MODEL_DIR/pack --native $MODEL_DIR/trunk40.gguf --ple-gguf $PLE --ple-io ram \
      --expert-profile /opt/strata/terminal/data/qwen4_strp_ranks.bin --expert-cache auto --max-context 262144 --kv q4_0 --spec 4 \
      --prefill 2048 --max-new 256 --tokens-file /work/${TOK:-prompt_62.tok} --gpu 0 --kv-grow --mtp $MODEL_DIR/mtp ${extra[*]:-}" > $log 2>&1
  local rc=$?
  kill $mp 2>/dev/null; wait $mp 2>/dev/null
  local dec pre wh ms
  dec=$(grep -E '^decode ' $log | sed -E 's/.*-> *([0-9.]+) tok\/s.*/\1/')
  pre=$(grep -E '^prefill ' $log | sed -E 's/.*-> *([0-9.]+) tok\/s.*/\1/')
  wh=$( [ -f $OUT/$name.wh ] && md5sum < $OUT/$name.wh | cut -c1-8 )
  ms=$(awk '$1>100000000{n++; p+=$1/1e6; if($2>tj)tj=$2; if($3>tm)tm=$3; v+=$6} END{if(n)printf "P=%.0fW Tj=%.0f Tmem=%.0f V=%.0fmV", p/n, tj/1000, tm/1000, v/n}' $mon)
  echo "$name rc=$rc decode=$dec prefill=$pre wh=${wh:-} $ms sclk=$(sort -k4 $mon | awk '{print $4}' | sort -u | tail -1)"
}

t_start=$(date +%s)
errs() { sudo journalctl -k --since "@$t_start" --no-pager 2>/dev/null | grep -ciE "amdgpu.*(timeout|reset|fault|hang)|ring .* timeout"; }
e0=0
ref=""
while read -r name sclk mclk mv; do
  [ -z "${name:-}" ] && continue
  case "$name" in \#*) continue ;; esac
  reset_od
  [ "$sclk" = - ] && sclk=$stock_sclk
  [ "$mclk" = - ] && mclk=$stock_mclk
  [ "$mv" = - ] && mv=$stock_mv
  echo "s 1 $sclk" | sudo tee $OD >/dev/null || { echo "$name BAD (sclk rejected)"; continue; }
  echo "m 1 $mclk" | sudo tee $OD >/dev/null || { echo "$name BAD (mclk rejected)"; continue; }
  echo "vc 2 $sclk $mv" | sudo tee $OD >/dev/null || { echo "$name BAD (curve rejected)"; continue; }
  echo c | sudo tee $OD >/dev/null
  echo "== $name: sclk=$sclk mclk=$mclk vddc=$mv"
  ok=1
  for i in $(seq ${DET:-2}); do
    line=$(run ${name}_det$i 1); echo "$line"
    wh=$(echo "$line" | sed -E 's/.* wh=([0-9a-f]*) .*/\1/')
    echo "$line" | grep -q "rc=0 " || ok=0
    if [ -z "$ref" ]; then ref=$wh; echo "reference hash: $ref"; [ -n "$ref" ] || { echo "no window hash produced"; ok=0; }; fi
    [ "$wh" = "$ref" ] || ok=0
  done
  # optional soak: SOAK_MIN minutes alternating a VRAM pattern test (VRAM_TEST = path of the vram_test binary) and
  # deterministic engine runs; every hash must match and the pattern test must report no wrong bit
  if [ $ok = 1 ] && [ "${SOAK_MIN:-0}" -gt 0 ] && [ "$name" != stock ]; then
    end=$(( $(date +%s) + SOAK_MIN * 60 )); k=0
    while [ "$(date +%s)" -lt "$end" ] && [ $ok = 1 ]; do
      k=$((k + 1))
      if [ -n "${VRAM_TEST:-}" ]; then
        timeout 300 $WORK/drun -v "$(dirname "$VRAM_TEST")":/vt --entrypoint /vt/"$(basename "$VRAM_TEST")" ${TEST_IMAGE:-$IMAGE} ${VRAM_GIB:-13} 40 > $OUT/${name}_vram$k.log 2>&1 || ok=0
        echo "${name}_vram$k $(tail -1 $OUT/${name}_vram$k.log)"
      fi
      line=$(run ${name}_soak$k 1)
      wh=$(echo "$line" | sed -E 's/.* wh=([0-9a-f]*) .*/\1/')
      echo "$line" | grep -q "rc=0 " || ok=0
      [ "$wh" = "$ref" ] || { ok=0; echo "$line"; }
    done
    echo "${name} soak: $k rounds, ok=$ok"
  fi
  [ "$(errs)" = "$e0" ] || ok=0
  if [ $ok = 1 ]; then
    for i in 1 2; do run ${name}_spd$i 0; done
    echo "$name OK"
  else
    echo "$name BAD (hash/engine/dmesg) - stopping the sweep"; break
  fi
done < "$POINTS"
