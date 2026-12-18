#!/usr/bin/env bash
# ab_run.sh NAME REPS [extra engine args...]   (runs INSIDE the strata image)
# env: BIN (engine binary; default image q4_lite engine), TOKFILE (default /work/qwen4_prompt.tok),
#      MAXNEW (256), SPEC (4), PREFILL (2048), KV (q4_0), CTX (262144), BASEARGS_OFF=1 to drop --mtp/--kv-grow,
#      QWEN4_DIR (model dir inside the container), PACK, MODEL, PLE, MTPDIR (default: under QWEN4_DIR)
set -u
ulimit -l unlimited 2>/dev/null || true
E=$(dirname $(find /opt/strata/components/shapes/q4_lite -type f -name strata | head -1))
BIN=${BIN:-$E/strata}
export LD_LIBRARY_PATH=$E:${LD_LIBRARY_PATH:-}
TOKFILE=${TOKFILE:-/work/qwen4_prompt.tok}
QWEN4_DIR=${QWEN4_DIR:-/models/Qwen4-35B-A3B-UD-IQ4_XS}   # dir with pack/, trunk40.gguf, mtp/ and the PLE GGUF
PACK=${PACK:-$QWEN4_DIR/pack}
M=${MODEL:-$QWEN4_DIR/trunk40.gguf}
PLE=${PLE:-$QWEN4_DIR/Qwen4-35B-A3B-PLE-Q4.gguf}
MTP=${MTPDIR:-$QWEN4_DIR/mtp}
PROF=${PROF:-/opt/strata/terminal/data/qwen4_strp_ranks.bin}
name=$1; reps=$2; shift 2
mkdir -p /work/logs/ab
HW=$(ls -d /sys/class/drm/card1/device/hwmon/hwmon* | head -1)
STD=(--gpu 0 --kv-grow --mtp $MTP)
[ "${BASEARGS_OFF:-0}" = 1 ] && STD=(--gpu 0)
for r in $(seq 1 $reps); do
  log=/work/logs/ab/$name.r$r.log; mon=/work/logs/ab/$name.r$r.mon
  ( while :; do echo "$(date +%s.%N) $(cat $HW/temp1_input) $(cat $HW/temp2_input 2>/dev/null) $(cat $HW/power1_average 2>/dev/null || cat $HW/power1_input) $(grep '\*' /sys/class/drm/card1/device/pp_dpm_sclk | awk '{print $2}') $(cat /sys/class/drm/card1/device/gpu_busy_percent)"; sleep 0.25; done > $mon ) &
  mp=$!
  t0=$(date +%s.%N)
  ${PROF_CMD:-} "$BIN" --pack "$PACK" --native "$M" --ple-gguf "$PLE" --ple-io ram \
    --expert-profile "$PROF" ${DENSE:+--native-dense-gguf $DENSE} --expert-cache ${CACHE:-auto} \
    --max-context ${CTX:-262144} --kv ${KV:-q4_0} --spec ${SPEC:-4} --prefill ${PREFILL:-2048} \
    --max-new ${MAXNEW:-256} --tokens-file "$TOKFILE" "${STD[@]}" "$@" > $log 2>&1
  rc=$?
  kill $mp 2>/dev/null; wait $mp 2>/dev/null
  dec=$(grep -E "^decode " $log | sed -E 's/.*-> *([0-9.]+) tok\/s.*/\1/')
  pre=$(grep -E "^prefill " $log | sed -E 's/.*-> *([0-9.]+) tok\/s.*/\1/')
  acc=$(grep -E "^speculation" $log | sed -E 's/.*\(([0-9.]+)\), ([0-9.]+) tokens per round.*/\1 \2/')
  wfr=$(grep -E "^verify window" $log | sed -E 's/.*wait for rings ([0-9.]+) +pool ([0-9.]+).*/\1 \2/')
  mtp=$(grep -E "^mtp " $log | sed -E 's/^mtp +([0-9.]+) ms.*/\1/')
  outh=$(grep -E "^output" $log | md5sum | cut -c1-8)
  # temps/power while engine ran: max edge temp, max junction, mean power, max sclk seen
  mstat=$(awk '{t=$2/1000; j=$3/1000; p=$4/1e6; if(t>mt)mt=t; if(j>mj)mj=j; s+=p; n++; c=$5; gsub("Mhz","",c); if(c+0>mc)mc=c+0} END{printf "Tmax=%.0f Tjmax=%.0f Pavg=%.0fW sclkmax=%s", mt, mj, s/n, mc}' $mon)
  echo "$name r$r rc=$rc decode=$dec prefill=$pre acc_tpr=[$acc] wait_pool=[$wfr] mtp=$mtp out=$outh $mstat" | tee -a /work/logs/ab/summary.txt
done
