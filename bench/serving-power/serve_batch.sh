#!/bin/bash
# serve_batch.sh MODEL TAG PARALLEL BATCHMTP "CONC LIST" -- one Strata server with "parallel": PARALLEL (--batch) and
# optionally --batch-mtp, then REPS bursts of CONC concurrent 512-token chats for every CONC in the list; pmon at 10 Hz.
# Env: CTX (32768), REPS (2), MAXT (512), SETTING (knob.sh spec applied for the whole run, default: none), SENV (engine env),
#      plus those of srv.sh / mkcfg.py / knob.sh
cd "$(dirname "$0")" || exit 1   # scripts, cfg/, logs/ and res/ live in this directory
model=$1; tag=$2; par=$3; bmtp=$4; concs=$5
[ "${LOCKED:-0}" = 1 ] || { exec 8>"${GFX906_GPU_LOCK:-/tmp/gfx906-gpu.lock}"; flock 8; exec 9>"${GFX906_CPU_LOCK:-/tmp/gfx906-cpu.lock}"; flock 9; }
echo "locks taken $(date -Is)"
mkdir -p logs res
PM=logs/pmon-$tag.txt; export OUT=res/$tag.jsonl TAG=$tag
cleanup() { ./knob.sh reset > /dev/null; ./srv.sh stop; kill $pmp 2>/dev/null; echo "cleanup done $(date -Is)"; }
trap cleanup EXIT
trap 'exit 1' INT TERM
./knob.sh reset > /dev/null
[ -n "${SETTING:-}" ] && ./knob.sh "$SETTING"
python3 pmon.py $PM 10 & pmp=$!
python3 mkcfg.py $tag $model $par $bmtp ${CTX:-32768} > /dev/null
./srv.sh start $tag || exit 1
grep -hE "batch_slots|batch-mtp|VRAM free with everything|expert cache" logs/$tag.engine.log | cut -c1-220 | head -8
python3 client.py decode warm 1 1 64 $PM > /dev/null
python3 client.py decode warm $par 1 64 $PM > /dev/null
for r in $(seq 1 ${REPS:-2}); do for c in $concs; do
  python3 client.py decode "c$c" $c 1 ${MAXT:-512} $PM | python3 -c "import json,sys; d=json.loads(sys.stdin.read()); print('  $tag c$c r$r agg', d['agg_tok_s'], 'tok/s req_dec_med', d['req_dec_med'], 'min', d['req_dec_min'], 'ttft_med', d['ttft_med'], 'max', d['ttft_max'], 'lat_max', d['lat_max'], 'tok', d['tokens'], 'P', d.get('P_avg_W'), 'tok/J', d.get('tok_per_J'), 'err', d['errors'])"
done; done
grep -E "batch|slot" logs/$tag.engine.log | grep -vE "checkpoint pool" | tail -5 | cut -c1-250
echo "serve_batch $tag done $(date -Is)"
