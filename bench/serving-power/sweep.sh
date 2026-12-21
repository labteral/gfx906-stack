#!/bin/bash
# sweep.sh MODEL TAG SETTING... -- one Strata server (MODEL iq2|iq4, solo, 3060-protocol launch settings), then for every
# SETTING (knob.sh spec, e.g. default, cap=150, lvl=low, s=3,m=2, fan=255): apply, settle, decode block + prefill block,
# measured with pmon at 10 Hz; every setting is reverted (knob.sh reset) before the next and on exit.
# Env: NDEC (3 sequential decode requests), MAXT (1024), NPF (2 prefill requests), LINES (300 ~ 8K tokens), SETTLE (5 s),
#      CTX (131072), plus those of srv.sh / mkcfg.py / knob.sh.  Needs sudo for knob.sh.
cd "$(dirname "$0")" || exit 1   # scripts, cfg/, logs/ and res/ live in this directory
model=$1; tag=$2; shift 2
[ "${LOCKED:-0}" = 1 ] || { exec 8>"${GFX906_GPU_LOCK:-/tmp/gfx906-gpu.lock}"; flock 8; exec 9>"${GFX906_CPU_LOCK:-/tmp/gfx906-cpu.lock}"; flock 9; }
echo "locks taken $(date -Is)"
mkdir -p logs res
PM=logs/pmon-$tag.txt; OUTF=res/$tag.jsonl
cleanup() { ./knob.sh reset; ./srv.sh stop; kill $pmp 2>/dev/null; echo "cleanup done $(date -Is)"; }
trap cleanup EXIT
trap 'exit 1' INT TERM
./knob.sh reset
python3 pmon.py $PM 10 & pmp=$!
python3 mkcfg.py $tag $model 1 0 ${CTX:-131072} > /dev/null
./srv.sh start $tag || exit 1
export OUT=$OUTF TAG=$tag
python3 client.py decode warm 1 1 64 $PM > /dev/null
python3 client.py prefill warm 1 ${LINES:-300} $PM > /dev/null
python3 client.py idle idle-loaded 8 $PM
for s in "$@"; do
  ./knob.sh reset > /dev/null; ./knob.sh "$s"; sleep ${SETTLE:-5}
  python3 client.py decode "$s" 1 ${NDEC:-3} ${MAXT:-1024} $PM | python3 -c "import json,sys; d=json.loads(sys.stdin.read()); print('  dec', d['label'], d['req_dec_med'], 'tok/s', d.get('P_avg_W'), 'W', d.get('tok_per_J'), 'tok/J', 'Tj', d.get('Tj_max'), 'sclk', d.get('sclk_med'), 'mclk', d.get('mclk_med'))"
  python3 client.py prefill "$s" ${NPF:-2} ${LINES:-300} $PM | python3 -c "import json,sys; d=json.loads(sys.stdin.read()); print('  pre', d['label'], d['pp_tok_s'], 'tok/s', d.get('P_avg_W'), 'W', d.get('tok_per_J'), 'tok/J', 'Tj', d.get('Tj_max'), 'sclk', d.get('sclk_med'), d['prompt_tokens'])"
done
python3 client.py idle idle-end 8 $PM
echo "sweep $tag done $(date -Is)"
