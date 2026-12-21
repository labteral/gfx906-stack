#!/bin/bash
# llama_np.sh TAG NP "CONC LIST" GGUF "EXTRA ARGS" -- llama-server (HIP build with the engines/llama.cpp RPW patches 0001-0002,
# run with GGML_HIP_MMVQ_RPW_DENSE=0) with -np NP, then REPS bursts of CONC concurrent 512-token chats (ignore_eos,
# thinking off) per CONC; pmon at 10 Hz.  GGUF is a path under $MODELS.
# Env: REPS (2), CTXSLOT (4096), MAXT (512), LENV (env for the server), MODELS (default /models), PORT (default 8080),
#      LLAMA_BIN (host dir with llama-server and its libraries, default $HOME/gfx906-ci/work/build-hip/bin),
#      CPUSET (docker --cpuset-cpus, default: all)
cd "$(dirname "$0")" || exit 1   # scripts, cfg/, logs/ and res/ live in this directory
MODELS=${MODELS:-/models}; LLAMA_BIN=${LLAMA_BIN:-$HOME/gfx906-ci/work/build-hip/bin}; PORT=${PORT:-8080}
tag=$1; np=$2; concs=$3; gguf=$4; extra=$5
[ "${LOCKED:-0}" = 1 ] || { exec 8>"${GFX906_GPU_LOCK:-/tmp/gfx906-gpu.lock}"; flock 8; exec 9>"${GFX906_CPU_LOCK:-/tmp/gfx906-cpu.lock}"; flock 9; }
echo "locks taken $(date -Is)"
mkdir -p logs res
PM=logs/pmon-$tag.txt; export OUT=res/$tag.jsonl TAG=$tag PORT API=llama
cleanup() { docker stop -t 30 ssp-llama > /dev/null 2>&1; docker rm -f ssp-llama > /dev/null 2>&1; ./knob.sh reset > /dev/null; kill $pmp 2>/dev/null; echo "cleanup done $(date -Is)"; }
trap cleanup EXIT
trap 'exit 1' INT TERM
./knob.sh reset > /dev/null
python3 pmon.py $PM 10 & pmp=$!
docker rm -f ssp-llama > /dev/null 2>&1
docker run -d --name ssp-llama ${CPUSET:+--cpuset-cpus=$CPUSET} --device=/dev/kfd --device=/dev/dri --group-add 44 --group-add 990 --ipc=host \
  --ulimit memlock=-1 --security-opt seccomp=unconfined -v "$MODELS":/models:ro -v "$LLAMA_BIN":/l:ro -p 127.0.0.1:$PORT:$PORT \
  --entrypoint bash local/strata-gfx906-build:rocm10.1 -c "env LD_LIBRARY_PATH=/l GGML_HIP_MMVQ_RPW_DENSE=0 ${LENV:-} /l/llama-server -m /models/$gguf \
  -ngl 99 -fa on -c $(( ${CTXSLOT:-4096} * np )) -np $np -t 14 --host 0.0.0.0 --port $PORT --no-webui $extra" > /dev/null || exit 1
for i in $(seq 1 200); do curl -s -m 5 127.0.0.1:$PORT/health | grep -q ok && break; docker inspect -f '{{.State.Running}}' ssp-llama | grep -q true || { docker logs --tail 30 ssp-llama; exit 1; }; sleep 3; done
docker logs ssp-llama 2>&1 > logs/$tag.server.log; grep -E "n_slots|n_ctx|offloaded|speculative|draft" logs/$tag.server.log | head -8 | cut -c1-200
python3 client.py decode warm 1 1 64 $PM > /dev/null
python3 client.py decode warm $np 1 64 $PM > /dev/null
for r in $(seq 1 ${REPS:-2}); do for c in $concs; do
  python3 client.py decode "c$c" $c 1 ${MAXT:-512} $PM | python3 -c "import json,sys; d=json.loads(sys.stdin.read()); import statistics as s; sd=[p.get('srv_dec') or 0 for p in d['per']]; print('  $tag c$c r$r agg', d['agg_tok_s'], 'tok/s req_dec_med', d['req_dec_med'], 'srv_dec_med', round(s.median(sd),1), 'ttft_med', d['ttft_med'], 'max', d['ttft_max'], 'lat_max', d['lat_max'], 'tok', d['tokens'], 'P', d.get('P_avg_W'), 'tok/J', d.get('tok_per_J'), 'err', d['errors'])"
done; done
docker logs ssp-llama 2>&1 | grep -E "draft acceptance|accept" | tail -2 | cut -c1-200
echo "llama_np $tag done $(date -Is)"
