#!/bin/bash
# ds_run.sh NAME [llama-server args]  -- launch llama-server, wait for health, run bench.py (config ds/bench-NAME.json, created from cmoe template)
name=$1; shift
export WORK_DIR=${WORK_DIR:-$(cd "$(dirname "$0")" && pwd)} PORT=${PORT:-8080}
cd "$WORK_DIR"
./ds_llama.sh $name "$@" > /dev/null
for i in $(seq 1 120); do curl -s 127.0.0.1:$PORT/health | grep -q ok && break; sleep 10; done
cd ds
sed "s/\"ds-llama-cmoe\"/\"ds-$name\"/" bench-llama-cmoe.json > bench-$name.json
python3 ../tools/bench.py run bench-$name.json --reps ${REPS:-6} > bench-$name.out 2>&1
docker logs dssrv > "$WORK_DIR/logs/ds/$name.server.log" 2>&1
echo DONE >> bench-$name.out
