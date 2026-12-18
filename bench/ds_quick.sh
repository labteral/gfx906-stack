#!/bin/bash
# ds_quick.sh NAME [llama-server args] -- restart server, 2 decode samples, no cN, no prefill
name=$1; shift
export WORK_DIR=${WORK_DIR:-$(cd "$(dirname "$0")" && pwd)} PORT=${PORT:-8080}
cd "$WORK_DIR"; ./ds_llama.sh $name "$@" > /dev/null
for i in $(seq 1 120); do curl -s 127.0.0.1:$PORT/health | grep -q ok && break; sleep 5; done
cd ds; sed "s/\"ds-llama-cmoe\"/\"ds-$name\"/; s/\[4096, 32768\]/[]/" bench-llama-cmoe.json > bench-$name.json
python3 ../tools/bench.py run bench-$name.json --reps 2 --skip-cN 2>&1 | grep "c1 median"
echo "vram $(( $(cat /sys/class/drm/card1/device/mem_info_vram_used) / 1048576 )) MiB"
