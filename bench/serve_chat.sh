#!/usr/bin/env bash
# serve_chat.sh NAME  -- one engine, the 7 chat prompts of /work/chat7.txt (first = warm-up, 16 tokens), 512 tokens each
set -u
ulimit -l unlimited 2>/dev/null || true
E=$(dirname $(find /opt/strata/components/shapes/q4_lite -type f -name strata | head -1))
BIN=${BIN:-$E/strata}
export LD_LIBRARY_PATH=$E:${LD_LIBRARY_PATH:-}
QWEN4_DIR=${QWEN4_DIR:-/models/Qwen4-35B-A3B-UD-IQ4_XS}   # dir with pack/, trunk40.gguf, mtp/ and the PLE GGUF
name=$1; shift
mkdir -p /work/logs/serve
{ i=0; while read -r ids; do n=512; [ $i = 0 ] && n=16; echo "GEN $n ckpt=0 $ids"; i=$((i+1)); done < /work/chat7.txt; } | \
"$BIN" --pack ${PACK:-$QWEN4_DIR/pack} --native ${MODEL:-$QWEN4_DIR/trunk40.gguf} ${DENSE:+--native-dense-gguf $DENSE} \
  --ple-gguf ${PLE:-$QWEN4_DIR/Qwen4-35B-A3B-PLE-Q4.gguf} --ple-io ram \
  --expert-profile ${PROF:-/opt/strata/terminal/data/qwen4_strp_ranks.bin} --expert-cache auto \
  --max-context 262144 --kv q4_0 --spec 4 --prefill ${PREFILL:-2048} \
  --gpu 0 --kv-grow --mtp ${MTPDIR:-$QWEN4_DIR/mtp} --serve "$@" \
  > /work/logs/serve/$name.out 2> /work/logs/serve/$name.err
grep "^DONE" /work/logs/serve/$name.out | awk -v n=$name '{ if (NR>1) printf "%s req%d tokens=%s decode_ms=%s tok/s=%.1f\n", n, NR-1, $2, $5, $2*1000/$5 }'
