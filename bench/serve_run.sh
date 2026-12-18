#!/usr/bin/env bash
# serve_run.sh NAME NREQ [extra engine args]  -- one engine, NREQ identical GEN requests over stdin (inside strata image)
set -u
ulimit -l unlimited 2>/dev/null || true
E=$(dirname $(find /opt/strata/components/shapes/q4_lite -type f -name strata | head -1))
BIN=${BIN:-$E/strata}
export LD_LIBRARY_PATH=$E:${LD_LIBRARY_PATH:-}
TOKFILE=${TOKFILE:-/work/qwen4_prompt.tok}
QWEN4_DIR=${QWEN4_DIR:-/models/Qwen4-35B-A3B-UD-IQ4_XS}   # dir with pack/, trunk40.gguf, mtp/ and the PLE GGUF
name=$1; n=$2; shift 2
mkdir -p /work/logs/serve
ids=$(tr -d " \n" < $TOKFILE)
{ for i in $(seq 1 $n); do echo "GEN ${MAXNEW:-256} ${GENKEYS:-ckpt=0} $ids"; sleep ${GAP:-0}; done; } | \
"$BIN" --pack ${PACK:-$QWEN4_DIR/pack} --native ${MODEL:-$QWEN4_DIR/trunk40.gguf} ${DENSE:+--native-dense-gguf $DENSE} \
  --ple-gguf ${PLE:-$QWEN4_DIR/Qwen4-35B-A3B-PLE-Q4.gguf} --ple-io ram \
  --expert-profile ${PROF:-/opt/strata/terminal/data/qwen4_strp_ranks.bin} --expert-cache ${CACHE:-auto} \
  --max-context ${CTX:-262144} --kv ${KV:-q4_0} --spec ${SPEC:-4} --prefill ${PREFILL:-2048} \
  --gpu 0 --kv-grow --mtp ${MTPDIR:-$QWEN4_DIR/mtp} --serve "$@" \
  > /work/logs/serve/$name.out 2> /work/logs/serve/$name.err
echo "rc=$?"
grep -E "decode timing|GPU stages|distinct experts|prefill .* tokens in" /work/logs/serve/$name.err | tail -n 20
