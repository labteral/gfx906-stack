#!/usr/bin/env bash
# Same engine-level bench as the 2x RTX 3060 reference bench.sh, for gfx906 in the Strata image.
# Env: QWEN4_DIR (model dir inside the container), PACK, MODEL, PLE, MTPDIR (default: under QWEN4_DIR)
set -u
ulimit -l unlimited 2>/dev/null || true
E=$(dirname $(find /opt/strata/components/shapes/q4_lite -type f -name strata | head -1))
export LD_LIBRARY_PATH=$E:${LD_LIBRARY_PATH:-}
TOKS=$(cat /work/qwen4_prompt.tok)
[ -n "$TOKS" ] || { echo "tokenizer failed"; exit 1; }
QWEN4_DIR=${QWEN4_DIR:-/models/Qwen4-35B-A3B-UD-IQ4_XS}   # dir with pack/, trunk40.gguf, mtp/ and the PLE GGUF
PACK=${PACK:-$QWEN4_DIR/pack}
M=${MODEL:-$QWEN4_DIR/trunk40.gguf}
PLE=${PLE:-$QWEN4_DIR/Qwen4-35B-A3B-PLE-Q4.gguf}
MTP=${MTPDIR:-$QWEN4_DIR/mtp}
PROF=/opt/strata/terminal/data/qwen4_strp_ranks.bin
name=$1; shift
echo "================ ARM: $name ================"
${PROF_CMD:-} "$E/strata" --pack "$PACK" --native "$M" --ple-gguf "$PLE" --ple-io ram \
  --expert-profile "$PROF" --expert-cache auto \
  --max-context 262144 --kv q4_0 --spec 4 --prefill 2048 \
  --max-new 256 --tokens "$TOKS" "$@" > /work/logs/$name.log 2>&1
echo "rc=$?"
grep -E "speculation|verify window|decode   |prefill  |peer|adaptive tier|mtp |expert|VRAM|error|fail|oom" /work/logs/$name.log | tail -n 25
