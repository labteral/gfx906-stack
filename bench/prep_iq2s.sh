#!/bin/bash
# prep_iq2s.sh - prepare the GSQ-RCO IQ2_S GGUF downloaded by dl_small.sh for the strata engine (Strata's
# docs/QWEN4_35B.md sections 2 and 14): MTP patch, 40-block trunk view, native pack, uniform expert profile, MTP runtime.
# Env: MODELS (host model dir, default /models), BUILD_DIR (host dir with the Strata source tree in src/, default
#      $HOME/gfx906-build), IQ2S_GGUF, MTP_PATCH (as in dl_small.sh), IMAGE
set -x
MODELS=${MODELS:-/models}; BUILD_DIR=${BUILD_DIR:-$HOME/gfx906-build}
IMAGE=${IMAGE:-mixa3607/strata-gfx906:v0.2.31-rocm-10.1}
D=$MODELS/qwen4-small; F=${IQ2S_GGUF:-Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf}; P=${MTP_PATCH:-IQ2_S-mtp-20261207.bin}
[ -f "$D/$F" ] || { echo "missing $D/$F (run dl_small.sh first)"; exit 1; }
cd "$D" || exit 1
grep "IQ2_S" SHA256SUMS-gguf.txt
sha256sum $F
PY="docker run --rm -v $MODELS:/models -v $BUILD_DIR/src:/src:ro --entrypoint /opt/strata/terminal/python/bin/python3 $IMAGE"
M=/models/qwen4-small
$PY $M/apply_mtp_patch.py --src $M/$F --patch $M/$P --in-place
sha256sum $F
$PY /src/terminal/tools/qwen4_split_gguf.py --gguf $M/$F --out $M/iq2s-trunk40.gguf
$PY /src/terminal/tools/iq_pack.py --gguf $M/iq2s-trunk40.gguf --out $M/iq2s-pack --compat-bf16
$PY /src/terminal/tools/make_profile.py --no-base --n-layer 40 --n-expert 256 --out $M/iq2s-uniform-profile.bin
$PY /src/terminal/tools/qwen4_mtp_rt.py --gguf $M/$F --out $M/iq2s-mtp-rt --experts native
cp $BUILD_DIR/src/terminal/data/draft_vocab.bin $D/iq2s-mtp-rt/ 2>/dev/null || docker run --rm -v $MODELS:/models --entrypoint cp $IMAGE /opt/strata/terminal/data/draft_vocab.bin $M/iq2s-mtp-rt/
ls -la $D $D/iq2s-pack $D/iq2s-mtp-rt
echo PREP_DONE
