#!/bin/bash
# dl_small.sh - download (resumable) the Qwen4-35B-A3B variants that fit in 16 GB: a GSQ-RCO IQ2_S GGUF with its MTP patch,
# and the official strata-engine Compact / Compact-v3 / MTP .strata files.  Output: $MODELS/qwen4-small
# Env: MODELS (default /models), IQ2S_REPO (Hugging Face repo with the GSQ-RCO IQ2_S GGUF and mtp_patch/; required),
#      IQ2S_GGUF (first shard name), MTP_PATCH (MTP patch file name), STRATA_REPO (default strata-engine/Qwen4-35B-A3B-Strata)
MODELS=${MODELS:-/models}
: "${IQ2S_REPO:?set IQ2S_REPO to the Hugging Face repo (user/name) that hosts the Qwen4-35B-A3B GSQ-RCO IQ2_S GGUF}"
IQ2S_GGUF=${IQ2S_GGUF:-Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf}
MTP_PATCH=${MTP_PATCH:-IQ2_S-mtp-20261207.bin}
D=$MODELS/qwen4-small; mkdir -p "$D"; cd "$D" || exit 1
dl() { curl -sSL -C - --retry 5 -o "$2" "$1" || echo "FAIL $2"; echo "got $2 $(stat -c %s "$2")"; }
B1=https://huggingface.co/$IQ2S_REPO/resolve/main
B2=https://huggingface.co/${STRATA_REPO:-strata-engine/Qwen4-35B-A3B-Strata}/resolve/main
dl $B1/mtp_patch/$MTP_PATCH $MTP_PATCH
dl $B1/mtp_patch/apply_mtp_patch.py apply_mtp_patch.py
dl $B1/SHA256SUMS.txt SHA256SUMS-gguf.txt
dl $B2/SHA256SUMS.txt SHA256SUMS-strata.txt
dl $B2/Qwen4-35B-A3B-MTP.strata Qwen4-35B-A3B-MTP.strata
dl $B1/$IQ2S_GGUF $IQ2S_GGUF
dl $B2/Qwen4-35B-A3B-Compact.strata Qwen4-35B-A3B-Compact.strata
dl $B2/Qwen4-35B-A3B-Compact-v3.strata Qwen4-35B-A3B-Compact-v3.strata
echo DL_DONE
