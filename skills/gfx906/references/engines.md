# Engines on gfx906

## Strata (main engine for Qwen4 and Qwen3.8-Flash)

- Upstream Strata builds for gfx906 only by hand (`-DSTRATA_HIP_GFX906=ON -DCMAKE_HIP_ARCHITECTURES=gfx906`) and is not tested by its maintainers on this card. The repository pins a commit (`engines/strata/UPSTREAM`) and applies a patch series (`engines/strata/patches`), one change per patch, each with its measurement.
- Build: `docker/strata-gfx906/build.sh`, or `git am` the series on the pinned commit and build the `q4_lite` geometry (Qwen4) and the default geometry (Flash-Next).
- Check every Qwen4 build: the start-up log must say "11 exact speed switches" and "prompt kernels: every chunk runs 40 of 40 layers on the int8 kernels". Before patch 0034 a from-scratch build silently compiled the q4_lite paths out (9 switches, FP16 prompt path, half the prompt speed).
- Serve: `serve/` (OpenAI and Anthropic APIs via Strata's `serve.server`). Settings that work on one 16 GB card for Qwen4: `--gpu 0 --max-context 262144 --kv int8 --kv-resident 20480 --expert-cache auto --expert-profile <calibrated profile> --mtp <mtp dir> --spec 4 --spec-min-p 0.5 --prefill auto:16384 --ple-io ram`, pictures on the CPU reader.
- Concurrency: `"parallel": 4` with 32K context, or 8 with 8-16K; `--batch-mtp` only helps with exactly 2 users.
- Measurement switches: `--stats`, `--deterministic`, `--window-hashes FILE`, `--spec-follow FILE`, `STRATA_VERIFY_NODES=1` (graph node listing), `STRATA_DECODE_TIMING=1`.
- Switches added by the series, to return to the original behaviour per part: `STRATA_GFX906_GEMM=1` (own FP16 GEMM instead of W8A8) or `=0` (rocBLAS), `STRATA_GFX906_QSA_TILE=0`, `STRATA_GFX906_BF16_VIA_F16=0`, `STRATA_GFX906_I8_Q4K=0`, `STRATA_GFX906_I8_IQDOWN=0`, `STRATA_PREFILL_CPU_SHARE=0`, `STRATA_GFX906_SHARE_FIXED=auto`, `STRATA_GFX906_IQ4XS_MC=0`, `STRATA_SM90_PERF=0`. Decode changes are bitwise and need no switch.
- `.strata` packs (Compact, Balanced) run on `strata-q4-lite`, which has none of the gfx906 work: the GGUF path on the main engine is about 2x faster on this card.
- DFlash2 drafting works when called directly but the server drops it unless the drafter sits where it expects; MTP is the better drafter on gfx906 anyway.

## llama.cpp

- Build HIP for `gfx906` in the ROCm image; the Vulkan build works with Mesa RADV out of the box.
- Patches in `engines/llama.cpp/patches`: rows-per-wavefront MMVQ for MoE experts (one token and the multi-token MUL_MAT_ID that MTP verification uses). Qwen4 IQ2-class GGUFs: decode +9-16 %, chat with MTP 71.7-76.4 tok/s on the Radeon VII. `GGML_HIP_MMVQ_RPW=0` disables it.
- HIP vs Vulkan: with all experts in VRAM Vulkan is 6-17 % faster without MTP; with MTP the patched HIP build is fastest; with `--n-cpu-moe` HIP is ~1.7x Vulkan in decode and ~2.2x in prefill. Prefill: Vulkan leads on dense Q4_K/Q2_K and the gated-delta-net recurrence; HIP MMQ leads on the experts. Use `-ub 2048` for long prompts.
- `--n-cpu-moe 16` is the most that fits for Qwen4 UD-Q4_K_XL in 16 GB.

## DeepSeek V4.1 Flash (strata-dsv41)

- Strata removed its DeepSeek engine upstream (commit `e5806740a`). The repository recovers it from `efa9d6dbe` and builds it for gfx906 with a small patch (`engines/strata-dsv41`).
- Mix-128G (225 GB: experts IQ1/IQ2, dense Q4-Q6, Engram table) needs ~160 GB of RAM; copy the model to local disk first (a network or virtiofs filesystem with slow random reads drops decode to 0.3 tok/s).
- DeepSeek-V4.1-Flash-1214 on a Radeon VII: decode 17.2 tok/s with ROCm flags or 17.46 with patch 0008 in separate batches on one forced text and 15.0-16.1 on ordinary questions through the server, with patches 0003-0009; 0008 sets `HSA_USERPTR_FOR_PAGED_MEM=0 HSA_USE_SVM=0`, which stop the driver from evicting the GPU queues (set them yourself with an older build, or it stalls now and then) (12.3 without the patches; CPU-bound: GPU patches and overdrive do not change it), prompt 130 / 257 tok/s at 4K / 30K with the int8 prompt sets (96 / 178 without). llama.cpp with `--cpu-moe`: 6.4 tok/s decode.

- Project Maya (v1.2.35) also runs DeepSeek V4.1 on gfx906 without patches. Set `DS4_STREAM_WIN=1 DS4_LAND=1 DS4_STREAM_ZC=1 DS4_IQ1S_ROWS=1 MAYA_DS4_EXPERT_MMQ=1` (off by default on AMD), plus `DS4_DRAFT_VRAM=32` with DSpark (about 5 % less time per token): roughly 18-21 instead of 12-13 tok/s in short benchmarks with Maya-XS and DSpark, 16.5 against 12.8 for `strata-dsv41` on the same Mix-128G file. In the separate experimental Maya-XS live series, only 11 of 28 A1 and 4 of 9 B1 sessions passed live checks at ≥20 tok/s. See the repository's `docs/report-maya-gfx906.md`.

## vLLM

Community forks exist (`vllm-gfx906-mobydick` and others; the original `nlzy/vllm-gfx906` is archived). They need a matched ROCm, Triton fork and, for TP=2, AMD's DKMS driver. Not covered by this repository's measurements.
