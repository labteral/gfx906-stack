# engines/llama.cpp - llama.cpp on gfx906

Patch series on top of the llama.cpp commit pinned in `UPSTREAM` (ggml-org/llama.cpp),
one patch per change, each with `test-backend-ops` green and an interleaved A/B
(`bench/ab.sh`, >= 3 rounds).  Results and analysis: `docs/report-llamacpp.md`.

| patch | what | effect (Radeon Pro VII, Qwen4-35B-A3B) |
|---|---|---|
| `0001` | HIP/GCN: `mul_mat_vec_q_rpw`, several rows per wavefront for small-K matrix-vector products (MoE experts, IQ types; `GGML_HIP_MMVQ_RPW=0` disables) | tg128 +9 to +16 % on IQ2_S/IQ2_XXS/IQ1_M (all experts in VRAM); test-backend-ops 6643/6643 |
| `0002` | HIP/GCN: the same kernel for multi-token MUL_MAT_ID (2-8 tokens: MTP verify, small batches; `GGML_HIP_MMVQ_RPW_MOE=0` disables) | chat 512 + MTP +12-14 %: UD-IQ2_XXS 66.2 -> 74.2, GSQ-RCO IQ2_S 61.8 -> 70.6 tok/s (Pro VII) |
| `0003` | tests: IQ MUL_MAT_ID at K 512/2048 with 1-8 tokens (plain, fused gate/up, fused shared expert), small-batch dense MUL_MAT | test cases only |
| `0004` | HIP/GCN MMQ: no Q2_K tiles wider than 40 columns (J 48/64 spill ~300 VGPRs) | dense Q2_K MUL_MAT 28.9 -> 6.96 ms (Radeon VII, m 4096 n 512 k 14336); test-backend-ops MUL_MAT/MUL_MAT_ID 4707/4707 |

Upstream PR description drafts (not submitted): `PR-*.md`.  `vulkan/`: reproducer, fix
and issue draft for a Vulkan MUL_MAT failure on devices without cooperative matrix (not
submitted).

## Build

```bash
LLAMA_REF=$(awk 'NF && $1 !~ /^#/ {print $1; exit}' engines/llama.cpp/UPSTREAM) \
LLAMA_PATCHES=$PWD/engines/llama.cpp/patches ci/build_llama.sh hip    # -> $WORK/build-hip-p/bin
```

`ci/build_llama.sh` applies the patches with `git am` in a separate worktree
(`$WORK/llama.cpp-p`) and builds into `build-hip-p` / `build-vulkan-p`, next to the
unpatched `build-hip` / `build-vulkan` (CPU lock, nice 19, -j8, CPUs 16-29).

## Bench tools (`bench/`)

| file | what |
|---|---|
| `ab_server.sh` | interleaved A/B with llama-server and the 512-token chat (e.g. with MTP) |
| `bench_qwen4.sh` | baseline: llama-bench pp512/tg128 and a 512-token llama-server chat (plain and MTP) per model and backend |
| `chat512.py` | the chat client (greedy, `ignore_eos`, server timings) |
| `ab.sh` | interleaved A/B of builds/env settings with llama-bench, median and range |
| `profile_decode.sh` | rocprofv3 kernel trace of the decode (llama-bench tg) + `kernel_bw.py` |
| `kernel_bw.py` | time per token per kernel family and effective bandwidth of the weight-reading kernels |
| `gguf_bytes.py` | bytes read per decoded token by tensor type and role (experts scaled by used/total) |

All GPU runs take the GPU lock and then the CPU lock (`bench/bin/gpu-run`,
`/tmp/gfx906-cpu.lock`); model paths are relative to `MODELS`, builds under `WORK`.
