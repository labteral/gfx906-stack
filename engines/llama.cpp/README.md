# engines/llama.cpp - llama.cpp on gfx906

Patch series on top of the llama.cpp commit pinned in `UPSTREAM` (ggml-org/llama.cpp),
one patch per change, each with `test-backend-ops` green and an interleaved A/B
(`bench/ab.sh`, >= 3 rounds).  Results and analysis: `docs/report-llamacpp.md`.

| patch | what | effect (Radeon Pro VII, Qwen4-35B-A3B) |
|---|---|---|
| `0001` | HIP/GCN: `mul_mat_vec_q_rpw`, several rows per wavefront for small-K matrix-vector products (MoE experts, IQ types; `GGML_HIP_MMVQ_RPW=0` disables) | tg128 +9 to +16 % on IQ2_S/IQ2_XXS/IQ1_M (all experts in VRAM); test-backend-ops 6643/6643 |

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
| `bench_qwen4.sh` | baseline: llama-bench pp512/tg128 and a 512-token llama-server chat (plain and MTP) per model and backend |
| `chat512.py` | the chat client (greedy, `ignore_eos`, server timings) |
| `ab.sh` | interleaved A/B of builds/env settings with llama-bench, median and range |
| `profile_decode.sh` | rocprofv3 kernel trace of the decode (llama-bench tg) + `kernel_bw.py` |
| `kernel_bw.py` | time per token per kernel family and effective bandwidth of the weight-reading kernels |
| `gguf_bytes.py` | bytes read per decoded token by tensor type and role (experts scaled by used/total) |

All GPU runs take the GPU lock and then the CPU lock (`bench/bin/gpu-run`,
`/tmp/gfx906-cpu.lock`); model paths are relative to `MODELS`, builds under `WORK`.
