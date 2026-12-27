---
title: "DeepSeek-V4.1-Flash-1214 (Mix-128G) on gfx906: Radeon VII baseline and int8 prompt sets"
date: "2026-12-21"
lang: en
---

> [DeepSeek progress through 27 Dec](img/milestones-deepseek-decode.svg) · [Strata stability tests](report-dsv41-cpu-lane.md) · [Maya agent and coding results](report-maya-gfx906.md#live-tools-and-resumed-generation). The Mix-128G measurements here use a different protocol from Maya-XS with live tools.

# Setup

- Radeon VII (gfx906, 16 GB HBM2, PCIe 3.0 x16), the test VM: 15 Broadwell cores / 30 threads (AVX2), 157 GiB RAM.
- Model: DeepSeek-V4.1-Flash-1214 Mix-128G (IQ1_S / IQ1_M experts, 225 GB on disk including the 110.6 GB Engram table), in `<MODELS_DIR>`.
- Engine: `strata-dsv41` from Strata's last tree with the DeepSeek sources (`efa9d6dbe`).
  - The worktree is `<BUILD_DIR>/dsv41-src`.
  - Patch dsv41-0001 (phase 0): the experimental gfx906 build.
  - Patch dsv41-0002 (this round): int8 prompt sets.
- Reference: RTX 3090, strata-dsv41 0.1.59 CUDA, `ist-das-2.25bpw` pack. Decode 13.5 tok/s; prompt 271 / 592 tok/s at 4K / 32K. That is another quantization and checkpoint.

# Baseline on the Radeon VII (`--experts 6`, `--dspark none`, `--cpu-threads 15`)

| Engine | Decode (28-token prompt) | Prompt 4K | Prompt 30K |
|---|---|---|---|
| strata-dsv41 (phase-0 build) | 11.45 tok/s, 256 tokens (`--experts 5`: 13.28); 10.5-12.1 over 4 later runs | 95.7 / 93.2 / 88.1 | 167.8 / 162.2 |
| llama.cpp HIP + the gfx906-stack RPW patches (`build-hip-p`), `-ngl 99 --cpu-moe -c 32768 -t 15` | 6.4 (c2 6.34) | 146.4 | - |
| ditto, `--n-cpu-moe 37` (VRAM 15.8 GB) | 6.89 | - | - |
| Radeon Pro VII, strata-dsv41 phase 0 (for reference) | 13.1 (`--experts 5`: 15.0) | 89.2 | 158.5 |

- **strata-dsv41 decode varies 10-12 tok/s from run to run:** the greedy text also changes between runs, since the CPU lane's expert-cache moves depend on timing.
- **`--cpu-threads` 10, 15 and 28 give the same decode (9.6 tok/s over 128 tokens).**
- **What perf shows during decode:**
  - all 16 lane threads at 100 %;
  - 48 % of the samples in `dot_iq1_s_q8_K` (ggml's single-token IQ1_S dot; the engine's own multi-token rows serve 2+ tokens only);
  - about 15 % in clock polling and the pool's spin.
- **Per token:** GPU layers 6.3 ms, CPU lane 51.6 ms (110 of the token's routed experts on the CPU), head wait 74 ms.
- The CPU lane, not the GPU, sets the decode speed. It reads about 12 GB/s of its 64 GB/s RAM bandwidth, and the thread count does not move it. That points at the lane's per-layer fork/join and its IQ1_S dot rather than at bandwidth. Not resolved in this round.

# Where a 4K prompt goes

From `--verbose` and rocprofv3 (`-P 100:40:1`, the graph serialized).

**Prompt stream** of the 4384-token prompt:
- 12 277 expert copies streamed, 84 GB from RAM over PCIe at about 12.9 GB/s;
- the compute waited 13.3 s for reads, out of 46 s.

**GPU kernels**, as a share of 19.2 s of GPU time in the window:

| Share | Kernel |
|---:|---|
| 31.7 % + 8.8 % | `set_kernel<19>` (IQ1_S experts, gate/up and down): the prompt sets on F32 FMAs, the fallback for cards without tensor cores |
| 5.5 % + 2.9 % | `set_kernel<29>` (IQ1_M) |
| 12.6 % | `sparse_attn_packed_kernel<8>` |
| 9.2 % | `finish_kernel` |
| 9.1 % + 4.3 % | small rocBLAS FP16 tiles (dense projections and the large experts' FP16 GEMMs) |

# Patch dsv41-0002: the prompt sets on int8 (`STRATA_DS4_SET_I8=0` turns it off)

- `set_i8_kernel` keeps `set_kernel`'s tile: 64 rows x 64 outputs, a 32-value sub-block of K a step, 4 x 4 outputs a thread.
- The weights are dequantized as before (`deq8`) and requantized to int8 with one scale per (output, 32 values); the activations likewise per (row, 32 values).
- A step is 8 `v_dot4_i32_i8` an output where `set_kernel` does 32 FMAs.
- The IQ1 values are (8 g +- 1) times a scale, so their int8 form is almost exact. The loss is the activations' int8, as in llama.cpp's MMQ.

| | Base | dsv41-0002 |
|---|---:|---:|
| 4384-token prompt (2 runs) | 93.2 / 88.1 tok/s | 128.6 / 128.0 tok/s (+42 %) |
| 30192-token prompt | 162.2 tok/s | 221.3 tok/s (+36 %) |
| `--score`, 8191 tokens of English text in windows of 4096: perplexity | 9.806 | 9.750 |
| ditto, top-1 | 51.61 % | 51.68 % |
| ditto, run time | 131 s | 92 s |
| Decode, 256 tokens (2 runs each, interleaved) | 12.05 / 10.54 | 10.29 / 9.99 |

**Decode:** the int8 kernels are not on the decode path (a 28-token prompt runs in windows of 16, and decode in windows of 1). The decode runs vary as much within each build as between the builds.

**Logits vs the base build** (`tools/quant_quality.py compare` on the `--score` rows):

| Pair | Top-1 agreement | Mean KL | KL p99 | Perplexity |
|---|---:|---:|---:|---|
| base run 1 vs base run 2 (dsv41-0002 binary with `STRATA_DS4_SET_I8=0`): the noise floor | 91.15 % | 0.0287 | 0.20 | 9.806 / 9.743 |
| base run 1 vs dsv41-0002 | 90.45 % | 0.0322 | 0.26 | 9.806 / 9.750 |
| base run 2 vs dsv41-0002 | 90.68 % | 0.0308 | 0.23 | 9.743 / 9.750 |

- The F32 path is not deterministic either: the run-to-run KL is 0.029.
- The int8 sets stay at that noise floor, and the perplexity does not move.
- Short answers stay coherent: same prompt as phase 0, 96 tokens, decoded with the pack's vocabulary.

**Prompt rate against the RTX 3090:** 4K 128 tok/s (0.47x of 271); 30K 221 tok/s (0.37x of 592 at 32K).

# Not done in this round (priority moved to Qwen4 decode)

- **CPU lane:** the decode bottleneck. Per-layer fork/join and single-token IQ1_S dot; hugepages and thread placement were not measured.
- **Prompt CPU share:** the prompt path still streams 84 GB per 4K prompt over PCIe 3.0. A share of the few-token experts on the CPU, as patch 0019 does for the main engine, is the next lever.
- **MMVQ multi-row / wave64 decode kernels:** the GPU is 6.3 ms of an ~80 ms token.
- **QSA-like tiling of `sparse_attn_packed_kernel`.**
- **llama.cpp prompt at 30K.**
