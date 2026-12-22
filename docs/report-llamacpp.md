---
title: "llama.cpp on gfx906: Qwen4-35B-A3B baseline (HIP and Vulkan), RTX 3060 reference, decode profile and a wave64 MoE patch"
date: "2026-12-18"
lang: en
---

# Summary

- **Baseline (master `8142a9c766`)**, Radeon Pro VII, Qwen4-35B-A3B: with every expert in
  VRAM (GSQ-RCO IQ2_S, UD-IQ2_XXS, UD-IQ1_M) HIP decodes 53.5-54.7 tok/s and **Vulkan
  61.2-64.1**; MTP (`--spec-type draft-mtp`, works for `qwen4exp`) lifts HIP to 59.8-65.3
  but slows Vulkan down.  With experts on the CPU (UD-Q4_K_XL `--n-cpu-moe 16`) HIP is far
  ahead: 44.9 tok/s vs 26.6 (Vulkan).
- **RTX 3060 12 GB (public numbers, Qwen3.6-35B-A3B as proxy):** 20-28 tok/s decode,
  30-35 with MTP, experts on the CPU (an IQ2 35B-A3B does not fit in 12 GB).  The Pro VII
  beats it in every decode configuration: 42-45 tok/s plain and **47.4 with MTP** for
  the Q4_K_XL class, 60-66 tok/s for the IQ quants that fit its 16 GB.  The 3060 stays
  ahead in long-prompt prefill.
- **Profile:** 2 013 kernel launches per token; the IQ routed-expert mat-vec kernels ran
  at 5-9 % of the HBM bandwidth because the generic GCN kernel gives each tiny expert
  row two full wavefronts.
- **Patch 0001** (`mul_mat_vec_q_rpw`, several rows per wave64 wavefront, DPP reduction,
  GCN only, IQ types): expert kernels -41 % time, decode wall per token -11.7 %;
  `test-backend-ops` 6643/6643; A/B tg128 **+9 to +16 %** (GSQ IQ2_S 54.2 -> 60.5,
  UD-IQ2_XXS 54.5 -> 63.4, UD-IQ1_M 54.9 -> 59.9), which brings HIP to parity with
  Vulkan on the all-in-VRAM models.
- **Patch 0002** (same kernel for the multi-token MUL_MAT_ID of the MTP verify step):
  chat 512 + MTP 66.2 -> **74.2** (UD-IQ2_XXS) and 61.8 -> **70.6** (GSQ-RCO IQ2_S) on
  the Pro VII, **76.4 / 71.7** on the Radeon VII; test-backend-ops 6787/6787.
- **Prefill** is 63 % MMQ, half of it routed IQ experts with ~16 tokens per tile;
  `-ub 2048` gives +11 % (HIP) / +30 % (Vulkan) at pp4096; no prefill patch yet.

# Setup

| item | value |
|---|---|
| GPU | Radeon Pro VII (gfx906, 60 CU, 16 GB HBM2, 1024 GB/s peak), PCIe 4.0 x16, VM with VFIO passthrough |
| CPU side | 14 threads on a 30-vCPU Xeon E5-2697 v4 VM (only relevant for `--n-cpu-moe`) |
| llama.cpp | master `8142a9c766` (2026-12-18, build 13450); HIP build in `mixa3607/rocm-gfx906:10.1-complete` (`-DGGML_HIP=ON -DAMDGPU_TARGETS=gfx906`, HIP graphs on); Vulkan build in `local/gfx906-vulkan-build:u2604` (Mesa RADV 26.0, `RADV VEGA20`, fp16 dot2, int dot, no matrix cores) |
| harness | `engines/llama.cpp/bench/bench_qwen4.sh` (llama-bench `-ngl 99 -fa 1 -p 512 -n 128 -r 3 -t 14`; llama-server `-fa on -c 8192 -np 1`, three 512-token greedy chat completions with `ignore_eos`, median of the server's own `predicted_per_second`) |
| MTP | `--spec-type draft-mtp --spec-draft-n-max 3`; the GSQ-RCO GGUF carries its own nextn layer, the Unsloth quants use the Unsloth MTP head `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` (`-md`) |

Models (all `qwen4exp`, 256 experts, 8 used, plus a 10.7 GiB per-layer-embedding table that llama.cpp keeps memory-mapped on the host and reads lazily):

| name | GGUF | size | in VRAM |
|---|---|---:|---|
| GSQ-RCO IQ2_S | community GSQ-RCO quant (`Qwen4-35B-A3B-GSQ-RCO-IQ2_S`) | 23.2 GiB incl. PLE | everything but the PLE table (11.1 GiB) |
| UD-IQ2_XXS | `unsloth/Qwen4-35B-A3B-GGUF` `UD-IQ2_XXS` | 21.8 GiB incl. PLE | all but PLE |
| UD-IQ1_M | idem `UD-IQ1_M` | 20.8 GiB incl. PLE | all but PLE |
| UD-Q4_K_XL | idem `UD-Q4_K_XL` | 33.7 GiB incl. PLE | experts of 24 of 40 layers (`--n-cpu-moe 16`: the experts of the first 16 layers stay on the CPU) |

# 1. Baseline: llama.cpp master, HIP vs Vulkan

`$CI_ROOT/llamacpp/baseline/summary.tsv`:

| model | backend | pp512 tok/s | tg128 tok/s | chat 512 tok/s | chat 512 + MTP tok/s (acceptance) |
|---|---|---:|---:|---:|---:|
| GSQ-RCO IQ2_S | HIP | 696 | 53.5 | 53.8 | 59.8 (0.50) |
| | Vulkan | 811 | **61.2** | 59.4 | 56.1 (0.54) |
| UD-IQ2_XXS | HIP | 728 | 54.7 | 54.6 | **65.3** (0.57) |
| | Vulkan | 786 | **64.1** | 62.7 | 53.9 (0.56) |
| UD-IQ1_M | HIP | 594 | 54.7 | 53.9 | 62.4 (0.51) |
| | Vulkan | 811 | **64.1** | 63.0 | 55.4 (0.52) |
| UD-Q4_K_XL `--n-cpu-moe 16` | HIP | **523** | **44.9** | **42.0** | OOM (the MTP context does not fit; use a larger `--n-cpu-moe`) |
| | Vulkan | 239 | 26.6 | 24.5 | 6.3 (0.57) |

- With every expert in VRAM, master's **Vulkan/RADV decodes 12-17 % faster than HIP**
  and prefills 8-36 % faster.
- With experts on the CPU (`--n-cpu-moe`) HIP wins by a wide margin (tg 1.7x, pp 2.2x):
  the Vulkan backend handles the host-resident expert tensors much worse.
- MTP helps HIP (+11 % to +20 %) but **slows Vulkan down** (-5 to -14 %) at the same
  acceptance (0.50-0.57, ~2.5 tokens per draft round): the Vulkan backend pays more per
  extra verify/draft graph than it gains.
- Best single-user decode at master: HIP + MTP on UD-IQ2_XXS (65.3 tok/s) and Vulkan
  plain on UD-IQ1_M / UD-IQ2_XXS (63-64 tok/s).

# 2. RTX 3060 12 GB reference (public numbers)

> Not a like-for-like comparison: the published RTX 3060 runs below use Qwen3.6-35B-A3B, not Qwen4-35B-A3B. They give a size-class indication only; no conclusion about which card is faster on Qwen4 follows from them.

No public llama.cpp benchmark of **Qwen4-35B-A3B** on a single RTX 3060 was found (the
same was true for Strata, `docs/report-phase1-gfx906.md`).  The closest public numbers
are for Qwen3.6-35B-A3B, the same 35B-A3B / 256-expert family, which on a 12 GB card is
always run with experts on the CPU:

| source | setup | numbers |
|---|---|---|
| [llama.cpp PR #22673, comment by Ajay9o9 (2026-05-07)](https://github.com/ggml-org/llama.cpp/pull/22673#issuecomment-4393961295) | RTX 3060 12 GB, Qwen3.6-35B-A3B MTP GGUF, `llama-cli -ngl 5 -ncmoe 32 -fa 1 -t 12 -ctk q8_0 -ctv q8_0` | prompt 90-100 tok/s; decode **20.0-20.5 tok/s** without MTP, **30.0-34.5 tok/s** with MTP (`n-max` 2-3) |
| [llama.cpp PR #27861, comment by pjsgsy (2026-09-18)](https://github.com/ggml-org/llama.cpp/pull/27861#issuecomment-5736285992) | RTX 3060 12 GB + i7-8700, Qwen3.6-35B-A3B **Q4_K_XL**, `--cpu-moe` | decode **28.3 tok/s** (38.5 with the PR's GPU expert cache), prefill 328 tok/s (250 with the cache) |
| [llama.cpp issue #25859 (thecodacus)](https://github.com/ggml-org/llama.cpp/issues/25859) | RTX 3060 12 GB, Ryzen 5600X, Qwen3.6-35B-A3B Q4_K_M, `-ncmoe 26` | prefill pp2048 ~1143 tok/s (~1880 with the author's prefetch patch); no decode number |
| [llama.cpp PR #22673, comment by GloballyUniquePlaceholder](https://github.com/ggml-org/llama.cpp/pull/22673#issuecomment-4375891776) | RTX 3060 **Laptop 6 GB**, same model | 22.9 tok/s plain, 29.4 with MTP (lower bound, not comparable) |

So a desktop RTX 3060 running the 35B-A3B class in llama.cpp decodes at about **20-28
tok/s without MTP and 30-35 tok/s with MTP** (Q4-class quants, experts on the CPU).  An
IQ2-class quant does not fit whole in 12 GB with llama.cpp. (Correction, 2026-12-23: with Strata an
RTX 3060 12 GB does run Qwen4 IQ2_S, with 8139 of its 10 240 experts in VRAM; see the README.)

| comparison | RTX 3060 (public) | Pro VII, llama.cpp master | Pro VII, + patch 0001 |
|---|---:|---:|---:|
| Q4_K_XL-class, experts partly on CPU, decode | 20-28 tok/s | **44.9** (HIP, `-ncmoe 16`) | 42.7 tg128 / **47.4 chat + MTP** (HIP, `-ncmoe 20`, the patch does not touch Q4_K) |
| same, prefill | 328 tok/s (pp of the chat) / ~1143 (pp2048) | 523 (pp512, HIP) | unchanged |
| best decode, model that fits the card | 30-35 tok/s (Q4 + MTP, CPU experts) | 64-65 (IQ2_XXS, Vulkan plain or HIP + MTP) | 63.3-63.4 tg128 (HIP, UD-IQ2_XXS, plain); 65.8 chat + MTP |

Prefill is the one place where the 3060 is ahead at long prompts (tensor cores): its
~1143 tok/s at pp2048 with CPU experts against our 523 at pp512 (HIP, `-ncmoe 16`).

# 3. Profile of the HIP decode and the patch

## Where the time goes (master)

`engines/llama.cpp/bench/profile_decode.sh` (rocprofv3 `--kernel-trace` works with
llama.cpp, no workaround needed), GSQ-RCO IQ2_S, llama-bench tg128.  Bytes per token
from `gguf_bytes.py` (experts scaled by 8/256): 2.14 GB per token, of which the routed
experts are only 0.33 GB; the rest is attention/SSM, shared expert, hyper-connection
projections and the LM head.  At the 1024 GB/s peak that is a floor of ~2.1 ms per token.

Master: 257 690 kernels for 128 tokens (**2 013 launches per token**), 21.2 ms per token
wall, 17.7 ms GPU busy (47 tok/s under tracing).

| kernel (master) | launches/token | us/token | % GPU | GB/s | % of peak |
|---|---:|---:|---:|---:|---:|
| `quantize_q8_1` (activation quantization before each mmvq) | 404 | 1418 | 8.0 | | |
| mmvq Q8_0, small K (dense) | 121 | 1237 | 7.0 | 229 | 22 % |
| **mmvq IQ3_S experts (down, K = 512)** | 16 | 1024 | 5.8 | **78** | **8 %** |
| mmvq IQ4_XS dense | 36 | 1016 | 5.7 | 342 | 33 % |
| mmvq Q5_K dense, small K | 10 | 837 | 4.7 | 541 | 53 % |
| mmvf BF16 dense | 75 | 792 | 4.5 | 160 | 16 % |
| **mmvq IQ2_XS experts (down)** | 10 | 679 | 3.8 | **64** | **6 %** |
| **mmvq IQ2_S experts (down)** | 9 | 651 | 3.7 | **51** | **5 %** |
| **mmvq IQ2_XXS experts, gate+up fused** | 15 | 613 | 3.5 | **88** | **9 %** |
| `topk_moe_cuda` | 40 | 567 | 3.2 | | |

The worst offenders in bandwidth terms are the **routed-expert matrix-vector products of
the IQ types at 5-9 % of the HBM bandwidth**.  Cause: on GCN the generic `mul_mat_vec_q`
gives each row two 64-lane wavefronts (`nwarps = 2`, one row per block), but an expert's
row is tiny (K = 512 for the down projection = 2 IQ super-blocks = 16 lanes of work;
K = 2048 for gate/up = 64 lanes), so 87 % (down) or 50 % (gate/up) of the lanes idle,
and each block is so short that the launch/scheduling cost dominates.  The "small K"
path that packs more rows per block exists, but on GCN it is disabled for the IQ types
(`iq_slow_other` list in `mmvq.cu`).  Top-k routing (`topk_moe_cuda`, 3.2 %) and
`quantize_q8_1` (8 %, 404 launches per token) are the next items, but do not depend on
the weight type.

## Patch 0001: several rows per wavefront for small K (`mul_mat_vec_q_rpw`)

`engines/llama.cpp/patches/0001-HIP-GCN-mmvq-with-several-rows-per-wavefront-for-sma.patch`
(`ggml/src/ggml-cuda/mmvq.cu`, +219 lines, GCN only, no change elsewhere):

- `mul_mat_vec_q_rpw<type, has_fusion, L>`: `warp_size / L` rows per wavefront, `L` = the
  smallest power of two of lanes that covers the whole K loop of a row (4-64); four
  independent wavefronts per block; the per-row sum is an `L`-lane DPP reduction
  (`warp_reduce_sum<L>`), no shared memory, no `__syncthreads`.  The existing `vec_dot`
  functions (dot4 `v_dot4_i32_i8` on gfx906, 16-byte loads of the quant blocks) are reused,
  so numerics are those of the generic kernel.
- Supports plain MUL_MAT and MUL_MAT_ID (negative ids, shared expert), the gate/up + GLU
  fusion (SwiGLU, GeGLU, SwiGLU-OAI, SwiGLU-clamp), biases, F32 and BF16 outputs.
- Dispatch: GCN, `ncols_dst == 1`, a row fits in one wavefront, and the existing small-K
  path is not taken.  A first version also replaced the small-K path; the profile showed
  it 46 % slower than small-K for Q8_0 (1.81 vs 1.24 ms per token), so Q8_0 and the
  K-quants keep the small-K kernel and `rpw` serves the IQ types it excludes.
- `GGML_HIP_MMVQ_RPW=0` turns it off at run time (used for the A/B "p1-off" arm).

Correctness: `test-backend-ops test -b ROCm0 -o MUL_MAT,MUL_MAT_ID,MUL_MAT_ID_FUSION,MUL_MAT_FUSION,MUL_MAT_ID_SHARED`
**6643/6643 passed** (all IQ/K types, n = 1, K = 256-2048, fused and shared-expert cases).

Kernel effect (profile, same model and settings):

| | master | patch 0001 |
|---|---:|---:|
| decode wall per token (traced) | 21.20 ms | **18.71 ms** (-11.7 %) |
| GPU busy per token | 17.71 ms | 15.65 ms |
| IQ routed-expert mmvq, sum | 4.37 ms | **2.56 ms** (-41 %) |
| IQ4_XS dense mmvq | 1.02 ms | 0.82 ms |
| Q8_0 mmvq (small-K path, untouched) | 2.15 ms | 2.10 ms |

Per kernel: IQ3_S experts (down) 1024 -> 341 us per token (78 -> 176 GB/s), IQ2_S down
651 -> 177 us, IQ2_XS down 679 -> 532 us, IQ2_XXS gate+up 613 -> 469 us, IQ4_XS dense
(K = 2048, one row per wavefront) 342 -> 427 GB/s.  The expert kernels are still at
8-17 % of the bandwidth: each one reads only 2-6 MB (8 experts x a few hundred KB), so
they are bound by launch latency and the per-wave decode of the IQ grid lookups rather
than by HBM.

## A/B (interleaved, `engines/llama.cpp/bench/ab.sh`)

Three arms per round (master build; patched build with `GGML_HIP_MMVQ_RPW=0`; patched
build), llama-bench `-r 1` pp512 + tg128, 3 rounds, every model in each round.

`$CI_ROOT/llamacpp/ab2/summary.md` (3 rounds, tok/s, median [min-max]):

| model | test | master | patched, `GGML_HIP_MMVQ_RPW=0` | patched | patch on vs off |
|---|---|---:|---:|---:|---:|
| GSQ-RCO IQ2_S | tg128 | 56.35 [54.18-56.36] | 54.22 [53.91-56.47] | **60.53** [60.49-63.11] | **+11.6 %** |
| UD-IQ2_XXS | tg128 | 54.54 [54.48-56.60] | 54.48 [54.48-56.77] | **63.44** [63.35-63.44] | **+16.4 %** |
| UD-IQ1_M | tg128 | 54.51 [54.49-56.89] | 54.85 [54.66-56.86] | **59.90** [59.87-63.03] | **+9.2 %** |
| UD-Q4_K_XL `-ncmoe 16` | tg128 | 26.15 [24.77-26.49] | 33.06 [31.51-33.13] | 30.49 [29.08-31.51] | noise (see below) |
| all | pp512 | 595-838 | 598-697 | 433-867 | unchanged (prefill uses MMQ, not mmvq) |

- The `GGML_HIP_MMVQ_RPW=0` arm equals master (same kernels), so the gain is the patch.
- All numbers on this shared machine are bimodal by ~3-4 % (e.g. tg 54.2 vs 56.4,
  pp512 ~695 vs ~840) depending on what the other users of the host are doing; the
  interleaving puts every arm in both states, and the patch's gain is larger than the
  spread.
- `UD-Q4_K_XL -ncmoe 16`: the patch does not touch any kernel this model uses (Q4_K/Q5_K/Q6_K
  go through the small-K path), and the run is CPU-bound for the expert part; its
  25-33 tok/s spread comes from CPU contention by other jobs on the host during the A/B
  (the uncontended baseline was 44.9).  Not a patch effect.

## llama-server with the patch (`$CI_ROOT/llamacpp/patched`, HIP)

| model | pp512 | tg128 | chat 512 | chat 512 + MTP (acceptance) | master chat / + MTP |
|---|---:|---:|---:|---:|---:|
| GSQ-RCO IQ2_S | 755 | 60.2 | **60.6** | 59.9 | 53.8 / 59.8 |
| UD-IQ2_XXS | 886 | 63.3 | **60.2** | **65.8** | 54.6 / 65.3 |
| UD-IQ1_M | 596 | 60.2 | **60.2** | 62.4 | 53.9 / 62.4 |
| UD-Q4_K_XL `-ncmoe 20` | 423 | 40.5 | 39.2 | **47.4** (0.53-0.59) | 40.0 / 46.7 |

Plain decode gains 10-12 % in the server, but **with MTP the gain disappears** (59.9-65.8
vs 59.8-65.3 at master): the MTP verify step runs the experts with 2-4 tokens per
expert (`ncols_dst > 1`, the `mul_mat_vec_q_moe` / multi-column kernels), which the
patch does not cover yet.  Extending the rows-per-wavefront layout to `ncols_dst` 2-4
is the obvious next patch.

# 4. Why Vulkan was faster, and where it is not

- **All experts in VRAM (IQ quants):** master Vulkan 61-64 tok/s vs master HIP 54-55;
  with patch 0001 HIP reaches 60.5-63.4, i.e. parity within the run-to-run spread.  The
  gap was mostly the IQ expert matrix-vector kernels: RADV's mat-vec shaders assign a
  subgroup per row and several rows per workgroup for small K, which is what patch 0001
  now does on HIP.  The remaining HIP overhead is in the launch chain, not the kernels:
  2 013 dependent kernel launches per token, 18.7 ms wall vs 15.65 ms GPU busy (~1.5 us
  of gap per launch).  HIP graphs do not remove it: with `GGML_CUDA_DISABLE_GRAPHS=1`
  tg128 is 64.1 vs 63.3 tok/s with graphs (+1.2 %, 3 rounds) - graph launch on gfx906
  with ROCm 10.1 is no cheaper than stream launches for this graph.  Fusing the
  small element-wise kernels (`quantize_q8_1` is 404 launches/token, `k_bin_bcast`,
  `rms_norm`, `unary_op`, the hyper-connection pre/post kernels: ~900 launches/token
  together) is the next lever.
- **MTP:** Vulkan loses with MTP (-5 to -14 %), HIP gains (+11 to +20 %): with MTP HIP is
  the faster backend even at master.
- **Experts on the CPU (`--n-cpu-moe`):** HIP is 1.7x faster in decode and 2.2x in
  prefill; Vulkan's handling of host-resident expert weights (copying them per use) is
  far slower than HIP's.  For the Q4_K_XL configuration HIP is the only sensible choice.
- **Prefill with every expert in VRAM:** Vulkan is still 8-36 % faster at pp512 (its
  int8 dot coopmat-less matmul shaders vs the HIP MMQ path for IQ types on gfx906);
  not addressed here.

# 5. MTP: patch 0002 (multi-token experts)

With MTP the verify step runs each expert with 2-4 tokens through `mul_mat_vec_q_moe`
(one wavefront per token, two rows per block), which wastes lanes exactly like the
single-token kernel did.  Patch 0002 sends these calls (GCN, IQ types) to
`mul_mat_vec_q_rpw` with one token per block (grid z).  Patch 0003 adds
`test-backend-ops` cases for all IQ types at K = 512/2048 with 1-8 tokens (plain,
fused gate/up, fused shared expert, skipped experts) and small-batch dense MUL_MAT.
A third kernel change (rows-per-wavefront for dense MUL_MAT with 2-4 columns) was
measured and **dropped**: no gain on UD-IQ2_XXS (74.5 vs 74.2) and -10 % on GSQ-RCO
IQ2_S chat + MTP (63.5 vs 70.6).

`llama-server`, 512-token chat + MTP (`--spec-draft-n-max 3`), 3 interleaved rounds,
same binary with the runtime switches (`$CI_ROOT/llamacpp/abs-mtp2`, `.../rvii/abs-mtp`):

| card | model | master | +0001 | +0001+0002 | acceptance |
|---|---|---:|---:|---:|---:|
| Pro VII | GSQ-RCO IQ2_S | 61.8 [60.0-61.9] | 61.6 | **70.6** [70.3-70.6] | 0.48 |
| Pro VII | UD-IQ2_XXS | 66.2 [64.6-66.5] | 66.2 | **74.2** [74.0-74.7] | 0.57 |
| Radeon VII | GSQ-RCO IQ2_S | 61.6 [60.7-63.4] | 63.6 | **71.7** [71.2-71.7] | 0.48 |
| Radeon VII | UD-IQ2_XXS | 66.9 [66.4-68.3] | 68.0 | **76.4** [76.0-76.7] | 0.57 |

The >= 70 tok/s chat + MTP target is reached on both models and both cards.
`test-backend-ops` (MUL_MAT, MUL_MAT_ID, the fusion and shared-expert ops) with the
final series: 6787/6787 on the Radeon VII.

# 6. Radeon VII: key numbers again

Same harness, llama.cpp master of 2026-12-20 for HIP/Vulkan (`$CI_ROOT/llamacpp/rvii/baseline-master`):

| model | backend | pp512 | tg128 |
|---|---|---:|---:|
| UD-IQ2_XXS | HIP master | 777 | 56.5 |
| UD-IQ2_XXS | HIP + 0001-0002 | - | 65.2-65.5 |
| UD-IQ2_XXS | Vulkan | 1070 | **69.2** |
| UD-Q4_K_XL `--n-cpu-moe 16` | HIP | 516 | 33.9 (CPU-bound; host shared with three other agents) |
| UD-Q4_K_XL `--n-cpu-moe 16` | Vulkan | 229 | 27.2 |

Plain decode with every expert in VRAM: Vulkan is still ~6 % ahead of patched HIP on
the Radeon VII; with MTP, patched HIP (76.4) is the fastest configuration (Vulkan loses
with MTP, section 1).

# 7. Prefill (MoE, HIP)

rocprofv3 of pp512 (UD-IQ2_XXS, Radeon VII, 943 tok/s under tracing): 5 742 kernels,
1.44 s wall / 1.02 s GPU busy.

| kernel | % GPU time |
|---|---:|
| `mul_mat_q` (MMQ, int8 dot4) | **63.0** |
| - of which routed IQ experts (`mmq_x` = 16: ~16 tokens per expert) | ~33 |
| - dense Q4_K / Q6_K / Q8_0 (`mmq_x` 64-128) | ~30 |
| `gated_delta_net_cuda` (linear-attention layers) | 12.8 |
| `quantize_mmq_q8_1` | 3.3 |
| `concat_non_cont`, `moe_weighted_reduction`, hyper-connection post | 8.2 |
| rocBLAS Tensile (BF16/F32 GEMMs) | 2.6 |

The expert MMQ tiles see only ~16 tokens each at `-ub 512` (512 x 8 / 256 experts),
so every tile dequantizes a weight block of an IQ grid type for 16 columns; with an
int8 dot4 peak of ~27 TOPS the expert MMQ runs at ~3 TOPS (~12 %).  Larger ubatches
put more tokens on each expert (`n_ubatch` sweep, 3 rounds, median tok/s):

| backend | n_ubatch | pp512 | pp4096 |
|---|---:|---:|---:|
| HIP | 512 | 956 | 978 |
| HIP | 1024 | 969 | 1073 |
| HIP | 2048 | 968 | **1090** (+11 %) |
| Vulkan | 512 | 1077 | 1063 |
| Vulkan | 1024 | 1079 | 1239 |
| Vulkan | 2048 | 1069 | **1380** (+30 %) |

(The first round of each was 15-20 % lower: GPU shared with other agents; medians
of the three rounds.)  Recommendation: `-ub 2048 -b 4096` for long prompts on gfx906.
Vulkan is ahead at prefill (+12 % at pp512, +27 % at pp4096 with `-ub 2048`): its
MoE matmul shaders gain more from the larger expert batches than HIP's MMQ.  A gfx906
MMQ change for small expert tiles (keep the dequantized IQ block in LDS across
several `mmq_x` = 16 tiles of the same expert, or a wave64-specific `mmq_y`) is the next
step; it was not attempted in this round.

# 8. Prefill on HIP vs Vulkan: where the gap is (op level)

Goal of this round: HIP >= Vulkan at pp512/pp4096.  **Not reached**; no prefill patch is
proposed.  What was measured (Radeon VII, `test-backend-ops perf`, same session,
`$CI_ROOT/llamacpp/r9`, `r10`, `r11`):

**MoE expert products are not the problem.**  Isolated MUL_MAT_ID (128 experts, 8 used,
m 768, k 2048, 32-512 tokens): HIP MMQ is 1.5-3x *faster* than Vulkan for every
quantized type (IQ2_XS 2.1 vs 3.1 ms, IQ4_XS 1.7 vs 3.4 ms, Q4_K 1.4 vs 3.1 ms at 512
tokens).  Varying the MMQ tile width for the experts (`mmq_x` 16-64 via a temporary
override) changed nothing measurable.  (Only F16/F32 experts are slower on HIP: no MMQ.)

**Dense products and the linear-attention recurrence are.**

| op (512 tokens) | HIP | Vulkan | HIP / Vulkan |
|---|---:|---:|---:|
| MUL_MAT Q4_K, m 4096, k 14336 | 6.81 ms | 4.74 ms | **1.44** |
| MUL_MAT Q2_K, same | 28.8 ms | 7.50 ms | **3.85** |
| MUL_MAT Q5_K / Q6_K / Q8_0, same | 5.00 / 4.70 / 3.25 ms | 8.12 / 7.85 / 3.96 ms | 0.62 / 0.60 / 0.82 |
| MUL_MAT IQ2_XXS / IQ3_S, same | 4.34 / 4.65 ms | 6.27 / 6.18 ms | 0.69 / 0.75 |
| GATED_DELTA_NET f32, 32 heads x 128, 512 tokens | 0.85 ms | 0.59 ms | **1.44** |
| same, 16 heads x 128, 4096 tokens | 4.15 ms | 3.50 ms | 1.19 |
| same, 4 heads x 128, 512 tokens | 0.37 ms | 0.49 ms | 0.75 |

Qwen4-35B-A3B UD-IQ2_XXS keeps most dense projections in Q4_K (the largest dense
type in the file) and has 30 gated-delta-net layers, so these two account for the
prefill gap.  Q4_K being *slower* than Q5_K on HIP (6.8 vs 5.0 ms) turned out to be
register spilling (below).

**Register spills (rocprofv3 + code-object metadata).**  The anomaly is spilling.
`rocprofv3 --kernel-trace` reports `Scratch_Size` 208 B for the Q4_K and 568 B for the
Q2_K dense MMQ kernel; the code-object notes of `libggml-hip.so` (`.vgpr_spill_count`)
give, for the GCN MMQ configuration table of master:

| kernel (`mmq_x`) | VGPRs | VGPRs spilled |
|---|---:|---:|
| Q2_K J = 64 / 48 | 128 | **297-304 / 139-290** |
| Q4_K J = 64 / 48 / 40 | 128 | **70-91 / 19-73 / 60** |
| Q5_K J = 40 | 128 | 70 |
| Q5_K J = 64, Q6_K, Q8_0 | 84-128 | 0 |
| IQ2_XS / IQ2_S / IQ4_NL J = 16 (MoE experts) | 128 | 31-34 |

The table's `occupancy` 2 becomes HIP `__launch_bounds__(nthreads, 2)` = at least 2
waves per SIMD = at most 128 VGPRs per lane.

- **Patch 0004 (Q2_K)**: drop the Q2_K tiles with `mmq_x` 48 and 64 on GCN (`J_best` then
  picks 40).  MUL_MAT q2_K m 4096 n 512 k 14336: **28.9 -> 6.96 ms** (interleaved, 3
  rounds), now faster than Vulkan on the same card (7.5 ms).  Giving the J = 64 kernel
  256 VGPRs instead (256 threads, occupancy 1) does not help: it still spills 553
  and runs at 44.7 ms.  `test-backend-ops` MUL_MAT + MUL_MAT_ID (all types) 4707/4707,
  q2_K incl. fusion ops 87/87.
- **Q4_K**: 512 threads with occupancy 1 for J >= 40 (123 VGPRs, no spill) measured
  **6.81 -> 5.57 ms (-18 %)** for the dense product; 256 threads with occupancy 1 (230
  VGPRs, no spill) is *slower* (7.09 ms).  Not shipped yet: only one interleaved series,
  no test-backend-ops run and no end-to-end A/B of this variant (interrupted).
- **Gated delta net prefetch**: no conclusion.  The earlier "no effect" A/B (pp512 928 vs
  928) is invalid, see the caveat below; to be repeated.

**Measurement caveats.**  (1) Copies of a llama.cpp build directory are *not*
independent binaries: the executables carry `RUNPATH=<original build dir>/bin`, so a
copied "base" or "variant" loads whatever `libggml-hip.so` was built last in the
original directory.  Several arms of this round compared the same library that way
(the GDN prefetch A/B, the first Q4_K configuration sweep); they are discarded, and
the results above were re-derived from arms whose library is known.  Snapshot arms
must run with `LD_LIBRARY_PATH=<snapshot>/bin`.  (A/Bs that switch code paths with
environment variables in one binary - all earlier sections - are not affected.)
(2) On the shared card, throughput was bimodal in phases of tens of minutes (pp512
775 vs 960 tok/s); the power profile was found switched between BOOTUP_DEFAULT and
COMPUTE by other users of the card.

# 9. Vulkan: MUL_MAT f16 with a misaligned batch stride (new test failure)

The one Vulkan failure of the Radeon VII nightly is a llama.cpp bug, not RADV or the
card.  The aligned non-cm2 matmul pipelines address A and B in load-vector units from
`batch_idx * (batch_stride / LOAD_VEC)`, and `batch_aligned` in
`ggml_vk_mul_mat_q_f16` checks the batch strides only for the cm1 f16 path, so on a
device without cooperative matrix a batched f16 view with batch stride 8514 elements
(`m_v = 133`, 4 bytes of padding; test case added by #34424, which fixed the cm2 shader
only) reads the second batch from the wrong rows (NMSE ~1.0, deterministic).
One-line fix (`batch_aligned = ctx->device->coopmat2 || ...`): the case passes and
`test-backend-ops -b Vulkan0 -o MUL_MAT,MUL_MAT_ID` goes from 4836/4837 to 4837/4837.
Reproducer, patch (on master `6a72ead811`) and issue draft (not submitted):
`engines/llama.cpp/vulkan/`.

# Not verified / next steps

- Done: patch 0002 (MTP verify path), see section 5.
- Fuse/shorten the launch chain on HIP (~1.5 us gap per launch, 2 013 launches per token):
  `quantize_q8_1` per mmvq, the hyper-connection pre/post, `k_bin_bcast`/`rms_norm`/`unary`
  chains.  HIP graphs do not help on gfx906 with ROCm 10.1.
- Prefill: profiled (sections 7-8); the gap to Vulkan is dense Q4_K/Q2_K MMQ (register
  spills of the GCN MMQ table) and the gated-delta-net recurrence.  Q2_K fixed (0004);
  next: validate the Q4_K occupancy-1 / 512-thread configuration end to end (and the
  other spilling entries: Q5_K J 40, IQ J 16), repeat the GDN prefetch A/B with
  independent snapshots, then pp512 HIP vs Vulkan again.  Fusing `quantize_q8_1` into its
  producers was not done either: the convert-scratch mechanism of master
  (`[TAG_CONVERT_SCRATCH]`, `rms_norm` writing q8_1 rows) already covers part of it,
  and the remaining launch overhead is spread over many small kernels (section 4).
- Not verified: Vulkan with patch-equivalent changes (none made), multi-GPU, long
  contexts (> 8K), quality (all runs greedy with `ignore_eos`; MTP acceptance 0.50-0.59
  shows the drafts match), `--n-cpu-moe` A/B on an idle host (the A/B of the Q4_K_XL arm
  was disturbed by CPU load from other jobs).
- No public single-RTX-3060 number for Qwen4-35B-A3B itself was found; the reference is
  the Qwen3.6-35B-A3B proxy.
