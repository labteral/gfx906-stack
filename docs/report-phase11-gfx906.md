---
title: "Phase 11: Qwen4 prompt speed on gfx906 (patches 0052-0054)"
date: "2026-12-24"
lang: en
---

# Summary

Radeon VII, stock clocks, Qwen4-35B-A3B GSQ-RCO IQ2_S (all experts in VRAM), server mode, medians of three interleaved rounds, tokens per second:

| Engine | 4K prompt | 16K prompt |
|---|---:|---:|
| Patches 0001-0050 | 1710 | 1848 |
| + 0052, 0053 | 1882 | 2010 |
| + 0054 | **2168** | **2336** |
| Change | +27 % | +26 % |
| Published RTX 3060 12 GB, same suite | 2357 | 2466 |

The gap to the RTX 3060 shrinks from 28 % and 25 % to 8 % and 5 %. Patch 0051 changes decode only; the last step was built from scratch with it.

# Where the time went

A profile showed the GPU busy 96-98 % of the time, so only faster kernels help. The large dense products already ran at 27-37 TOPS; preparing their operands and the expert kernels did not.

- **0052:** the engine dequantized and quantized every dense weight again for every product. The int8 form now stays in VRAM (1659 MiB, only while 900 MiB stay free), and activations go to int8 in one pass. Bitwise.
- **0053:** one small product of the shared expert ran as a rocBLAS GEMM at 0.6-1.0 ms a layer; it is now a dot-product kernel.
- **0054:** each expert of a launch is decoded once to int8 with one scale per row, instead of again for every 128-entry tile. Expert stage at 16K: 3027 -> 1789 ms.

# Output

- 0052 gives identical logits and hashes on four prompts.
- 0053 and 0054 are not bitwise. Teacher-forced against the engine before the three patches, mean KL (top-1 agreement):

| Prompt | 0052-0054 | Control: FP16 dense products | Control: Q4_0 KV cache |
|---|---:|---:|---:|
| 16 383 tokens | 0.023 (225/237) | 0.026 (224/237) | 0.033 (231/237) |
| 4499 tokens | 0.17 (213/236) | 0.18 (219/236) | 0.39 (209/236) |
| 3653 tokens | 0.0002 (399/399) | 0.0002 (399/399) | 0.0001 (399/399) |
| 1620 tokens | 0.0043 (399/399) | 0.0011 (399/399) | 0.0020 (399/399) |

- On the 1620-token prompt the value comes from one position, the first token after the prompt (KL 1.73; controls 0.45 and 0.78), with the same top token.
- Decode hashes are unchanged.
- **First token of an answer.** The prompt set above has only four first tokens, so 20 questions on long documents were added: 20 of 20 answers right and the same first token in all 20, with the patches and with every control. Mean KL of that token: 0.89 and 0.17 in two runs with the patches, 1.27 for a repetition of the engine before them and 0.74 for FP16 products. Two runs of the same engine already differ this much, so the test shows no loss but cannot resolve a small one.

# Switches

`STRATA_GFX906_PREP=0`, `STRATA_GFX906_W8_CACHE_MIB=0` (keeps no weights; about half of the gain of 0052 stays), `STRATA_GFX906_GATE_DOT=0`, `STRATA_GFX906_EXPERT_W8=0`.

# Not verified

- UD-IQ4_XS and other quantizations with experts on the CPU: the kept weights do not fit there, so 0052 will gain less. Being measured.
- Pictures, several conversations, Radeon Pro VII, MI50 and MI60.

Raw figures: `docs/data/qwen4-iq2s-prompts-2026-12-24.tsv`.
