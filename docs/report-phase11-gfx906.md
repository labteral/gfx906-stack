---
title: "Phase 11: Qwen4 prompt speed on gfx906 (patches 0052-0061)"
date: "2026-12-24"
lang: en
---

# Summary

**Model files (correction, 2026-12-25).** These runs used a community fine-tune of Qwen4-35B-A3B in the same architecture, quantization format and file size, not the official file. The effect of the patches (before against after) is measured on equal files and stands. The comparison with the RTX 3060 run, which used the official file, is therefore not strictly like for like; a repetition with the official file is queued.

Radeon VII, stock clocks, Qwen4-35B-A3B GSQ-RCO IQ2_S (all experts in VRAM), server mode, medians of three interleaved rounds, tokens per second:

| Engine | 4K prompt | 16K prompt |
|---|---:|---:|
| Patches 0001-0050 | 1710 | 1848 |
| + 0052, 0053 | 1882 | 2010 |
| + 0054 | 2168 | 2336 |
| + 0055-0058 (second batch) | 2329 | 2425 |
| + 0059-0061 (third batch) | **2576** | **2604** |
| Change | +51 % | +41 % |
| Published RTX 3060 12 GB, same suite | 2357 | 2466 |

Prompts were 28 % and 25 % slower than on the RTX 3060; they are now 9 % and 6 % faster. The hosts and engine versions differ (see the README).

UD-IQ4_XS, with part of the experts on the CPU, same protocol on a quiet host:

| Engine | 4K prompt | 16K prompt |
|---|---:|---:|
| Patches 0001-0050 | 1681 | 1719 |
| Patches 0001-0058 | 2094 | 2344 |
| Patches 0001-0061 | **2365** | **2522** |
| Change | +41 % | +47 % |

Final build from scratch (0001-0061), all prompt lengths, medians of three rounds:

| Prompt tokens | IQ2_S | UD-IQ4_XS |
|---:|---:|---:|
| 512 | 638 | 608 |
| 4096 | 2576 | 2365 |
| 16384 | 2604 | 2522 |
| 32768 | 2437 | 2390 |

A real document prompt of 125 035 tokens, with a 256K context, is read at 1871 tok/s (IQ2_S) and 1853 tok/s (UD-IQ4_XS); both models return 10 of 10 facts hidden in it and a coherent summary.

Patch 0051 changes decode only.

# Where the time went

A profile showed the GPU busy 96-98 % of the time, so only faster kernels help. The large dense products already ran at 27-37 TOPS; preparing their operands and the expert kernels did not.

- **0052:** the engine dequantized and quantized every dense weight again for every product. The int8 form now stays in VRAM (1659 MiB, only while 900 MiB stay free), and activations go to int8 in one pass. Bitwise.
- **0053:** one small product of the shared expert ran as a rocBLAS GEMM at 0.6-1.0 ms a layer; it is now a dot-product kernel.
- **0054:** each expert of a launch is decoded once to int8 with one scale per row, instead of again for every 128-entry tile. Expert stage at 16K: 3027 -> 1789 ms.

- **0055:** a faster int8 form of dense weights; IQ4_XS weights cost 49 -> 3 ms per chunk. It needs no VRAM, so it is what helps UD-IQ4_XS. Bitwise.
- **0056:** the union step of the sparse attention uses a bitmap: 179 -> 10 ms at 16K. Bitwise.
- **0057:** two blocks per workgroup in the experts' down product: +0.7 % at 16K, nothing at 4K. Bitwise.
- **0058:** the expert slots a prompt borrows are copied to free VRAM and restored from there: 157 -> 10 ms at 4K, 250 -> 104 ms at 16K. Only where VRAM is free: on IQ2_S it takes what is above 600 MiB. It saves more per MiB than the kept weights of 0052, so those are now kept only where 3 GiB more are free. Bitwise.

- **0059:** int8 rows are padded by 256 bytes. Rows of 512 to 8192 bytes end to end started on a few of the memory channels: the same product took 1.56 or 2.05 ms depending on where its weight lay. +3-4 % on both models. Bitwise.
- **0060:** takes back 0057, which is slower with padded rows. Bitwise.
- **0061:** a smaller staging ring borrows fewer expert slots: +0.3 to +2.5 %. Only when at least 60 % of the experts are in VRAM. Bitwise.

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
- 0055-0058 give the hashes of 0054 on the four prompts. On UD-IQ4_XS, a 16K prompt with all patches gives a mean KL of 0.029; the controls give 0.072 and 0.053.
- Decode hashes are unchanged. Decode with forced text on UD-IQ4_XS takes the same time as before the patches (2932 and 2932 ms for 240 tokens).
- **First token of an answer.** The prompt set above has only four first tokens, so 20 questions on long documents were added: 20 of 20 answers right and the same first token in all 20, with the patches and with every control. Mean KL of that token: 0.89 and 0.17 in two runs with the patches, 1.27 for a repetition of the engine before them and 0.74 for FP16 products. Two runs of the same engine already differ this much, so the test shows no loss but cannot resolve a small one.

# What the whole int8 prompt path costs

The comparisons above are against the engine just before these patches. This one uses a stricter reference, every prompt kernel in FP16, on IQ2_S: five free texts (essay, story, Spanish article, report, dialogue) with 379 forced tokens each.

| Compared with the reference | Mean KL | Top-1 changes |
|---|---:|---:|
| Control: same kernels as the reference, prompt cut elsewhere | 0.015 | 92 of 1893 |
| 0001-0063 without the int8 dense products | 0.021 | 107 of 1893 |
| 0001-0063, `STRATA_GFX906_EXPERT_W8=0` | 0.028 | 115 of 1893 |
| Patches 0001-0051 | 0.030 | 130 of 1893 |
| Patches 0001-0063 | 0.030 | 115 of 1893 |
| Control: Q4_0 KV cache instead of int8 | 0.031 | 111 of 1893 |

Patches 0052-0063 add nothing to the loss that was there before. The int8 path as a whole moves the answers as much as a Q4_0 KV cache does and about twice as much as cutting the prompt elsewhere; the int8 dense products, the default since patch 0032, are the largest part. `STRATA_GFX906_GEMM=1` uses FP16 products instead, at a lower prompt speed. 40 of 40 questions on 2700-token documents are answered correctly with 0001-0051 and with 0001-0063. Raw figures: `docs/data/qwen4-prompt-quality-2026-12-25.tsv`.

# Switches

`STRATA_GFX906_PREP=0`, `STRATA_GFX906_W8_CACHE_MIB=0` (keeps no weights; about half of the gain of 0052 stays), `STRATA_GFX906_GATE_DOT=0`, `STRATA_GFX906_EXPERT_W8=0`.

# Not verified

- Qwen3.8-Flash-Next with patches 0052-0061 on Strata v0.2.31. The program for that model was not built with them; check it before use.
- Pictures, several conversations, Radeon Pro VII, MI50 and MI60.

Raw figures: `docs/data/qwen4-iq2s-prompts-2026-12-24.tsv` `docs/data/qwen4-prompts-0058-2026-12-24.tsv` and `docs/data/qwen4-prompts-0061-2026-12-25.tsv`.
