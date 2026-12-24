---
title: "Project Maya on a Radeon VII: DeepSeek-V4.1-Flash-1214 with the DSpark drafter"
date: "2026-12-24"
lang: en
---

# Summary

[Project Maya](https://github.com/mw00/project-maya) v1.2.35 builds for gfx906 without a patch, and its DeepSeek engine passes the parity tests that run on AMD (one is skipped there). With the Maya-XS model and its DSpark drafter it decodes at about 13 tok/s as shipped and 17-21 tok/s with its one-GPU decode path, which is on by default only for NVIDIA cards.

Radeon VII, stock clocks, Xeon E5-2697 v4 (15 cores, AVX2), 157 GB DDR4-2400 in 4 channels, PCIe 3.0. `maya.sh --bench` with `--max-context 131072 --tp 1 --threads on --dspark on`, the settings of the published RTX 5070 run ([pull request 1812](https://github.com/mw00/project-maya/pull/1812)):

| Run | Decode, median (range) | Prompt 2K | Prompt 8K | Drafts accepted |
|---|---:|---:|---:|---:|
| As shipped, 1 | 12.8 (11.8-13.6) | 87 | 146 | 85 % |
| As shipped, 2 | 13.1 (12.0-13.3) | 86 | 144 | 85 % |
| One-GPU path, 1 | 20.5 (13.8-20.6) | 88 | 147 | 84 % |
| One-GPU path, 2 | 17.4 (16.7-21.6) | 85 | 144 | 86 % |
| Published: RTX 5070 12 GB, EPYC 7302, DDR4-2666 in 4 channels, PCIe 4.0 | 32.0 (26.9-37.2) | 459 | 1094 | 87 % |

Same model files, settings and benchmark. The hosts differ, and the published run used v1.2.21.

# The one-GPU path

```sh
DS4_STREAM_WIN=1 DS4_LAND=1 DS4_STREAM_ZC=1 DS4_IQ1S_ROWS=1
```

The first three stream experts from RAM over PCIe during draft windows and keep them in VRAM; the fourth turns on Maya's own AVX2 rows for 1-bit experts, which the same default switches off on AMD. Maya's changelog says the path was measured on one NVIDIA card only; no fault on discrete AMD cards is described there. Answers were read and are coherent.

Effect of each switch: Maya-XS, Maya's benchmark session, three starts of three 256-token answers each, medians of the nine answers, host quiet:

| Setting | Decode, tok/s, median (range) |
|---|---:|
| No drafter | 14.4 (5.5-16.7) |
| DSpark, as shipped | 12.2 (7.2-14.9) |
| DSpark + `DS4_IQ1S_ROWS=1` only | 16.6 (15.1-18.3) |
| DSpark + the three path switches only | 17.5 (14.1-19.3) |
| DSpark + all four | 18.2 (15.9-20.3) |
| DSpark + all four + `MAYA_DS4_EXPERT_MMQ=1` | 19.9 (16.0-21.1); second batch 18.6 (12.6-21.6) |

As shipped, the drafter makes this card slower than no drafter. Speeds vary a lot between starts, for a reason not found; `HSA_USERPTR_FOR_PAGED_MEM=0 HSA_USE_SVM=0`, which stops the stalls of `strata-dsv41`, does not help here (17.1, range 10.2-21.9).

# Prompts

`MAYA_DS4_EXPERT_MMQ=1`, Maya's int8 expert path, is off by default. It reads 2K / 8K prompts at 118 / 208 tok/s instead of 88 / 145 (medians of nine). Perplexity over 8190 tokens is 9.445 with it and 9.474 without. `DS4_PLACE_UNIFORM=1` adds nothing (117 / 199) and lowers decode. The published RTX 5070 figures, 459 / 1094, remain far away: this card has no tensor cores and half the PCIe bandwidth.

# Against strata-dsv41 on the same file

Mix-128G quantization of the same checkpoint, no drafter, 16K context, Maya's benchmark session (a 2K prompt first, then three questions of 256 tokens, then prompts), three starts each:

| Tokens per second, median (range) | strata-dsv41, patches 0001-0008 | Maya, switches above |
|---|---:|---:|
| Decode | 12.8 (12.5-13.4) | **16.5** (16.2-17.4) |
| Prompt, 2K | 114 (102-126) | 119 (116-120) |
| Prompt, 8K | 210 (183-211) | 200 (192-215) |

Maya is about 29 % faster at decode in this session. `strata-dsv41` reaches 15.0-15.8 on the same questions when no long prompt came before: the prompt leaves its VRAM expert cache fitted to that prompt. Patch 0009, made after this comparison, brings that session to 15.6 tok/s, still below Maya.

# Not verified

- Other DeepSeek quantizations, more than one card, several conversations.
