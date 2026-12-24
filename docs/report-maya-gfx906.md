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

The first three stream experts from RAM over PCIe during draft windows and keep them in VRAM; the fourth turns on Maya's own AVX2 rows for 1-bit experts, which the same default switches off on AMD. The two effects have not been separated yet. Maya's changelog says the path was measured on one NVIDIA card only; no fault on discrete AMD cards is described there. Answers were read and are coherent; greedy text matches the default path for 66-162 tokens and then diverges.

# Prompts

Prompts are far from the published figures. `MAYA_DS4_EXPERT_MMQ=1` (Maya's int8 expert path, off by default) gave 118 / 216 tok/s at 2K / 8K in an indicative run, and with `DS4_PLACE_UNIFORM=1` 124 / 225. Their effect on quality and on decode speed is not measured yet.

# Not verified

- Perplexity of the int8 prompt path; the separate effect of the path and of the CPU rows.
- A comparison with `strata-dsv41` on the same model file (queued).
