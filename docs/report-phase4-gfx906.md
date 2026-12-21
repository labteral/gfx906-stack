---
title: "gfx906 phase 4: short prompts (CPU share), long-prompt quality, Radeon VII vs Radeon Pro VII"
date: "2026-12-21"
lang: en
---

# Summary

- **New patches 0019 and 0020:** the CPU share during prefill, on by default on gfx906 as on the CUDA cards and RDNA3/4. Strata calls it "prompt CPU share": the idle decode pool computes the experts that few prompt tokens route to, instead of streaming them over PCIe. On Flash-Next Q2_0 under the single-RTX-3060 protocol it lifts the prompt rate from 150 to 228 tok/s at 512 tokens (Radeon VII). 0020 fixes the share's fraction at 0.65 so the output repeats from run to run. Switch: `STRATA_PREFILL_CPU_SHARE=0`.
- **Long-prompt quality of 0015 / 0017 / 0018 / 0019:** a 20-question long-document probe through the server shows no measurable difference. All configurations answer 20/20, and the KL against the released image is within the image's own run-to-run KL.
- **Correction to phases 2-3:** the commit messages of 0017 and 0018 say that prompts below ~512 tokens keep their bits. They do not.
  - With the new formats allowed, short prompts take the int8 kernels' few-rows route (the grouped decode kernels), so the bits change.
  - That route is also 2.2-2.6x faster on a 62-token prompt.
  - Teacher-forced argmax agreement against the image on the 62-token prompt: 237/259 (UD-IQ4_XS) and 239/257 (IQ2_S), the range of `--kv int8`.
  - The deterministic window hashes of patches 0001-0016 still equal the image's on both cards.
- **Radeon VII:** the card was swapped (gfx906:sramecc+:xnack-, no HBM ECC, 250 W cap, sclk up to 1801 MHz, mclk 1000 MHz). With the same binaries it is 8-30 % faster than the Radeon Pro VII depending on the path, and it is bitwise identical where the paths do not depend on VRAM size or timing.
- **Out of my scope from now on:** the dense prefill GEMM and decode fusion belong to separate work streams (docs/report-prefill-gemm.md, docs/report-decode-fusion.md). My own rocBLAS check: the default solution is already the best of the 59 that `rocblas_gemm_ex_get_solutions` lists for every real shape (10.1-10.6 TFLOPS).

# Short prompts on Flash-Next Q2_0

`STRATA_PREFILL_TIMING=1`, bench mode, 511-token prompt, Radeon Pro VII, before 0019:

| Part | ms | Share |
|---|---:|---:|
| waiting for expert copies (8905 experts by DMA, ~1.38 MB each, ~11 GB/s over PCIe 3.0) | 1107 | 37.7 % |
| int8 expert GEMMs (gate/up) | 520 | 17.7 % |
| GDN layers | 461 | 15.7 % |
| hc read (down + silu) | 175 | 6.0 % |
| total | 2934 | |

Only 30 % of the 24 576 expert slots are resident, and a 512-token chunk touches most experts. The RTX 3060's PCIe 4.0 link halves that wait.

The CPU share existed but was armed only for CUDA, gfx11 and gfx12. With it (auto: the measured balance gives the CPU about 65 % of the non-resident experts):

| Prompt (bench mode, Pro VII) | Off | Share auto | Experts on the CPU |
|---|---:|---:|---|
| Flash-Next Q2_0, 512 | 170 | 236 | 5125 (wait for copies 1107 -> 338 ms) |
| Flash-Next Q2_0, 1K | 254 | 334 | 5861 |
| Flash-Next Q2_0, 2K | 438 | 470 | 6080 |
| Flash-Next Q2_0, 4K | 489 | 492 | (above the 3072-token limit) |
| Qwen4 UD-IQ4_XS, 512 | 437 | 551 | 1918 |
| Qwen4 UD-IQ4_XS, 1K | 625 | 718 | 2009 |
| Qwen4 UD-IQ4_XS, 2K | 830 | 900 | |

IQ2_S: every expert is resident, so the share does not apply.

**Parity:** teacher-forced argmax agreement over 64 tokens after the prompt, share on vs off:
- Flash-Next: 59/67 (512 tokens) and 61/65 (1K);
- UD-IQ4_XS: 47/66 and 59/66.

The prompts are near-tied synthetic code; on the same prompts `--kv int8` moves UD-IQ4_XS as much. Strata measured a mean KL of about 0.004 for this share on CUDA.

**Reproducibility:** in `auto` the share's balance is learned from timings, so which experts the CPU takes can change between runs. The greedy text of a UD-IQ4_XS bench run changed between three runs on the Radeon VII (`53010621`, `12dd37b7`, `65b69a97`), while acceptance varied 2.78-3.21 tokens per round. A fixed fraction (`STRATA_PREFILL_CPU_SHARE=0.65`) or `STRATA_PREFILL_CPU_SHARE=0` gives repeatable output. Strata's CUDA default has the same property.

Share-fraction sweep on the Radeon VII (Flash-Next Q2_0, 511 tokens, bench mode, one lock acquisition for the batch):

| Share | Prompt tok/s | Wait for copies | Int8 expert GEMMs | Experts on the CPU |
|---|---:|---:|---:|---:|
| off | 176 | 1204 ms | 474 ms | 0 |
| auto (measured, settled at 0.66) | 252 | 386 ms | 361 ms | 5172 |
| fixed 0.65 | 260 | 270 ms | 349 ms | 5797 |
| fixed 0.85 | 188 | 15 ms | 301 ms | 7587 (the CPU becomes the long pole) |

**Patch 0020** makes the gfx906 default a fixed 0.65 instead of the measured balance, so short prompts repeat their output. On the Radeon VII, two runs per case:

| Case | Fixed run 1 | Fixed run 2 | Auto |
|---|---:|---:|---:|
| Flash-Next Q2_0, 512 tokens | 260.5 | 261.9 | 253.4 |
| Flash-Next Q2_0, 1K tokens | 352.8 | 354.3 | 367.0 |
| Qwen4 UD-IQ4_XS, 512 tokens | 585.0 | 597.7 | 588.2 |
| Qwen4 UD-IQ4_XS, 1K tokens | 803.2 | 795.7 | 794.9 |

- Both fixed runs give the same text in every case.
- The UD-IQ4_XS decode bench also repeats (113.0 / 113.1 / 113.4 tok/s, one text, 3.43 tokens per round).
- Switches: `STRATA_GFX906_SHARE_FIXED=auto` restores the measured balance; a number sets another fraction.

# Long-prompt quality (0015, 0017, 0018, 0019)

**Probe** (`bench/longqa.py`, `longqa_cmp.py`):
- Each prompt is a unique nonce, then real English text (Strata's `docs/*.md`) cut to about 8.4K or 17.1K tokens, with 10 facts inserted at fixed depths ("The serial number of unit <name> is <5 digits>.").
- Then one question about one fact: 10 questions per length, 20 requests.
- Server with the 3060-protocol settings (INT8 KV, prefill auto, MTP `--spec 4`), temperature 0, thinking off, `logprobs` with top 20.
- Measured: exact match of the 5 digits, the mean log-probability of the answer tokens, and the KL(ref || x) of the first answer-digit position over the union of the two top-20 lists.
- Configurations, on the Radeon VII:
  - the released image, twice: the run-to-run noise floor, since the server's decode is not deterministic;
  - the build with 0001-0019;
  - the same build with the four switches off.

| Model | Configuration | Accuracy | Mean answer log-prob | KL vs image run 1 (mean / max) | KL vs image run 2 (mean / max) |
|---|---|---:|---:|---|---|
| UD-IQ4_XS | image, run 2 | 20/20 | -0.002 | 0.0016 / 0.024 | - |
| UD-IQ4_XS | 0001-0019 | 20/20 | -0.001 | 0.0017 / 0.013 | 0.0006 / 0.004 |
| UD-IQ4_XS | 0001-0019, switches off | 20/20 | -0.002 | 0.0016 / 0.018 | 0.0005 / 0.005 |
| IQ2_S | image, run 2 | 20/20 | -0.181 | 0.72 / 5.0 | - |
| IQ2_S | 0001-0019 | 20/20 | -0.181 | 0.30 / 1.4 | 0.68 / 8.5 |
| IQ2_S | 0001-0019, switches off | 20/20 | -0.245 | 0.90 / 6.4 | 0.37 / 2.1 |

The build's deviation from the image is the image's deviation from itself. Time for the 20 UD-IQ4_XS requests: 363 s (image) vs 253 s (build).

**Earlier version of the probe:** it asked for "the five digits only" with 12 tokens (Pro VII run, 2026-12-18). IQ2_S answered in a sentence that the 12 tokens cut, so that run's accuracy (7-9/20) measured truncation, not retrieval. Its KL was on the token "The".

# Radeon VII vs Radeon Pro VII

The same VM, CPU, RAM and binaries. Pro VII: 190 W board, sclk up to 1700 MHz, HBM2 ECC. Radeon VII: 250 W cap, sclk up to 1801 MHz, no ECC, PCIe 3.0 x16 (8 GT/s) on both.

## Decode, bench mode (62-token prompt, 256 tokens, MTP `--spec 4`, medians of 3)

The text (and so the acceptance) depends on the build and the card, so the table gives the GPU time per round as well.

| Model | Build | Pro VII tok/s (tokens/round) | Radeon VII tok/s (tokens/round) | Pro VII round wait | Radeon VII round wait |
|---|---|---|---|---|---|
| UD-IQ4_XS | image | 77.8 (2.85) | 80.95 (2.85) | 23.15 ms | 22.01 ms |
| UD-IQ4_XS | 0001-0015 (Pro VII) / 0001-0020 (R VII) | 94.9 (2.85) | 113.1 (3.43) | 17.55 ms | 16.95 ms |
| IQ2_S | image | 108.8 (3.13) | 113.3 (3.13) | 27.4 ms per round | 27.6 ms |
| IQ2_S | 0001-0015 / 0001-0020 | 132.6 (3.13) | 133.0 (2.88) | 23.6 ms | 21.7 ms |

- At equal acceptance the Radeon VII is about 4-5 % faster in decode: the round times above, sclk 1801 vs 1700 MHz.
- The build's gain over the image is the same on both cards: -24 % GPU wait per round for UD-IQ4_XS, -22 % round time for IQ2_S.
- Mean power during the runs: 44-63 W on both, with sclk at its maximum (1700 vs 1801 MHz) and junction temperature 55-66 °C on the Radeon VII.

## `--serve`, 6 chat prompts x 512 tokens (sorted tok/s)

| Model | Build | Pro VII | Radeon VII |
|---|---|---|---|
| UD-IQ4_XS | image | 74.3 80.9 91.4 94.6 97.3 102.3 | 75.8 92.3 92.8 97.6 104.8 106.5 |
| UD-IQ4_XS | build | 89.2 104.9 113.6 116.4 117.6 122.4 (0001-0011) | 92.9 110.4 113.9 121.8 126.2 129.0 (0001-0019) |
| IQ2_S | image | 75.6 99.1 105.2 105.8 106.2 106.5 | 79.7 104.4 110.9 111.1 112.1 112.2 |
| IQ2_S | build | 89.3 116.8 123.6 124.9 125.0 125.1 (0001-0011) | 101.7 132.7 140.4 141.6 142.0 142.6 (0001-0019) |

## Flash-Next Q2_0, single-RTX-3060 protocol (prompt / decode tok/s at 512 / 4K / 32K)

| | Prompt | Decode |
|---|---|---|
| Pro VII, image | 148 / 431 / 459 | 38.7 / 37.9 / 35.4 |
| Pro VII, 0001-0016 | 150 / 491 / 528 | 58.6 / 57.4 / 52.4 |
| Radeon VII, image | 154 / 497 / 533 | 49.4 / 51.5 / 43.5 |
| Radeon VII, 0001-0019 | 228 / 568 / 617 | 60.4 / 58.7 / 51.0 |
| Radeon VII, 0001-0020 | 224 / 565 / 616 | 56.0 / 58.9 / 53.0 |
| 1x RTX 3060 12 GB (community, 0.1.41) | 418 / 882 / 981 | 44.6 / 42.9 / 41.8 |

- The Radeon VII image row is much faster in decode than the Pro VII image row (49-52 vs 38-44). Part of that is the card. Part is that the Pro VII image runs of 2026-12-17 shared the CPU with another agent's builds; that was not controlled then.
- With the build, the Radeon VII beats the RTX 3060 by 22-37 % in decode. In prompt processing it reaches 0.55x / 0.64x / 0.63x of the 3060 at 512 / 4K / 32K (0.36 / 0.56 / 0.54x before this phase on the Pro VII).

## Window hashes (`--deterministic --spec-follow --adapt-every 0`)

| Check | Pro VII | Radeon VII |
|---|---|---|
| UD-IQ4_XS, image | `ba3c82ef` | `ba3c82ef` |
| UD-IQ4_XS, 0001-0015 | `ba3c82ef` | `ba3c82ef` (0001-0015 on the R VII) |
| UD-IQ4_XS, 0001-0018 / 0001-0019 | - | `b15bb384` (0017's short-prompt route; see the correction above) |
| IQ2_S, image / 0001-0016 / 0001-0017 | `8afa218b` | `8afa218b` |
| IQ2_S, 0001-0018 | - | `8d028ea4`; `8afa218b` with `STRATA_GFX906_I8_IQDOWN=0` |
| Flash-Next Q2_0, 0001-0007 / 0001-0019 | `af85fa0d` | `af85fa0d` |

The two cards give the same bits where the expert cache holds the same experts. UD-IQ4_XS's cache gets 6077 slots on the Radeon VII; the image's hash still matched there.

# Not verified

- Quality of the short-prompt route of 0017/0018 beyond the teacher-forced agreement.
- Flash-Next with 0017/0018: its formats were already on the int8 kernels.
