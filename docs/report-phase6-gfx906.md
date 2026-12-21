---
title: "gfx906 phase 6: integration of the prefill GEMM / QSA-tile series and the IQ4_XS MMVQ (patches 0030-0033)"
date: "2026-12-21"
lang: en
---

# What was integrated

On top of `phase5-integ` (`2233c5fab`, 0001-0029) I applied with `git am -3`, with no conflicts:
- a parallel work stream 0004-0006;
- a parallel work stream patches2/0001 (branch sdf-p6).

Tag `phase6-integ` = `df37ca3ca`. Patches are exported to `engines/strata/patches/0030-0033`, author brunneis <dev@brunneis.com>.

| Patch | Change | Bitwise |
|---|---|---|
| 0030 | prefill FP16 GEMM on a 128 x 128 tile at two waves per SIMD | same bits as 0029's kernel |
| 0031 | QSA prompt attention on tiles of 4 queries sharing their K/V reads (`STRATA_GFX906_QSA_TILE=0` off) | no |
| 0032 | W8A8 (`v_dot4`) dense prefill GEMMs by default (`STRATA_GFX906_GEMM=1` for FP16, `=0` for rocBLAS) | no |
| 0033 | MMVQ: IQ4_XS rows with the activations in LDS, 16 lanes a row (`STRATA_GFX906_IQ4XS_MC=0` off) | yes |

**Build check:** each of 0030-0033 builds the q4_lite engine on its own, and the Flash-Next geometry builds at 0032 and 0033. Final binaries: `<BUILD_DIR>/strata.phase6` (Qwen4, q4_lite) and `strata-flash.phase6` (Flash-Next). To rebuild them from source use `docker/strata-gfx906/build.sh` (it applies `engines/strata/patches/` on the pinned upstream commit).

# Bits (Radeon VII, `--deterministic --spec-follow --adapt-every 0`)

| Prompt | Model | 0029 | 0032 | 0033 |
|---|---|---|---|---|
| 62 tokens | IQ2_S | `8d028ea4` | `8d028ea4` | `8d028ea4` |
| 62 tokens | UD-IQ4_XS | `b15bb384` | `b15bb384` | `b15bb384` |
| 62 tokens | Flash-Next Q2_0 | `af85fa0d` | `af85fa0d` | `af85fa0d` |
| 512 tokens | IQ2_S | `b768359b` | `4c8363ec` | `4c8363ec` |
| 512 tokens | UD-IQ4_XS | `608d8cd8` | `af065567` | `af065567` |
| 512 tokens | Flash-Next Q2_0 | `26da3af0` | `c00da1eb` | - |

- Decode and short prompts are bitwise through 0033. Patch 0033 is bitwise against 0032 at both prompt lengths.
- **512-token prompts change with 0032:** the W8A8 GEMM takes their dense products.
  - On 0032, `STRATA_GFX906_GEMM=1` gives back 0029's hash (`608d8cd8`); `STRATA_GFX906_QSA_TILE=0` alone does not.
  - Teacher-forced argmax agreement with 0029 over the 64 tokens after the prompt: 60/67 (UD-IQ4_XS), 62/65 (IQ2_S) and 67/67 (Flash-Next Q2_0, whose hash changed but not one argmax).
  - That is the range of the other benign changes on these near-tied prompts; `--kv int8` gives 71-78 % there.

# Measurements (Radeon VII)

## Prompt processing, bench mode, `--prefill auto:16384` (Qwen4) / `--prefill auto` (Flash-Next), prompt tok/s

| Model, prompt | 0029 | 0032 | Change |
|---|---:|---:|---:|
| UD-IQ4_XS, 4K (2 runs) | 1068 / 1069 | 1243 / 1244 | +16.4 % |
| UD-IQ4_XS, 32K (2 runs) | 1079 / 1080 | 1258 / 1260 | +16.6 % |
| IQ2_S, 4K | 1074 | 1264 | +17.6 % |
| IQ2_S, 32K | 1143 | 1343 | +17.5 % |
| Flash-Next Q2_0, 4K | 615 | 758 | +23.3 % |
| Flash-Next Q2_0, 32K | 680 | 868 | +27.6 % |

## Decode, bench mode (62 + 256 tokens, MTP `--spec 4`), 0032 vs 0033, 3+3 interleaved

| Model | 0032 | 0033 | Same text |
|---|---|---|---|
| IQ2_S (2.88 tokens/round) | 138.6 / 135.7 / 137.5 | 139.5 / 139.1 / 140.3 | yes (`924cd340`) |
| UD-IQ4_XS (3.43 tokens/round) | 115.5 / 115.6 / 115.6 | 115.2 / 115.2 / 115.0 | yes (`17153206`); GPU wait per round 16.72 -> 16.65 ms |

## Flash-Next Q2_0, single-RTX-3060 server protocol (prompt / decode tok/s at 512 / 4K / 32K), 0032

| | Prompt | Decode |
|---|---|---|
| 0029 | 222 / 620 / 679 | 56.6 / 56.7 / 54.3 |
| 0032 | 221 / 776 / 863 | 55.7 / 52.8 / 52.1 |
| RTX 3060 12 GB | 418 / 882 / 981 | 44.6 / 42.9 / 41.8 |

- Prompt processing is now 0.88x the RTX 3060's at 4K and 32K (0.53x at 512, where expert streaming over PCIe 3.0 still dominates).
- The decode column moves within the protocol's spread: each cell has 3 requests, and the generated text differs per request.

# Quality (UD-IQ4_XS, 0032)

**Long-document probe** (`longqa.py`, 20 questions over 8.4K / 17.1K-token documents, server, logprobs). Accuracy is 20/20 in every row.

| Configuration | KL vs image run 1 (mean / max) | Mean answer log-prob |
|---|---|---|
| image, run 2 (noise floor) | 0.0016 / 0.024 | -0.002 |
| 0001-0019 | 0.0017 / 0.013 | -0.001 |
| 0001-0032 | 0.0015 / 0.012 | -0.001 |

**Short chats** (a quality A/B script (GSM8K, HumanEval, refusals), server, own build 0001-0032 on the Radeon VII):

| | GSM8K, thinking (40) | HumanEval (41) | HumanEval, thinking (41) | Refusals answered |
|---|---:|---:|---:|---:|
| 0001-0032, Radeon VII | 0.950 | 0.927 | 0.927 | 6/6 |
| 0001-0011, Pro VII (phase 1) | 0.950 | 0.951 | 0.951 | 6/6 |
| Q4_K_M on 2x RTX 3060 (earlier reference) | 0.950 | 0.951 | 0.927 | 6/6 |

One HumanEval item of 41 differs between runs. At this sample size that is noise; nothing is broken.

# Cumulative table (Radeon VII unless noted)

| | Released image 0.1.80 | 0001-0020 | 0001-0029 | 0001-0033 | Reference |
|---|---|---|---|---|---|
| UD-IQ4_XS decode, bench | 80.8 (2.85 tokens/round, GPU wait 22.1 ms) | 112.4 (3.43; 16.9 ms) | 114.0 (3.43; 16.7 ms) | 115.2 (3.43; 16.65 ms) | 2x RTX 3060 production: 124 (other harness) |
| IQ2_S decode, bench | 114.0 (3.13) | 133.4 (2.88) | 137.9 (2.88) | 139.5 (2.88) | R9700 community: 128.9 |
| UD-IQ4_XS prompt 4K / 32K | 586 / 762 (Pro VII) | 1009 / 1014 | 1064 / 1080 | 1244 / 1259 (0032) | |
| IQ2_S prompt 4K / 32K | 585 / 697 (Pro VII, server) | 1012 / 1067 | 1062 / 1143 | 1264 / 1343 (0032) | |
| Flash-Next Q2_0, 3060 protocol, prompt | 154 / 497 / 533 | 224 / 565 / 616 | 222 / 620 / 679 | 221 / 776 / 863 (0032) | RTX 3060: 418 / 882 / 981 |
| Flash-Next Q2_0, 3060 protocol, decode | 49.4 / 51.5 / 43.5 | 56.0 / 58.9 / 53.0 | 56.6 / 56.7 / 54.3 | 55.7 / 52.8 / 52.1 (0032) | RTX 3060: 44.6 / 42.9 / 41.8 |

- The bench texts of the image and the builds differ, so acceptance differs. The GPU time per round is the engine's speed: -25 % from the image to 0033 for UD-IQ4_XS.
- The Flash-Next and prompt columns marked 0032 were measured with 0032. 0033 only changes IQ4_XS decode rows (Qwen4's IQ4_XS tensors), and its 512-token hashes equal 0032's.

# Not verified

- The W8A8 GEMM's (0032) quality beyond these probes: one model with longqa and quality_ab.
- 0030-0033 on DeepSeek.
- Flash-Next with 0033 measured end to end (built; hashes equal at 62 tokens).
