---
title: "gfx906 phase 5: integration of the decode-fusion and prefill-GEMM series (patches 0021-0029)"
date: "2026-12-21"
lang: en
---

# What was integrated

The tree is `<BUILD_DIR>/src` (Strata v0.2.31 `53f58154d` + 0001-0020, HEAD `f63595dc0`). On top of it I applied, with `git am -3`:
- the decode kernel fusion series (docs/report-decode-fusion.md), 6 patches;
- the prefill GEMM series (docs/report-prefill-gemm.md), 3 patches.

Both series were made on 0019. They applied cleanly over 0020, so no conflicts had to be resolved. The new HEAD is `2233c5fab` (tag `phase5-integ`). The patches are exported to `<WORK_DIR>/patches/0021-0029`, author brunneis <dev@brunneis.com>.

| Patch | From | Change | Bitwise |
|---|---|---|---|
| 0021 | decode-fusion 0001 | shared expert: seven launches a layer down to two | yes |
| 0022 | decode-fusion 0002 | router top-k and the all-resident expert plan in one launch | yes |
| 0023 | decode-fusion 0003 | QSA norm+RoPE and the PLE post-ops in one launch each, by default | yes |
| 0024 | decode-fusion 0004 | hc read: the staged down and the up in one launch | yes |
| 0025 | decode-fusion 0005 | hc read: the norm in the same launch as the down and the up | yes |
| 0026 | decode-fusion 0006 | batch windows keep their rows themselves by default (`STRATA_BATCH_SELF_COMMIT`) | yes |
| 0027 | prefill-gemm 0001 | own FP16 (`v_dot2`) and W8A8 (`v_dot4`) GEMM kernels + `gfx906_pgemm_bench` | no effect alone |
| 0028 | prefill-gemm 0002 | the prefill's dense FP16 GEMMs (1024+ rows) on the own `v_dot2` kernel (`STRATA_GFX906_GEMM=0` off, `=2` W8A8 opt-in) | no |
| 0029 | prefill-gemm 0003 | the FP16 GEMM on a 128 x 256 tile walked in groups of 8 tile rows | same bits as 0028's kernel |

**Build check:** every commit from 0021 to 0029 builds the q4_lite engine (`rebuild.sh strata`) on its own, and the Flash-Next geometry builds at 0029. Binaries: `strata.c26` (0020), `strata.c27` (0029); `strata-flash.p5` (0020), `strata-flash.p6` (0029).

# Window hashes (Radeon VII, `--deterministic --spec-follow --adapt-every 0`)

| Model | 0020 | 0029 | Expected |
|---|---|---|---|
| Qwen4 GSQ-RCO IQ2_S | `8d028ea4` | `8d028ea4` | `8d028ea4` |
| Qwen4 UD-IQ4_XS | `b15bb384` | `b15bb384` | `b15bb384` |
| Flash-Next Q2_0 | `af85fa0d` | `af85fa0d` | `af85fa0d` |

The bench-mode greedy texts are also identical between 0020 and 0029 (UD-IQ4_XS `17153206`, IQ2_S `924cd340`). This checks only decode and short prompts: 0028 is not bitwise for prompt products of 1024+ rows, and I did not re-measure its long-prompt parity here.

# Measurements (Radeon VII, both locks held, interleaved)

| | 0020 | 0029 | Change |
|---|---:|---:|---:|
| UD-IQ4_XS decode, bench (62 + 256 tokens, MTP `--spec 4`, 3.43 tokens/round), median of 3 | 112.4 | 114.0 | +1.4 % |
| UD-IQ4_XS GPU wait per round | 16.89 ms | 16.69 ms | -1.2 % |
| IQ2_S decode, bench (2.88 tokens/round), median of 3 | 133.4 | 137.9 | +3.4 % |
| IQ2_S MTP draft per round | 3.19 ms | 3.15 ms | |
| UD-IQ4_XS prompt 4K, `--prefill auto:16384` (2 runs) | 1008 / 1010 | 1064 / 1065 | +5.4 % |
| UD-IQ4_XS prompt 32K (2 runs) | 1014 / 1014 | 1078 / 1082 | +6.5 % |
| IQ2_S prompt 4K | 1012 | 1062 | +5.0 % |
| IQ2_S prompt 32K | 1067 | 1143 | +7.1 % |

## Flash-Next Q2_0, single-RTX-3060 community protocol (prompt / decode tok/s at 512 / 4K / 32K)

| | Prompt | Decode |
|---|---|---|
| 0020 | 224 / 565 / 616 | 56.0 / 58.9 / 53.0 |
| 0029 | 222 / 620 / 679 | 56.6 / 56.7 / 54.3 |

Prompt +10 % at 4K and 32K. Decode is within the protocol's run-to-run spread.

# Cumulative table (Radeon VII unless noted)

| | Released image 0.1.80 | 0001-0020 | 0001-0029 | Reference |
|---|---|---|---|---|
| UD-IQ4_XS decode, bench | 80.8 (2.85 tokens/round; GPU wait 22.1 ms) | 112.4 (3.43; 16.9 ms) | 114.0 (3.43; 16.7 ms) | 2x RTX 3060 production: 124 (other harness) |
| IQ2_S decode, bench | 114.0 (3.13) | 133.4 (2.88) | 137.9 (2.88) | R9700 community: 128.9 |
| UD-IQ4_XS prompt 4K / 32K | 586 / 762 (Pro VII) | 1009 / 1014 | 1064 / 1080 | |
| IQ2_S prompt 4K / 32K | 585 / 697 (Pro VII, server protocol) | 1012 / 1067 | 1062 / 1143 | |
| Flash-Next Q2_0, 3060 protocol, prompt | 154 / 497 / 533 | 224 / 565 / 616 | 222 / 620 / 679 | RTX 3060: 418 / 882 / 981 |
| Flash-Next Q2_0, 3060 protocol, decode | 49.4 / 51.5 / 43.5 | 56.0 / 58.9 / 53.0 | 56.6 / 56.7 / 54.3 | RTX 3060: 44.6 / 42.9 / 41.8 |

- The released image and the builds give different greedy texts on the bench prompt, so their acceptance (tokens per round) differs. Compare the GPU time per round for the engine's speed.
- At equal acceptance, 0029's UD-IQ4_XS round would give about 2.85 / (2.85 / 114.0 x 16.7 / 22.1) ~ 151 tok/s against the image's 80.8. That is an estimate, not a measurement.

# Not verified

- Long-prompt parity of 0028/0029: not re-measured in this integration. The prefill-gemm series documents its own; a longqa run as in phase 4 would settle it.
- The W8A8 path (`STRATA_GFX906_GEMM=2`).
- 0021-0029 on DeepSeek.
