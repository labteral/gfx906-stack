---
title: "gfx906 phase 2: decode kernels (Q6_K head, Q5_K, IQ2_XXS experts), long-prompt GEMMs, DFlash2"
date: "2026-12-18"
lang: en
---

# Summary

Radeon Pro VII (gfx906), the test VM. Strata v0.2.31 + patches 0001-0015 (`engines/strata/patches/`, author brunneis <dev@brunneis.com>). This phase adds 0012-0015. Every decode change is bitwise (`--window-hashes` identical to the released engine under `--deterministic --spec-follow --adapt-every 0`). The prefill change 0015 is not bitwise and only applies to products with 1024 or more prompt rows.

| Model, harness | Image 0.1.80 | Phase 1 (0001-0011) | Phase 2 (0001-0015) |
|---|---:|---:|---:|
| Qwen4-35B-A3B UD-IQ4_XS, CPU expert pool, bench mode 62+256 tokens, MTP `--spec 4` | 77.9 | 92.3 | 94.9 (both locks; window hashes `ba3c82ef`, same as image) |
| Qwen4-35B-A3B GSQ-RCO IQ2_S, all experts in VRAM, same harness | 108.8 | 126.5 | 132.6 (window hashes `8afa218b`, same as image) |
| Qwen4 UD-IQ4_XS, 32K prompt, `--prefill auto:16384` | 754 | 764 | 811 (not bitwise, see 0015) |

Medians of 3 interleaved runs per arm, both GPU and CPU locks held.

# Where the decode time goes now

Kernel ranking with `DEBUG_HIP_FORCE_GRAPH_QUEUES=1 rocprofv3 --kernel-trace --stats -P <start>:<dur>:1`. This serializes the graph, so it gives a ranking, not timings.
- **UD-IQ4_XS** (CPU pool): 77 % of GPU time is `wait_flag_ge_kernel`, the device waiting for the CPU expert pool rings. Of the rest:
  - Q8_0 MMVQ 2.3 %;
  - IQ4_XS fused gate/up 2.2 % (34.7 us per layer);
  - Q5_K MMVQ 2.0 %;
  - hc `up` and `down` 1.9 % and 1.7 %;
  - Q4_K `down` 1.7 %;
  - the Q6_K head 1.2 % (1.48 ms per call at 4 columns).
- **IQ2_S** (everything resident): there is no dominant kernel.
  - hc read 12 % (up + down + norm);
  - expert gate/up 4.8 % in `native_gu_amd_kernel<16, 2>` (IQ2_XXS, 128 us per layer) plus the fused kernels of the other formats;
  - IQ4_XS / Q5_K / Q4_K / Q8_0 MMVQ about 12 %;
  - QSA attention 3 %; router 2.2 %.
- **Hardware counters** (rocprofv3 `--pmc` on the microbenchmarks):
  - Q6_K head: VALUBusy 81-95 % and MemUnitBusy 79-88 %, so it is VALU bound, not bandwidth bound;
  - Q5_K at 4 columns: VALUBusy 56 %;
  - `expdec_bench` grouped experts: IQ2_XXS R2 kernel VALUBusy 77 %; fused IQ2_XS / IQ3_S kernels VALUBusy 30-50 % with LDS bank conflicts at 13-23 %.

# Decode changes

| Patch | Change | Microbenchmark | Engine A/B | Parity |
|---|---|---|---|---|
| 0012 | `q6k_wide_kernel`: a lane holds four of the wave kernel's lanes of a Q6_K row (16-byte loads, scales and offsets once, q6 bytes decoded once for every column, 2 rows per 16-lane group) | head 248320 x 2048: 1 column 954 -> 618 us (437 -> 675 GB/s), 4 columns 1765 -> 1342 us, 6 columns 2430 -> 1767 us | UD-IQ4_XS 92.5 -> 94.2 tok/s (3+3), MTP draft 3.9 -> 3.7 ms per round | bitwise |
| 0013 | `q5k_wide_kernel`: the same layout for Q5_K, from 3 columns on (slower at 1-2, which keep the wave kernel) | 2048 -> 8192: 3 columns 44.6 -> 35.2 us, 4 columns 51.1 -> 43.3, 6 columns 83.3 -> 61.4 | 94.4 -> 95.0 (3+3), verify wait 17.91 -> 17.57 ms | bitwise |
| 0014 | IQ2_XXS gate/up on the fused LDS kernel (`kExpLds16 = true` on gfx906; was R2 "as measured on gfx906") | IQ2_XXS gate/up per layer 128 -> 58 us | IQ2_S 128.7 -> 133.7 (2+2) | bitwise |

How the bit-exactness is kept: every original lane keeps its own accumulator, its iteration order and its float expressions. Only where the values come from changes (wider loads, a decode hoisted out of the column loop), and the reduction tree is rebuilt in the order of the original 64-lane butterfly. For Q6_K the borrow-free byte subtraction `((v | 0x80808080) - 0x20202020) ^ 0x80808080` equals `__vsubss4(v, 0x20202020)` because every byte is 0..63. `gfx906_mmvq_bench` prints an output hash per column count, used to check every variant before the engine runs.

## The new grouped-expert kernel goal

The lead asked for a new grouped-expert kernel reaching 50 % or more of bandwidth. It was not written; the measurements did not justify it:
- With UD-IQ4_XS, the resident-expert kernels (`native_gu_fused_kernel<23>` 34.7 us and `native_down_lds_kernel<12>` 25.7 us per layer for about 20 experts x 1.7 MB) already run at 55-77 % of the measured 833 GB/s, if every expert block is read once (about 0.66 of 1.7 MB per expert is gate/up).
- The `expdec_bench` figure of 16-21 % is on IQ2_S/Q2_0 synthetic pairs, where the bytes are few and latency dominates.
- With IQ2_S, the slow kernel was the IQ2_XXS R2 path (84 GB/s). Patch 0014 replaces it with the existing fused kernel and gives +3.9 %.
- I also tried the 16-lane sub-warp row pairs of the RDNA2/3 path (`SUB16_64`) on gfx906: bitwise, but within noise (128.8/132.7 vs 131.2/132.7). Not committed.

# Prefill (UD-IQ4_XS, 32K prompt, `--prefill auto:16384`)

GPU time by kernel (rocprofv3, serialized graph, 27.2 s of a 43 s prompt):

| Share | Kernel | What |
|---:|---|---|
| 24.2 % | `Cijk_..._HSS_..._MT128x64x16` (379 calls, 17.4 ms each) | FP16 GEMMs of the dense projections |
| 15.3 % + 4.8 % | `Cijk_..._BSS_...` (BF16 inputs) | the BF16 GEMMs (hyper-connection and router projections); gfx906 has no BF16 dot instruction |
| 15.0 % + 2.6 % + 1.9 % + 1.6 % | `Cijk_..._HSS_..._MT64x64x16` and smaller tiles (13 606 calls, 300 us each) | the per-expert FP16 GEMMs |
| 13.8 % | `attn_chunk_kernel` | QSA prompt attention (the FP32 kernel on gfx906) |
| 6.7 % | `gdn_rec_cols_pipe_kernel` | GDN recurrence |
| 2.0 % + 0.7 % | `dequant_gu_kernel`, `dequant_flat_kernel` | expert dequantization to FP16 |

- **Patch 0015:** BF16 GEMMs with 1024 or more rows of X go through FP16, as Strata's CUDA path already does for sm_70. The conversion is exact for BF16 values inside FP16's normal range; larger finite values are clamped to +-65504.
  - 32K prompt: 751 -> 801 tok/s (764 -> 809 in the parity runs).
  - Not bitwise: teacher-forced argmax agreement after the 32K prompt was 61/64 positions.
  - Without the row threshold it also changed short-prompt decode bits and was 5 % slower on UD-IQ4_XS decode (87.4 vs 92.3). So it is limited to long prompts: short prompts keep the released engine's bits (see the result table).
- **Next targets** (not done): the per-expert FP16 GEMMs (21 %; an int8 dot4 grouped GEMM over the dequantized-to-int8 experts would avoid the dequantization and use `v_dot4_i32_i8`) and the QSA prompt attention in FP16/`v_dot2` (14 %).

# DFlash2 on gfx906

- **Why it did not draft in phase 0:** a configuration problem, not a kernel problem.
  - The server's drafting logic (`terminal/serve/server.py`, `strata_control/drafting.py`) rewrites the engine arguments. If it does not find the drafter under the model data folder (`<data>/dflash2/`, derived from `--pack`), it prints `Drafting: MTP (the DFlash2 drafter isn't downloaded yet)` and drops `--draft dflash2`.
  - Phase 0's configuration then ran with `--spec 6` and neither drafter, so only suffix drafts appeared: 1.0-1.09 tokens per window.
- **The engine itself runs DFlash2 on gfx906** (bench mode, same IQ3_S, 62-token prompt, 256 tokens):

| Drafter | Tokens per round | Acceptance | Draft ms per round | Verify wait / CPU pool (ms) | Decode tok/s |
|---|---:|---:|---:|---:|---:|
| MTP `--spec 4` | 3.02 | 0.683 | - | 32.3 / 22-24 | 40.0 |
| DFlash2 `--spec 6 --draft-conf 0.5` (`strata1.q4_0-selq4.pack`, 626 MiB VRAM) | 3.37 | 0.682 | 4.7 | 37.1 / 24.2 | 39.3 |

- DFlash2 drafts longer windows (34 of 76 rounds at T=6), but each wider window costs more CPU-pool work (6.5 distinct CPU experts per layer). On this card the gain in tokens per round is eaten by the verify cost.
- To use DFlash2 through the server, the drafter pack must sit under the data folder the server derives from `--pack`. A symlink layout under `<MODELS_DIR>` did not satisfy the server's checks (it still printed the same message); not pursued further.

# Not verified

- 0012-0015 on Flash-Next and DeepSeek.
- Calibrated quality of 0015 beyond the argmax agreement.
- The fix for the server's DFlash2 detection.
