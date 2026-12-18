---
title: "gfx906 phase 3: prompt processing (int8 experts, QSA attention) and the CPU expert pool"
date: "2026-12-18"
lang: en
---

# Summary

Radeon Pro VII (gfx906, 16 GB), the test VM, Strata v0.2.31 + patches 0001-0018 (`engines/strata/patches/`, author brunneis <dev@brunneis.com>). New in this phase:

| Patch | Change | Bitwise |
|---|---|---|
| 0016 | QSA attention: the existing gfx906 query swizzle + 12-head reduction on by default for INT8 KV | yes |
| 0017 | UD-IQ4_XS prompt experts on the int8 kernels (`v_dot4_i32_i8`): Q4_K down allowed on gfx906 | no (switch `STRATA_GFX906_I8_Q4K=0`) |
| 0018 | IQ2_XXS / IQ2_XS / IQ3_XXS / IQ3_S / IQ2_S as the down of the int8 kernels (Qwen4 GSQ-RCO IQ2_S) | no (switch `STRATA_GFX906_I8_IQDOWN=0`) |

## Single-RTX-3060 community protocol (server, `docs/bench-results/2026-10-09-community-rtx-3060-0141`, medians of 3)

What the protocol fixes:
- Prompts are built by its `make()` function: synthetic code, a nonce, needle at 50 % for 32K, sized with the server's tokenizer and chat template.
- Requests use `reasoning_effort: none`, temperature 0 and 256 new tokens.
- Each launch starts with a 512-token warmup and a 4K preparation request.
- Launch settings: INT8 KV, `--kv-resident 32768`, expert cache auto, prefill auto, MTP `--spec 4`, parallel 1.
- Speeds come from the engine's own per-request lines.

Client: `<WORK_DIR>/c3060.py`, runner `runp3.sh`. Values are prompt tok/s / decode tok/s at 512 / 4096 / 32768 prompt tokens.

| Model | Pro VII, image 0.1.80 | Pro VII, phase 1 build | Pro VII, this build | 1x RTX 3060 12 GB |
|---|---|---|---|---|
| Flash-Next Q2_0 () | prompt 148 / 431 / 459; decode 38.7 / 37.9 / 35.4 | prompt 152 / 431 / 459; decode 53.1 / 52.4 / 48.8 | prompt **150 / 491 / 528**; decode **58.6 / 57.4 / 52.4** | prompt 418 / 882 / 981; decode 44.6 / 42.9 / 41.8 |
| Qwen4-35B-A3B UD-IQ4_XS | prompt 188 / 594 / 702; decode 88.4 / 81.0 / 82.0 | - | prompt **447 / 915 / 920**; decode **108.2 / 110.6 / 100.6** | no published run |
| Qwen4-35B-A3B GSQ-RCO IQ2_S | prompt 182 / 585 / 697; decode 96.3 / 90.9 / 89.5 | - | prompt **464 / 915 / 943**; decode **119.2 / 108.3 / 115.0** | no published run |

- **Flash-Next Q2_0:** the build is `strata-flash.p3` (0001-0016, Flash geometry). Decode is 31-37 % above the RTX 3060. Prompt processing is now 53-56 % of the 3060's at 4K/32K and 36 % at 512.
- **Qwen4 builds:** `strata.c23` (0001-0017) for UD-IQ4_XS and `strata.c24` (0001-0018) for IQ2_S.

## Bench mode, `--prefill auto:16384` (prompt tok/s at 512 / 4K / 32K, 2 runs each)

| Build | UD-IQ4_XS | IQ2_S |
|---|---|---|
| image | 194 / 586 / 762 | - |
| 0001-0016 | 195 / 628 / 807 | 187 / 617 / 804 |
| + 0017 | 444 / 888 / 892 | (unchanged: the IQ downs still on FP16) |
| + 0018 | - | 503 / 886 / 932 |

Flash-Next Q2_0, 32K prompt, bench mode: 507.6 / 507.5 -> 533.8 / 532.8 tok/s with 0016.

# Prompt processing: where the time goes

rocprofv3 with `DEBUG_HIP_FORCE_GRAPH_QUEUES=1 ... -P <start>:<dur>:1`, which serializes the graph: use it to rank kernels, not as timings.

**Flash-Next Q2_0, 32K prompt** (29.6 s of GPU time in the window):

| Share | What |
|---:|---|
| 17.5 % | `attn_chunk_kernel<1>`: QSA prompt attention. It is the decode attention kernel run once per query over that query's selected cells, with no reuse between queries |
| ~45 % | rocBLAS FP16 dense GEMMs (`Cijk_..._HSS_...`): about 9.5 TFLOPS on the largest shapes (10240 x 8192 x 2560 in 44.9 ms) |
| 20 % | `i8b_kernel<42>` / `i8_kernel<42>`: the int8 expert GEMMs (Q2_0 experts already ran on the int8 kernels) |
| 5 % | GDN recurrence |
| ~2 % | QSA block scores and top-k |

**Qwen4 UD-IQ4_XS, 32K prompt** (phase 2 profile):
- 21 % per-expert FP16 GEMMs plus 2.7 % dequantization: this build had no MMQ and did not take the int8 kernels for its Q4_K down;
- 24 % dense FP16 GEMMs;
- 20 % BF16 GEMMs (0015 moved most of these to FP16);
- 14 % QSA attention;
- 7 % GDN.

**What was done:**
- **0016:** two existing gfx906 attention switches turned on by default. They keep every operand and the order of every operation, and were measured bitwise before. Effect: +5 % on a 32K Flash prompt, same output, same decode window hashes.
- **0017, 0018:** move the expert products of the two Qwen4 files from dequantize + FP16 GEMM to the int8 tile kernels, which Strata already has (written for RDNA2, which has `v_dot4` but no matrix cores, like gfx906).
  - 0017 only lets the UD-IQ4_XS Q4_K down through without the other lossy q4_lite parts.
  - 0018 instantiates the format-generic tile kernel for the IQ downs of the IQ2_S file and adds its 17 format pairs (and IQ4_XS/Q4_K) to `native_i8_parity`. All pass with worst relative RMS 2.05e-3 .. 2.35e-3 against the grouped kernels; the formats Strata already shipped there measure 1.9e-3 .. 2.6e-3.
- **What was not done:**
  - The dense FP16 GEMMs are rocBLAS/Tensile at about 37 % of the card's FP16 dot2 peak. Beating them needs a hand-written GEMM.
  - A real prompt-attention kernel (tiles of queries sharing K/V reads) would attack the remaining ~12 %. Both are larger projects.

## Parity of 0017 / 0018 (not bitwise)

The int8 kernels quantize the SwiGLU output to q8_1 where the FP16 path does not. Measure: teacher-forced argmax agreement over 64 tokens after the prompt (`--deterministic --spec-follow --window-hashes`). The prompts are prefixes of a synthetic code prompt, and they are near-tied: other benign changes move them as much.

| Prompt | Change | Agreement | Reference changes on the same prompt |
|---|---|---|---|
| UD-IQ4_XS, 512 | 0017 | 59/67 | - |
| UD-IQ4_XS, 4K | 0017 | 48/64 | 0015 off: 44/64; `--kv int8`: 50/64 |
| UD-IQ4_XS, 32K | 0017 | 65/65 | - |
| IQ2_S, 512 | 0018 | 47/65 (first difference at the first generated token) | `--kv int8`: 49/65; 0015 off: 65/65; released image: 65/65 |
| IQ2_S, 4K | 0018 | 50/64 | - |

- **Scope of the two changes:** only chunks whose expert groups average 256 or more entries take the int8 kernels (about 512+ tokens). Shorter prompts and all decode keep their bits.
- **Not done:** a real quality evaluation on long prompts. `quality_ab.py` uses short prompts, which these changes do not touch. Both changes are behind switches.

# The CPU expert pool

Machine: 1 socket, 1 NUMA node, 15 cores / 30 threads (Broadwell, AVX2, no AVX-512/VNNI), 16 MB L3. Read bandwidth measured with AVX2 loads: 9.3 GB/s with 1 thread, 55 with 8, 64 with 14-15, 65 with 28.

**perf** (`perf record -g` on the engine during decode, Flash-Next IQ3_S, 8 s):
- 64 % of samples are in `ExpertPool::worker` itself: the workers spinning between phases.
- The format kernels: `dot_iq3_xxs_q8_K_opt` 6.3 %, `dot_iq2_s_q8_K` 4.6 %, `dot_iq4_nl_q8_0` 4.6 %, `dot_iq3_s_q8_K` 4.3 %, `row_dot_any<22/18/21,2..3>` about 4 %.
- During its row phases the pool reads experts at 27 GB/s (5.8 distinct experts per layer per round, ~2 MB each), 42 % of the bandwidth measured above.
- The IQ kernels are lookup-bound on AVX2: a 256-value IQ3_XXS block needs 64 grid lookups and 32 sign lookups through scalar loads.

**Is the pool on the critical path? Mostly no.** The decode round runs the CPU's experts beside the GPU's resident ones, and the GPU part is the longer one:

| Run | Pool ms/round | Wait for the GPU ("rings") ms/round | Decode |
|---|---:|---:|---|
| Flash Q2_0, control | 11.8 | 28.8 | 52.9 / 52.0 / 53.0 tok/s (3.15 tokens/round) |
| Flash Q2_0, `STRATA_Q2_BITPLANE=1` (AVX2 bit-plane Q2_0 kernel, existing, opt-in, not bitwise) | **8.0** | **32.4** | 51.3 / 50.3 / 51.1 (3.02 tokens/round); per round 58.9 vs 59.6 ms |
| Flash IQ3_S, 14 workers | 21.0-21.5 | 31.8-32.3 | 40.8 / 40.7 |
| Flash IQ3_S, 10 workers | 27.7-28.1 | 26.1-26.6 | 37.2 / 40.4 (the second with the same output as the 14-worker runs) |

- A 32 % faster pool kernel saved 3.8 ms of CPU per round and the wait for the GPU grew by 3.6 ms.
- A 30 % slower pool (10 workers) cost 7 ms of CPU and 6 ms less GPU wait.
- So the per-layer GPU work (dense projections, resident experts, PCIe experts, attention) sets the decode pace on all three models.
- Qwen4 UD-IQ4_XS: the pool is 2.8 ms of a 33 ms round.
- The "77 % of GPU time waiting" in phase 2's rocprofv3 ranking is an artifact of `DEBUG_HIP_FORCE_GRAPH_QUEUES=1`: with the graph serialized onto one queue, the device's wait-for-CPU kernel blocks the work that normally overlaps it.

Switches screened on Flash IQ3_S, all within noise or worse:
- `--pool-workers 20/28`;
- `STRATA_POOL_DEP=0`;
- `STRATA_IQ_PREFETCH=1`, `STRATA_ROW_PF=1`;
- `STRATA_NO_DOT_X4=1`, `STRATA_IQ256_GATHER=1`.

There is one NUMA node, so no NUMA split or arena placement applies. The expert-cache policy was not changed: Q2_0 decode hit rates are 86-90 %, with 1.4-2.4 % of routed experts read over PCIe.

**Conclusion for the pool:** faster AVX2 kernels would not speed up decode on this machine. The next decode gains are on the GPU side of each layer (see phases 1-2).

# Patches 0012-0016 on Flash-Next Q2_0 (bench mode, 62-token prompt, 256 tokens, MTP `--spec 4`, 3 runs)

| Build | Decode tok/s | Window hashes (`--deterministic`) |
|---|---|---|
| 0001-0007 (`strata-flash.final`) | 52.3 / 52.0 / 52.4 | `af85fa0d` |
| 0001-0015 (`strata-flash.p2`) | 52.8 / 52.9 / 52.8 | `af85fa0d` |
| 0001-0016 (`strata-flash.p3`) | 52.9 / 52.9 / 51.7 (the last with another acceptance) | `af85fa0d` |

# Not verified

- Long-prompt quality of 0017/0018 beyond teacher-forced argmax agreement.
- 0016-0018 on DeepSeek.
- The 512-token prompt gap on Flash-Next (150 vs 418 tok/s). Probably expert streaming over PCIe 3.0, since a 512-token chunk touches most of the 24 576 experts and only 30 % are resident; not profiled yet.
