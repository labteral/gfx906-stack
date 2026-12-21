---
title: "gfx906 prefill: own dense GEMM kernels (FP16 v_dot2, W8A8 v_dot4) for Strata"
date: "2026-12-21"
lang: en
---

# Summary

Radeon VII (gfx906, 60 CU, sclk 1801 MHz, 250 W cap), Strata v0.2.31 + patches 0001-0019 (worktree of
`<BUILD_DIR>/src`, HEAD `f981617fc`) + three new commits (`patches/0001-0003`, HEAD `40daa4eb6`):

| Patch | Change | Bitwise |
|---|---|---|
| 0001 | `engine/src/prefill/gfx906_gemm.hip.h`: an FP16 x FP16 GEMM on `v_dot2_f32_f16` (FP32 sums) and an int8 x int8 GEMM on `v_dot4_i32_i8` (W8A8, per-row or per-64-block scales), in Strata's prompt layout; `engine/bench/gfx906_pgemm_bench.hip` times them against hipBLAS/rocBLAS on Strata's shapes | n/a (new code) |
| 0002 | `Gemm::f16` on gfx906 takes them for products of 1024+ rows of X (the dense projections of long prompt chunks): `STRATA_GFX906_GEMM=1` (default) FP16 v_dot2, `=2` W8A8 (opt-in, lossy), `=0` rocBLAS as before | no (mode 1: another FP32 summation order; mode 2: int8 rounding) |
| 0003 | FP16 kernel on a 128 x 256 tile with the workgroups walked in groups of 8 tile rows (W tiles shared in L2) | yes against 0002 (same per-output summation order; window hashes equal) |

**Microbenchmark** (dominant shapes, TFLOPS / TOPS, median of 5 batches): rocBLAS 10.0-11.4; own FP16 kernel 13.8-16.1
(**x1.36-1.43**, x1.49 on 8192^3); own W8A8 kernel 26.6-29.3 (**x2.5-2.6** including the activation quantization). The
x1.5 target is reached by the W8A8 kernel; the FP16 kernel stops at x1.36-1.43 (see "why" below).

**Defaults chosen:** `STRATA_GFX906_GEMM=1` (FP16 v_dot2) is the default: relative error 1e-6 per product against rocBLAS,
deterministic, decode bitwise. `STRATA_GFX906_GEMM=2` (W8A8) is opt-in: +23-30 % prompt throughput, but lossy (5.5e-3
relative RMS per product) and only checked with teacher-forced argmax agreement, which on these near-tied prompts cannot
tell it from mode 1; a KL / long-document QA check is needed before making it a default.

**Engine, bench mode, prompt tok/s** (2 interleaved runs per arm; mode 0 = rocBLAS / 1 = FP16 v_dot2 / 2 = W8A8):

| Model, prompt | Mode 0 (rocBLAS) | Mode 1 (default, 0003) | Mode 1 at 0002 (256 x 128) | Mode 2 (W8A8, opt-in) |
|---|---|---|---|---|
| Flash-Next Q2_0, 4K | 563, 566 / 563, 562 | 616, 615 (**+9.3 %**) | 600, 600 (+6.5 %) | 704, 703 (**+24.6 %**) |
| Flash-Next Q2_0, 32K | 616, 617 / 617 | 681 (**+10.4 %**) | 664, 664 (+7.6 %) | 800, 800 (**+29.8 %**) |
| Qwen4 GSQ-RCO IQ2_S, 4K | 1035, 1042 / 1040, 1038 | 1100, 1101 (**+5.9 %**) | 1096, 1096 (+5.5 %) | 1290, 1302 (**+24.8 %**) |
| Qwen4 GSQ-RCO IQ2_S, 32K | 1107, 1109 / 1106 | 1186 (**+7.2 %**) | 1173, 1174 (+6.0 %) | 1407, 1409 (**+27.1 %**) |
| Qwen4 UD-IQ4_XS, 4K | 1034, 1037 | not run | 1090, 1097 (+5.7 %) | 1279, 1274 (**+23.3 %**) |
| any model, 512-token prompt | unchanged by construction (no product reaches 1024 rows) | | | |

(Two A/B series: `logs/chain1.txt` + `chain2.txt` with 0002 binaries, `logs/chain3.txt` with 0003 binaries; mode 0 of
each series is listed. For reference, the RTX 3060 numbers of the brief are about 2x these on Flash-Next; mode 2 closes
about a quarter of that gap at 4K-32K.)

Decode: unchanged, bit for bit (window hashes identical in all three modes).

# 1. The shapes

Logged with `ROCBLAS_LAYER=2` during a 4K prompt (`logs/shapes/iq4_4k.txt`, `logs/shapes/q20_4k.txt`). Strata calls
`hipblasGemmEx(OP_T, OP_N, N, T, K, W, K, X, K, Y, N)` with FP16 inputs and FP32 output: Y[T, N] = X[T, K] . W[N, K]^T,
both operands K-contiguous. Share of the dense-GEMM FLOPs of one 4K prompt:

| Qwen4-35B-A3B (N x T x K) | share | Flash-Next (N x T x K) | share |
|---|---:|---|---:|
| 8192 x 4095 x 2048 (41 calls) | 38 % | 10240 x 4095 x 2560 (37) | 26 % |
| 2048 x 4095 x 4096 (40) | 19 % | 2560 x 4095 x 6144 (48) | 21 % |
| 4096 x 4095 x 2048 (30) | 14 % | 6144 x 4095 x 2560 (36) | 15 % |
| 256 x 2048 x 8192 (161) | 9 % | 12288 x 4095 x 2560 (12) | 10 % |
| 8192 x 4095 x 256 (80) | 9 % | 10240 x 4095 x 320 (96) | 9 % |
| 512 x 4095 x 2048 (110) | 6 % | 320 x 1638 x 10240 (290) | 9 % |

Total about 14.7 TFLOP per 4K prompt on Qwen4 and 30 TFLOP on Flash-Next (about 3.2 s of the 7.3 s Flash 4K prompt at
rocBLAS's ~9.5-11 TFLOPS).

# 2. The kernels (`gfx906_gemm.hip.h`)

- 256 threads (4 waves) per workgroup, 16 x 16 threads, each owning TM x TN outputs as 4 x 4 blocks 64 rows / columns
  apart (FP16: 8 x 16 outputs, a 128 x 256 tile, workgroups walked in groups of 8 tile rows so the resident ones share
  W tiles in L2 (0003; 16 x 8 / 256 x 128 with a 2-D grid in 0002); int8: 8 x 8, a 128 x 128 tile, 2-D grid).
- K in steps of 32 FP16 (or 64 int8) values. LDS holds both tiles as [k-pair][row] dwords (a half2 of two consecutive K,
  or four int8), double buffered (32 KB / 48 KB), one barrier per step; the next step's global loads (16-byte, half a wave
  on 32 consecutive rows of one k-chunk: conflict-free LDS stores) are issued before the current step's math.
- A thread reads 4 rows of one k-pair with one `ds_read_b128`, so every `v_dot2_f32_f16` / `v_dot4_i32_i8` takes a whole
  register of each operand; fragments of k-pair p+1 are read while p is computed (`__builtin_amdgcn_sched_barrier`
  fences, no effect on speed: the compiler already did that).
- FP16: each output is one FP32 chain of v_dot2 over K in order: deterministic, relative RMS error 1e-6 against rocBLAS.
- W8A8 (`STRATA_GFX906_GEMM=2`): X and W rounded to int8 with one scale per row (symmetric, amax / 127), int32 sums over all
  of K (|sum| < 2^31 up to K = 133 000), scaled once at the end. Relative RMS 5.5e-3 on uniform random data. A variant with
  scales per 64-value block (int32 per block folded into FP32) is in the header: 16.6-19.1 TOPS (x1.5-1.8), not wired into
  the engine.

## Microbenchmark (`bench/gfx906_pgemm_bench.hip`, `logs/bench_v3.txt`)

Radeon VII, sclk 1801 MHz under load (1683-1749 MHz at the 250 W cap on the largest), Tj up to 102 C:

`logs/bench_v5.txt` (FP16 columns, rocBLAS re-measured in the same run) and `logs/bench_v3.txt` (int8 column):

| Shape N x T x K | rocBLAS TFLOPS | FP16 256x128 (0002) | FP16 128x256 grouped (0003) | W8A8 v_dot4 128x128, + X quantization |
|---|---:|---:|---:|---:|
| 8192 x 4095 x 2048 | 11.00 | 13.87 (x1.26) | 15.01 (x1.36) | 27.90 TOPS, x2.49 |
| 2048 x 4095 x 4096 | 10.04 | 12.73 (x1.27) | 13.80 (x1.37) | 26.65, x2.50 |
| 4096 x 4095 x 2048 | 10.90 | 13.67 (x1.25) | 14.82 (x1.36) | 27.70, x2.47 |
| 256 x 2048 x 8192 | 7.01 | 4.04 (x0.58) | 4.49 (x0.64) | 9.50, x1.15 |
| 8192 x 4095 x 256 | 10.66 | 13.23 (x1.24) | 11.94 (x1.12) | 20.32, x1.86 |
| 512 x 4095 x 2048 | 9.06 | 7.45 (x0.82) | 8.15 (x0.90) | 21.53, x2.08 |
| 10240 x 4095 x 2560 | 11.17 | 14.45 (x1.29) | 15.87 (x1.42) | 29.36, x2.58 |
| 6144 x 4095 x 2560 | 11.41 | 14.74 (x1.29) | 16.13 (x1.41) | 29.23, x2.51 |
| 2560 x 4095 x 6144 | 10.22 | 13.24 (x1.30) | 14.63 (x1.43) | 27.85, x2.62 |
| 12288 x 4095 x 2560 | 11.21 | 14.63 (x1.31) | 16.05 (x1.43) | 29.31, x2.58 |
| 10240 x 4095 x 320 | 11.13 | 14.26 (x1.28) | 15.58 (x1.40) | 23.31, x2.06 |
| 320 x 1638 x 10240 | 7.26 | 4.13 (x0.57) | 4.68 (x0.64) | 17.68, x2.00 |
| 8192 x 8192 x 8192 | 10.64 | 14.31 (x1.34) | 15.88 (x1.49) | 29.82, x2.76 |

The FP16 kernel loses on narrow products (N 256-640: 2-5 tile columns cannot fill 60 CUs); the engine keeps rocBLAS there
(`STRATA_GFX906_GEMM_MIN_N=1024`). The int8 kernel wins everywhere except the N = 4 products (left to rocBLAS by the row
threshold only when T < 1024: see "not verified").

## Why the FP16 kernel stops at ~53 % of peak

- `bench/bankbench.hip` issues dependent-free `v_dot2_f32_f16`, `v_dot4_i32_i8`, `v_fma_f32`, `v_pk_fma_f16` with chosen VGPR
  banks: all run at 91-93 % of one instruction per 4 clocks per SIMD, with or without operands in the same bank. So
  v_dot2 is a full-rate instruction on gfx906 (27.6 TFLOPS at 1801 MHz) and there are no VGPR bank penalties.
- The FP16 kernel (14.7 TFLOPS) and the int8 kernel (29.3 TOPS) issue the same number of dot instructions per second
  (3.65e12 lane-instructions/s, 53 % of peak): the limit is the shared structure (one wave per SIMD at 240 VGPRs, the
  per-step LDS store + barrier + first fragment reads not hidden), not the instruction. The 128 x 128 FP16 tile at two waves
  per SIMD spills (128 VGPRs) and is slower (12-13 TFLOPS). A grouped tile order for L2 reuse (0003) gave +8-10 % on the
  wide shapes (W is re-read from L2 instead of HBM), so part of the gap was memory latency; with K = 256 (8192 x 4095 x 256)
  the grouped order is slower than the 2-D grid (11.9 vs 13.2 TFLOPS), a small share of the FLOPs.
- Reaching x1.5 in FP16 everywhere would need ~16.5 TFLOPS (60 % of peak): a 2-wave-per-SIMD schedule (smaller per-thread tile with
  explicit register reuse, or a split of the 256 x 128 tile across 8 waves) is the next step.

# 3. Engine results

Bench mode, one engine run per sample, interleaved arms, each run holding the GPU lock (and the CPU lock for the models
with a CPU expert pool), `--kv int8`, 16 new tokens. Binaries: `bins/strata-flash.f3` (Flash geometry) and
`bins/strata.g3` (q4_lite) built from the worktree at 0002, `bins/strata-flash.f4` / `bins/strata.g4` at 0003. Logs: `logs/chain1.txt`, `logs/chain2.txt`, `logs/hp/`,
`logs/ab/`. Arms differ only by `STRATA_GFX906_GEMM`.

See the summary table. Mode 1 gives +5.5-7.6 %, mode 2 +23-30 % of prompt throughput; the gain grows with the prompt
because the dense GEMMs are a larger share of long chunks. Per GPU power sample (`Pavg`) the arms are within the same
range (50-90 W at 4K, 156-182 W at 32K on IQ2_S: mode 2 at 156-157 W vs 172-182 W for modes 0/1).

## Parity

- **Decode: bitwise.** 62-token prompt, 256 tokens, `--deterministic --spec-follow follow_iq2s.tok --window-hashes`, IQ2_S:
  `8ba27ecc` in modes 0, 1 and 2 (0002) and in mode 1 at 0003. No decode product reaches 1024 rows, so the new path is never taken; decode tok/s 102.9 /
  102.6 / 103.6.
- **0003 against 0002: bitwise.** The teacher-forced window hashes after the Flash 4K prompt are byte-identical.
- **Prompt: not bitwise.** Teacher-forced argmax agreement over 64 tokens after the 4K prompt (`--deterministic
  --spec-follow` on the mode-0 greedy continuation, `whcmp.py`):

| Model | mode 1 vs 0 | mode 2 vs 0 | mode 2 vs 1 |
|---|---|---|---|
| Flash-Next Q2_0 | 59/66 | 55/66 | 59/66 |
| Qwen4 IQ2_S | 49/65 | 48/66 | 51/65 |

  The synthetic code prompts are near-tied (phase 3: `--kv int8` alone moved the same IQ2_S prompt to 49/65). A pure change
  of the FP32 summation order (mode 1, relative RMS 1e-6 per product) already moves the argmax as much as the int8 rounding
  (mode 2), so this metric cannot separate them. The 16 greedy tokens after the prompt are identical in all three modes on Flash
  4K and 32K; on IQ2_S 4K mode 1 changes them (mode 2 does not), on IQ2_S 32K mode 2 changes them (mode 1 does not), on
  UD-IQ4_XS 4K both do: the same near-tie effect.
- **Not done: a KL / long-document QA comparison** (`longqa.py` through the server) of mode 2. Until then mode 2 stays
  opt-in.

# 4. QSA prompt attention: evaluation

Profile of a Flash-Next Q2_0 32K prompt (`bench/prof.sh`: rocprofv3 `--kernel-trace` with `DEBUG_HIP_FORCE_GRAPH_QUEUES=1`,
which serializes the work: a ranking, not timings; `bench/ksum.py` groups the kernels; `logs/prof_m0.txt`, `logs/prof_m2.txt`):

| GPU time share | Mode 0 (rocBLAS), 52.2 s | Mode 2 (W8A8), 40.0 s |
|---|---:|---:|
| dense GEMMs | 45.6 % (rocBLAS HSS) | 26.2 % (own v_dot4) + 2.6 % quantization + 0.5 % rocBLAS |
| int8 expert kernels | 25.0 % | 32.5 % |
| QSA attention (`attn_chunk_kernel` + merge, 24 630 calls) | 13.7 % (7.16 s) | 17.9 % (7.15 s) |
| QSA block scores / top-k | 3.0 % | 3.9 % |
| GDN recurrence | 7.5 % | 9.7 % |
| other (BF16->FP16 conversions, hc norm/mix, ...) | 4.1 % | 5.3 % |

- The prompt attention is the decode kernel run once per query: one block per (64-cell chunk, KV head, query) over that
  query's selected cells, FP32 math on the INT8 KV cache, partials merged by a second kernel. Nothing is shared between
  queries, so K/V of a selected block are read and dequantized once per query that selected it.
- With the GEMMs faster it is the third item (18 % + 4 % for scores at 32K in mode 2) and worth a real kernel. Upper bound: a
  3x faster attention saves ~4.8 s of 40 s of GPU time at 32K: **about +13-17 % prompt throughput at 32K**, nothing at 512.
- Design it would need (not FP16-only): queries of one chunk in tiles of 32-64 that share their KV blocks (QSA's local window
  plus top-k blocks overlap strongly for neighbouring queries; a per-tile union of blocks with a per-query mask keeps the
  selection exact). K stays int8 in the cache: S = Q.K^T on `v_dot4_i32_i8` with Q rounded to int8 per head (or K dequantized
  once per tile into LDS as FP16 and `v_dot2`), online softmax in FP32, P.V on `v_dot2_f32_f16` with V dequantized per tile.
  The same tile machinery as `gfx906_gemm.hip.h` (16 x 16 threads, LDS fragments read with `ds_read_b128`) applies.
- **Not implemented in this session.** About three of the eight hours were spent queued on the shared GPU/CPU locks (a
  12-config power sweep held both), and the GEMM integration and its parity runs came first. It is the recommended next
  step for prefill after the GEMMs, together with the GDN recurrence (10 %).

# 5. Reproduce

- Microbenchmark: `bench/build.sh` (toolchain container, CPU lock) then `bench/run.sh all . 150` (runtime image, GPU lock,
  sclk / power / Tj sampling). The same source is `engine/bench/gfx906_pgemm_bench.hip` in the worktree.
- Engine: `bench/chain1.sh` (Flash Q2_0 and Qwen4 IQ2_S: 4K and 32K A/B, teacher-forced parity, decode hashes),
  `bench/chain2.sh` (UD-IQ4_XS 4K). Runners `bench/q20_run.sh`, `bench/ab_run.sh`.
- Builds: `bench/bstrata.sh q4lite|flash` (my ccache, `-j8`, cores 16-29, CPU lock).
- Profile: `bench/prof.sh` then `python3 bench/ksum.py prof/m0/run_results.db`.
- Switches: `STRATA_GFX906_GEMM=0|1|2`, `STRATA_GFX906_GEMM_MIN_T` (1024), `STRATA_GFX906_GEMM_MIN_N` (1024, FP16 mode).

# Not verified

- KL / long-context quality of mode 2 (only teacher-forced argmax agreement, which is dominated by near-ties here).
- The 3060 server protocol (`c3060.py`) with these builds; numbers above are bench mode. 512-token prompts were not run
  (the new path is never taken below 1024 rows, the same mechanism the decode hashes check).
- 0003 on UD-IQ4_XS (0002 only), and the 32K rows of 0003 are single runs.
- The QSA prompt-attention kernel (evaluated above, not written).
- DeepSeek and Flash-Next IQ3_S.
- My q4_lite build is not bit-identical to the integration build (its log lists two more SM90-table switches,
  `Q4_D_PDL SMALL_UNR`): the A/B above is within one binary, so the deltas hold, but absolute numbers can differ from the
  lead's builds.
