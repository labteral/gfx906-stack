---
title: "gfx906 prefill: own dense GEMM kernels (FP16 v_dot2, W8A8 v_dot4) and a tiled QSA prompt attention for Strata"
date: "2026-12-21"
lang: en
---

# Summary

Radeon VII (gfx906, 60 CU, sclk 1801 MHz, 250 W cap), Strata v0.2.31 + patches 0001-0019 (worktree of
`<BUILD_DIR>/src`, HEAD `f981617fc`) + six new commits (`patches/0001-0006`, worktree
a separate worktree):

| Patch | Change | Bitwise |
|---|---|---|
| 0001 | `engine/src/prefill/gfx906_gemm.hip.h`: an FP16 x FP16 GEMM on `v_dot2_f32_f16` (FP32 sums) and an int8 x int8 GEMM on `v_dot4_i32_i8` (W8A8, per-row or per-64-block scales) in Strata's prompt layout; `engine/bench/gfx906_pgemm_bench.hip` times them against hipBLAS/rocBLAS on Strata's shapes | n/a (new code) |
| 0002 | `Gemm::f16` on gfx906 takes them for products of 1024+ rows of X (the dense projections of long prompt chunks): `STRATA_GFX906_GEMM=1` FP16, `=2` W8A8, `=0` rocBLAS | no |
| 0003 | FP16 kernel: 128 x 256 tile, grouped tile order | yes against 0002 |
| 0004 | FP16 kernel: 128 x 128 tile at two waves per SIMD (123 VGPRs); also products of 512-1023 columns when K is not a multiple of 1024 | yes against 0002/0003 |
| 0005 | QSA prompt attention on tiles of 4 queries that read the union of their selections once (`qsa_tile_gfx906.hip.h`, int8 Q.K on v_dot4, FP16 P.V on v_dot2, online softmax in FP32), chunks of 1024+ queries; `STRATA_GFX906_QSA_TILE=0` turns it off | no |
| 0006 | `STRATA_GFX906_GEMM=2` (W8A8) becomes the default after the long-document QA check | no |

**Defaults now:** W8A8 dense GEMMs (mode 2) + the tiled QSA attention, both only for prompt chunks of 1024+ tokens.
`STRATA_GFX906_GEMM=1` gives the FP16 kernel (error 1e-6 per product against rocBLAS), `=0` rocBLAS;
`STRATA_GFX906_QSA_TILE=0` the per-query decode attention. Decode and prompts under 1024 tokens keep their bits.

**Microbenchmark** (dominant shapes, median of 5 batches): rocBLAS 10.0-11.5 TFLOPS; own FP16 kernel 14.3-20.0 TFLOPS
(**x1.39-1.76**, 0004); own W8A8 kernel 26.6-29.4 TOPS (**x2.5-2.6** including the activation quantization).

**Engine, bench mode, prompt tok/s** (`--kv int8`, 16 new tokens, 2 interleaved runs per arm, same binary, arms differ
only by the two switches; `logs/chain4.txt`):

| Model, prompt | everything off (rocBLAS, decode attention) | GEMM 1 (FP16) | GEMM 1 + tile | GEMM 2 (W8A8) | **GEMM 2 + tile (default)** |
|---|---|---|---|---|---|
| Flash-Next Q2_0, 4K | 563, 562 | 655, 651 (+16 %) | 702, 702 (+25 %) | 702, 701 (+25 %) | **760, 761 (+35 %)** |
| Flash-Next Q2_0, 32K | 615, 617 | 725, 723 (+18 %) | 780, 779 (+27 %) | 799, 799 (+30 %) | **869, 865 (+41 %)** |
| Qwen4 GSQ-RCO IQ2_S, 4K | 1039, 1031 | 1156, 1159 (+12 %) | 1256, 1257 (+21 %) | 1306, 1301 (+26 %) | **1431, 1426 (+38 %)** |
| Qwen4 GSQ-RCO IQ2_S, 32K | 1099, 1105 | 1247, 1247 (+13 %) | 1355, 1352 (+23 %) | 1406, 1405 (+28 %) | **1544, 1532 (+40 %)** |
| any model, 512-token prompt | unchanged by construction (nothing new below 1024 rows / queries) | | | | |

Qwen4 UD-IQ4_XS was measured with 0002 only (4K: 1034, 1037 -> mode 1 1090, 1097 -> mode 2 1279, 1274). The RTX 3060
reference of the brief is about 2x on Flash-Next prompts (418 / 882 / 981 tok/s at 512 / 4K / 32K in its server
protocol); the defaults now close about 40 % of that gap at 4K and 32K (bench mode here, server protocol not rerun).

**Quality** (`longqa.py`: real English text of 8K and 16K tokens with 10 planted facts, 20 questions, temperature 0;
`longqa_cmp.py`: accuracy and the KL of the first answer token's top-20 distribution against the everything-off run;
the "noise" rows are the same everything-off configuration run again):

| Arm | Flash-Next Q2_0: accuracy, mean KL (max) | Qwen4 IQ2_S: accuracy, mean KL (max) |
|---|---|---|
| everything off, again (noise) | 20/20, 0.0024 (0.008); a third run: 0.0032 (0.013) | 20/20, 0.153 (0.69); a third run: 0.137 (1.53) |
| GEMM 1 (FP16) | 20/20, 0.0035 (0.014) | 20/20, 0.507 (6.55) |
| GEMM 2 (W8A8) | 20/20, 0.0051 (0.028) | 20/20, 0.254 (2.68) |
| GEMM 2 + tile (default) | 20/20, 0.0039 (0.021) | 20/20, 0.516 (6.56) |

All arms answer every question. On Flash-Next the KL of every new path (0.0035-0.0051) is within 1.6x of the KL between
two runs of the unchanged engine (0.0024-0.0032). On IQ2_S the run-to-run noise is large (the server's runs are not
deterministic: MTP drafting and the CPU expert share vary with timing; taking the other everything-off runs as the
reference, the KL between them ranges 0.09-0.41) and one question moves a lot (KL 6.6) under the FP16 mode and under
W8A8 + tile alike, the same way, while W8A8 alone gives 0.254: a sensitive question, not a systematic loss (its answer
stays right). On that evidence W8A8 + tile is the default (0006); both keep their switches. A larger evaluation
(reasoning, code) is the open item before calling the int8 prompt path lossless enough for every use.

**Final defaults against everything off** (`logs/chain5.txt`, same binary `bins/*.f6` / `*.g6` = HEAD, bench mode):
Flash-Next Q2_0 4K 566, 568 -> 760, 762 tok/s (+34 %); Qwen4 IQ2_S 4K 1036, 1039 -> 1433, 1443 (+38 %); 512-token
prompts unchanged (Flash 251 -> 251, IQ2_S 568 -> 567, same output tokens); decode window hashes with the defaults
`8ba27ecc`, as with everything off. One of the two Flash 4K default runs produced other 16 greedy tokens than the other
(`725f5048` vs `fee040d2`; all four chain4 runs of the same arm gave `fee040d2`): bench mode with MTP is not strictly
deterministic run to run, the everything-off arm happened to repeat.

# 1. The GEMM shapes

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

About 14.7 TFLOP per 4K prompt on Qwen4 and 30 TFLOP on Flash-Next (about 3.2 s of the 7.3 s Flash 4K prompt at
rocBLAS's ~9.5-11 TFLOPS).

# 2. The GEMM kernels (`gfx906_gemm.hip.h`)

- 256 threads (4 waves) per workgroup, 16 x 16 threads, each owning TM x TN outputs as 4 x 4 blocks 64 rows / columns
  apart. FP16 (0004): 8 x 8 outputs, a 128 x 128 tile, one register set of fragments, 123 VGPRs: **two waves per SIMD**.
  W8A8: 8 x 8, 128 x 128, 140 VGPRs (one wave per SIMD).
- K in steps of 32 FP16 (or 64 int8) values. LDS holds both tiles as [k-pair][row] dwords (a half2 of two consecutive K, or
  four int8), double buffered (32 KB), one barrier per step; the next step's global loads (16-byte, half a wave on 32
  consecutive rows of one k-chunk: conflict-free LDS stores) are issued before the current step's math.
- A thread reads 4 rows of one k-pair with one `ds_read_b128`, so every `v_dot2_f32_f16` / `v_dot4_i32_i8` takes a whole
  register of each operand.
- FP16: each output is one FP32 chain of v_dot2 over K in order: deterministic, relative RMS error 1e-6 against rocBLAS;
  0002, 0003 and 0004 give the same bits (checked with teacher-forced window hashes).
- W8A8: X and W rounded to int8 with one scale per row (symmetric, amax / 127), int32 sums over all of K (|sum| < 2^31 up
  to K = 133 000), scaled once at the end; relative RMS 5.5e-3 per product on uniform random data. The weight is
  quantized from the FP16 dequantization scratch at every product, the activations in slices of 16 MiB. A variant with
  scales per 64-value block (`KB = 64`) is in the header: 16.6-19.1 TOPS (x1.5-1.8), not wired into the engine.

## Microbenchmark (`engine/bench/gfx906_pgemm_bench.hip`; `logs/bench_v3.txt`, `bench_v5.txt`, `bench_v6.txt`)

Radeon VII, sclk 1546-1801 MHz under load (the 250 W cap clips the largest shapes), Tj up to 102 C. TFLOPS (TOPS for
W8A8), rocBLAS re-measured in each run:

| Shape N x T x K | rocBLAS | FP16 0002 (256x128) | FP16 0003 (128x256, grouped) | **FP16 0004 (128x128, 2 waves)** | W8A8 128x128 (+ X quantization) |
|---|---:|---:|---:|---:|---:|
| 8192 x 4095 x 2048 | 11.1 | 13.87 (x1.26) | 15.01 (x1.36) | **17.13 (x1.54)** | 27.90 (x2.49) |
| 2048 x 4095 x 4096 | 10.2 | 12.73 (x1.27) | 13.80 (x1.37) | **14.31 (x1.41)** | 26.65 (x2.50) |
| 4096 x 4095 x 2048 | 11.0 | 13.67 (x1.25) | 14.82 (x1.36) | **15.24 (x1.39)** | 27.70 (x2.47) |
| 256 x 2048 x 8192 | 6.9 | 4.04 (x0.58) | 4.49 (x0.64) | 6.38 (x0.92) | 9.50 (x1.15) |
| 8192 x 4095 x 256 | 10.7 | 13.23 (x1.24) | 11.94 (x1.12) | **17.31 (x1.61)** | 20.32 (x1.86) |
| 512 x 4095 x 2048 | 9.1 | 7.45 (x0.82) | 8.15 (x0.90) | 5.10 (x0.56) | 21.53 (x2.08) |
| 10240 x 4095 x 2560 | 11.3 | 14.45 (x1.29) | 15.87 (x1.42) | **19.69 (x1.74)** | 29.36 (x2.58) |
| 6144 x 4095 x 2560 | 11.5 | 14.74 (x1.29) | 16.13 (x1.41) | **19.43 (x1.69)** | 29.23 (x2.51) |
| 2560 x 4095 x 6144 | 10.3 | 13.24 (x1.30) | 14.63 (x1.43) | **16.24 (x1.58)** | 27.85 (x2.62) |
| 12288 x 4095 x 2560 | 11.3 | 14.63 (x1.31) | 16.05 (x1.43) | **19.68 (x1.74)** | 29.31 (x2.58) |
| 10240 x 4095 x 320 | 11.2 | 14.26 (x1.28) | 15.58 (x1.40) | **19.13 (x1.70)** | 23.31 (x2.06) |
| 640 x 4095 x 2560 | 10.1 | 10.41 (x1.04) | 11.53 (x1.15) | **16.50 (x1.63)** | 27.18 (x2.70) |
| 512 x 4095 x 2560 | 9.6 | 8.34 (x0.87) | 9.33 (x0.97) | **14.60 (x1.52)** | 21.95 (x2.30) |
| 320 x 1638 x 10240 | 7.3 | 4.13 (x0.57) | 4.68 (x0.64) | 7.44 (x1.01) | 17.68 (x2.00) |
| 8192 x 8192 x 8192 | 10.7 | 14.31 (x1.34) | 15.88 (x1.49) | **17.82 (x1.66)** | 29.82 (x2.76) |

The engine keeps rocBLAS for the FP16 mode where it is faster: N < 512, and N < 1024 when K is a multiple of 1024
(`STRATA_GFX906_GEMM_MIN_N`). The W8A8 mode takes every product of 1024+ rows.

## Where the FP16 kernel's time went

- `bench/bankbench.hip`: dependent-free `v_dot2_f32_f16`, `v_dot4_i32_i8`, `v_fma_f32`, `v_pk_fma_f16` run at 91-93 % of one
  instruction per 4 clocks per SIMD, with or without operands in the same VGPR bank: v_dot2 is full rate on gfx906
  (27.6 TFLOPS at 1801 MHz) and there are no bank penalties.
- 0002 (one wave per SIMD, 240 VGPRs) and the W8A8 kernel issued the same dot instructions per second (53 % of peak):
  a structural limit, not the instruction. A grouped tile order (0003) gave +8-10 % (W tiles re-read from L2 instead of
  HBM). The step that mattered was occupancy (0004): with one fragment register set the 8 x 8 tile fits 123 VGPRs, two
  waves share each SIMD and hide each other's LDS and barrier waits: 17-20 TFLOPS (62-71 % of peak) on the wide shapes.

# 3. GEMM engine results and parity (first round, 0002-0003)

`logs/chain1.txt`, `chain2.txt`, `chain3.txt` (same harness as the summary table):

| Model, prompt | rocBLAS | FP16 0002 | FP16 0003 | W8A8 |
|---|---|---|---|---|
| Flash-Next Q2_0, 4K | 563, 566 | 600, 600 | 616, 615 | 704, 703 |
| Flash-Next Q2_0, 32K | 616, 617 | 664, 664 | 681 | 800, 800 |
| Qwen4 IQ2_S, 4K | 1035, 1042 | 1096, 1096 | 1100, 1101 | 1290, 1302 |
| Qwen4 IQ2_S, 32K | 1107, 1109 | 1173, 1174 | 1186 | 1407, 1409 |
| Qwen4 UD-IQ4_XS, 4K | 1034, 1037 | 1090, 1097 | - | 1279, 1274 |

- **Decode: bitwise.** 62-token prompt, 256 tokens, `--deterministic --spec-follow follow_iq2s.tok --window-hashes`, IQ2_S:
  `8ba27ecc` with every GEMM mode (no decode product reaches 1024 rows) and with the final defaults (W8A8 + tile: `8ba27ecc`).
- **Prompt: not bitwise.** Teacher-forced argmax agreement over 64 tokens after the 4K prompt against everything off
  (`whcmp.py`):

| Arm | Flash-Next Q2_0 | Qwen4 IQ2_S |
|---|---|---|
| GEMM 1 (FP16) | 59/66 | 49/65 |
| GEMM 2 (W8A8) | 55/66 | 48/66 |
| tile attention alone | 58/66 | 47/66 |
| GEMM 2 + tile | 54/66 | 46/66 |
| GEMM 2 vs GEMM 1 | 59/66 | 51/65 |

  These synthetic code prompts are near-tied (phase 3: `--kv int8` alone moved the same IQ2_S prompt to 49/65); a pure
  change of the FP32 summation order (GEMM 1, 1e-6 per product) moves them as much as the int8 paths, so this metric
  cannot rank them. The long-document QA of the summary is the quality evidence.

# 4. QSA prompt attention

## Profile (before 0005)

Flash-Next Q2_0 32K prompt (`bench/prof.sh`: rocprofv3 `--kernel-trace`, `DEBUG_HIP_FORCE_GRAPH_QUEUES=1` serializes the
work: a ranking, not timings; `bench/ksum.py`; `logs/prof_m0.txt`, `logs/prof_m2.txt`):

| GPU time share | GEMM 0 (rocBLAS), 52.2 s | GEMM 2 (W8A8), 40.0 s |
|---|---:|---:|
| dense GEMMs | 45.6 % | 26.2 % + 2.6 % quantization + 0.5 % rocBLAS |
| int8 expert kernels | 25.0 % | 32.5 % |
| QSA attention (`attn_chunk_kernel` + merge) | 13.7 % (7.16 s) | 17.9 % (7.15 s) |
| QSA block scores / top-k | 3.0 % | 3.9 % |
| GDN recurrence | 7.5 % | 9.7 % |
| other | 4.1 % | 5.3 % |

## The tiled kernel (0005, `engine/src/kernels/cuda/qsa_tile_gfx906.hip.h`)

The prompt path ran the decode kernel once per query: one block per (64-cell chunk, KV head, query) over that query's
~2051 selected cells (QSA's top-k of 2048 cells + the tail), FP32 math on the INT8 KV cache, then a merge kernel.

- **Selections overlap less than hoped.** A recorded selection (`STRATA_QSA_DUMP`, Flash 32K, layer 5, the last 8191
  queries): the union of 4 consecutive queries' selections is 4021 cells (1.96x one query's 2051), of 8 queries 5655
  (2.76x). A tile of 4 reads 0.49x the K/V of the per-query kernel; a tile of 8 reads 0.34x but computes 2.76x the scores,
  most of them masked.
- `union_kernel`: one wave per tile of 4 queries merges their ascending id lists (wave-min, ballot) into one list of
  distinct cells, each packed with a 4-bit mask of the queries that selected it, into the caller's attention scratch (as
  many tiles at a time as fit).
- `tile_kernel`, per tile and KV head (4 queries x G heads: 48 rows on Flash-Next, 32 on Qwen4), 16 union cells per step:
  K codes and V (dequantized to FP16 pairs of consecutive cells) into LDS; S = Q.K^T on `v_dot4_i32_i8` with Q rounded
  to int8 per 64-value group (K's own per-64 scales), cells a query did not select at -inf; online softmax in FP32, 4
  threads per row; P (FP16) . V on `v_dot2_f32_f16`, FP32 sums. The next step's union entries, pool rows and K/V bytes
  are loaded during the current step's math. Under 32 KB of LDS and 128 / 125 VGPRs: two workgroups per CU.
- Microbenchmark (`engine/bench/gfx906_qsa_tile_bench.hip` on the recorded selection, random q / int8 K/V, `logs/qbench*.txt`):
  relative RMS 1.15e-3 against an FP32 reference (the decode kernel's math). Time for the 8191-query chunk, Flash
  geometry: first version 121-182 ms (one workgroup per CU, register spills), 130 ms at two workgroups per CU, **98 ms
  (12.0 us a query)** after padding the LDS rows of Q and K (a 256-byte stride put 16 rows' 16-byte reads in the same four
  banks); the union kernel is 9.4 ms of it. Qwen4 geometry (G = 8): 66 ms. A barrier that waits for LDS only (no
  `vmcnt(0)`) changed nothing. Still about 5x its arithmetic: the step is latency-bound (4 barriers per 16 cells).
- Engine: **+7-10 % prompt throughput** on top of either GEMM mode at 4K and 32K (summary table), the same answers in the
  long-document QA.
- **Kept for later:** tiles of 4 waste half of the score math on masked cells; a cell-ordered schedule (sort the tile's
  queries by selection similarity, or split the union into "shared by all" and "private" parts) and fewer barriers per
  step are the next steps; the GDN recurrence (10 %) is the next kernel.

# 5. Reproduce

- GEMM microbenchmark: `bench/build.sh` (toolchain container, CPU lock) then `bench/run.sh all . 150` (runtime image, GPU
  lock, sclk / power / Tj sampling); source also at `engine/bench/gfx906_pgemm_bench.hip`.
- QSA microbenchmark: record a selection with `STRATA_QSA_DUMP=... STRATA_QSA_DUMP_LAYER=5 STRATA_QSA_DUMP_STEPS=1`
  (`bench/q20_run.sh` with `EXTRA_ENV`), then `bench/qbuild.sh` (`engine/bench/gfx906_qsa_tile_bench.hip`).
- Engine A/B: `bench/chain4.sh` (all arms, 4K and 32K, parity), `bench/chain5.sh` (final defaults against everything off,
  512 / 4K, decode hashes); runners `bench/q20_run.sh`, `bench/ab_run.sh`.
- Quality: `bench/qa.sh NAME EXE q20|iq2 "ENV=..."` (own server on port 18045, `longqa.py` 8K + 16K) and
  `bench/longqa_cmp.py`; `bench/qachain1.sh`, `bench/qachain2.sh`; results in `qa/`.
- Builds: `bench/bstrata.sh q4lite|flash` (own ccache, `-j8`, cores 16-29, CPU lock). Binaries in `bins/`
  (`strata-flash.f6`, `strata.g6` = HEAD).
- Switches: `STRATA_GFX906_GEMM=0|1|2` (default 2), `STRATA_GFX906_GEMM_MIN_T` (1024), `STRATA_GFX906_GEMM_MIN_N` (512, FP16
  mode), `STRATA_GFX906_QSA_TILE=0|1` (default 1), `STRATA_GFX906_QSA_MIN_T` (1024).

# Not verified

- The RTX 3060 server protocol (`c3060.py`) with these builds: all speeds here are bench mode.
- Qwen4 UD-IQ4_XS with 0004-0006, DeepSeek, Flash-Next IQ3_S.
- Quality beyond the long-document QA (20 questions per model and arm, first-answer-token KL): no reasoning, code or
  multilingual evaluation of the W8A8 default.
- My q4_lite build is not bit-identical to the integration build (its log lists two more SM90-table switches,
  `Q4_D_PDL SMALL_UNR`; in one of my runs with `ab_run.sh`'s default `--kv q4_0` the UD-IQ4_XS prompt experts ran on
  the FP16 path where c25 used the int8 kernels; with `--kv int8` mine use them too):
  all A/B pairs here are within one binary, so the deltas hold, but absolute numbers can differ from the integrator's builds.
