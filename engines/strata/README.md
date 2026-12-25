# Strata patch series for gfx906

Base: the commit in `UPSTREAM` (Niko1221/Strata v0.2.31, engine 0.1.80). Apply with `git am patches/*.patch`, or build the image with `docker/strata-gfx906/build.sh`. `tools/check.sh --patches` verifies that the series applies.

"Bitwise" means identical `--deterministic --window-hashes` and identical text against the community image. Figures are tok/s on one card (P = Radeon Pro VII, R = Radeon VII), from interleaved A/B runs; details in `docs/`.

| Patch | Change | Measured effect | Bitwise | Switch |
|---|---|---|---|---|
| 0001 | Community build recipe (ML-gfx906 `v0.2.29.patch`) | builds on gfx906 | yes | - |
| 0002 | List the verify-window graph nodes on gfx906 | tooling | yes | `STRATA_VERIFY_NODES=1` |
| 0003 | One definition of `q4_opt_enabled()` (ODR fix: a relink could enable lossy paths) | correctness | yes | - |
| 0004 | MMVQ: two rows per wavefront, two wavefronts per block | decode 78.3 -> 83.8 (P) | yes | - |
| 0005 | Hyper-connection read: token groups for the staged down kernel | 83.6 -> 85.4 (P) | yes | - |
| 0006, 0007 | q4_lite exact paths and the compute-capability-9.0 defaults table on by default | 85.4 -> 90.6 (P) | yes | `STRATA_SM90_PERF=0` |
| 0008 | Hyper-connection up kernel reads each token's activations once | 89.7 -> 90.8 (P) | yes | - |
| 0009 | Register-split norm of the hyper-connection read by default | 90.4 -> 91.2 (P) | yes | - |
| 0010 | Router: S6 top-k kernel by default for the 256 x 8 shape | 91.0 -> 92.1 (P) | yes | - |
| 0011 | `STRATA_LFUSE` out of the default table | restores bitwise output with all experts resident | yes | - |
| 0012 | MMVQ Q6_K kernel (output head), four-wide lanes, 16-byte loads | 92.5 -> 94.2 (P) | yes | - |
| 0013 | MMVQ Q5_K kernel for 3+ columns | 94.4 -> 95.0 (P) | yes | - |
| 0014 | IQ2_XXS gate/up experts on the fused LDS kernel | IQ2_S 128.7 -> 133.7 (P) | yes | - |
| 0015 | Long-prompt BF16 GEMMs through FP16 (1024+ rows) | 32K prompt 751 -> 801-811 (P) | no | `STRATA_GFX906_BF16_VIA_F16=0` |
| 0016 | QSA attention: query swizzle and 12-head reduction with INT8 KV | Flash-Next 32K prompt 507 -> 533 (P) | yes | - |
| 0017 | Prefill: UD-IQ4_XS expert products on the int8 `v_dot4` kernels | prompt 195 / 628 / 807 -> 444 / 888 / 892 at 512 / 4K / 32K (P) | no | `STRATA_GFX906_I8_Q4K=0` |
| 0018 | Prefill: IQ2/IQ3 grid formats as the down of the int8 expert kernels | IQ2_S prompt 187 / 617 / 804 -> 503 / 886 / 932 (P) | no | `STRATA_GFX906_I8_IQDOWN=0` |
| 0019 | Prefill CPU share on gfx906 (rarely used experts computed on the CPU instead of copied over PCIe) | Flash-Next 512-token prompt 176 -> 260 (R) | no | `STRATA_PREFILL_CPU_SHARE=0` |
| 0020 | Fixed CPU-share fraction (0.65) | repeatable output for short prompts | - | `STRATA_GFX906_SHARE_FIXED=auto` |
| 0021 | Shared expert: seven launches per layer to two | graph nodes 1249 -> 1049 | yes | `STRATA_GFX906_SH_REUSE_Q8`, `_SH_GU`, `_SH_GATE` |
| 0022 | Router top-k and the all-resident expert plan in one launch | 1049 -> 1009 nodes | yes | `STRATA_GFX906_ROUTE_PLAN=0` |
| 0023 | QSA norm+RoPE and PLE post-ops in one launch each by default | 1009 -> 944 nodes | yes | `STRATA_NORM_ROPE=0`, `STRATA_DF_PLE=0` |
| 0024, 0025 | Hyper-connection read: norm, down and up in one launch | 944 -> 784 nodes, IQ2_S 135.0 -> 137.5 (R) | yes | `STRATA_GFX906_GR_ONE=0` |
| 0026 | Batch windows keep their rows themselves | 8 clients 131.2 -> 138.1 aggregate (R) | yes | `STRATA_BATCH_SELF_COMMIT=0` |
| 0027 | Own GEMM kernels: FP16 `v_dot2` and W8A8 `v_dot4`, with a microbenchmark | 1.36-1.43x and 2.5-2.6x rocBLAS | - | - |
| 0028-0030 | Dense prefill GEMMs on the own FP16 kernel; 128 x 128 tile at two waves per SIMD | 1.39-1.76x rocBLAS, prompt +6-10 % | no | `STRATA_GFX906_GEMM=0` |
| 0031 | Prompt QSA attention on tiles of 4 queries (int8 scores, FP16 values) | prompt +7-10 % | no | `STRATA_GFX906_QSA_TILE=0` |
| 0032 | W8A8 dense GEMMs by default for prompt chunks of 1024+ tokens | prompt +23-30 % over rocBLAS | no | `STRATA_GFX906_GEMM=1` (FP16) or `=0` |
| 0033 | Multi-column IQ4_XS GEMV with the activations in LDS | 192 -> 350 GB/s, IQ2_S 137.6 -> 140.1 (R) | yes | `STRATA_GFX906_IQ4XS_MC=0` |
| 0034 | Build fix: `STRATA_ENABLE_CUDA` forced before the first file that reads it. Without it a from-scratch build compiled the q4_lite geometry without `STRATA_Q4_OPT` (9 switches instead of 11, FP16 prompt path) | Qwen4 IQ2_S 4K prompt 575 -> 1181 tok/s for the image built by the recipe | - | - |
| 0035 | W8A8 GEMM at two waves per SIMD | 29 -> 38 TOPS; Flash-Next prompt 768 / 856 -> 806 / 905 at 4K / 32K (R) | same bits as 0032 | - |
| 0036 | int8 expert tiles at two blocks per CU | +1.3 % Flash-Next 4K prompt | yes | `STRATA_GFX906_I8B_SPLIT=0` |
| 0037 | Flash-Next builds: own GEMMs and tiled attention from 256 prompt rows | 512-token prompt 263 -> 347 tok/s (R, bench) | no | `STRATA_GFX906_GEMM_MIN_T`, `STRATA_GFX906_BF16_VIA_F16_MIN_T`, `STRATA_GFX906_QSA_MIN_T` |
| 0038 | int8 expert groups of a layer are no longer launched early: about 27 launches instead of 84 | expert phase of a 4K chunk 2036 -> 1662 ms (Flash-Next, R) | yes | `STRATA_I8_DEFER=0` |
| 0039 | Streamed experts go up on three copy streams | 6.9 -> 12.4 GB/s for 1.35 MB blobs; copy wait at 512 tokens 281 -> 36 ms | yes | `STRATA_PREFILL_COPY_STREAMS=1` |
| 0040 | GDN recurrence on the four-lane kernel | 457 -> 221 ms at 4K, 1824 -> 871 ms at 16K | yes | `STRATA_GDN_HEAD=0` |
| 0041 | Queued expert-cache fills on three streams | 1740 slots 335 -> 197 ms | same bytes | `STRATA_REFILL_STREAMS=1` |
| 0042 | Parked K/V copied by threads | parking 33K tokens 192 -> 112 ms | same bytes | `STRATA_PARK_HOST_MEMCPY=0` |
| 0043 | W8A8 GEMM split over K when its tiles do not fill the card | bench prompt 423 -> 466 / 942 -> 989 at 512 / 4K | yes | `STRATA_GFX906_GEMM_KSPLIT=0` |
| 0044 | Prefetch of the 64 likeliest experts of the next layer (short prompts) | server 512-token prompt 392 -> 398 | no | `STRATA_GFX906_PREFETCH=0` |
| 0045 | Fixed CPU-share fraction 0.65 -> 0.55 | server 512-token prompt 344 -> 392 | no | `STRATA_GFX906_SHARE_FIXED=0.65` |
| 0046 | Wide windows: int8 tile kernel for the dense products | 64-token window: dense stages about 108 -> 20 ms (R) | no | `STRATA_GFX906_WIDE_DENSE=0` |
| 0047 | Wide windows: hyper-connection read on tiles | 757 -> 183 us a read at 64 rows | no | `STRATA_GFX906_WIDE_HC=0` |
| 0048 | Wide windows: router and BF16 projections on tiles | router 10.0 -> 2.0 ms | no | `STRATA_GFX906_WIDE_ROUTER=0`, `STRATA_GFX906_WIDE_BF16=0` |
| 0049 | A wide window opens only once a copy has held; prompts stay on narrow windows | new text keeps its exact output | - | `STRATA_LOOKUP_HOLD` |
| 0050 | 64-row windows by default in the q4_lite build | enables 0046-0049 | - | `-DSTRATA_WINDOW_MAX_T=8` |
| 0051 | 32 or 64 rows by accepted tokens per ms, not by one cold window | short edits on UD-IQ4_XS +8 to +30 % | - | `STRATA_LOOKUP_WIDE_RATE=0` |
| 0052 | Dense products with int8 weights kept in VRAM, one-pass activations | IQ2_S, with 0053: 4K 1710 -> 1882, 16K 1848 -> 2010 (server) | yes | `STRATA_GFX906_PREP=0`, `STRATA_GFX906_W8_CACHE_MIB=0` |
| 0053 | The shared expert's gate product on a dot kernel | see 0052 | no | `STRATA_GFX906_GATE_DOT=0` |
| 0054 | Expert groups as W8A8 products with one scale a row | IQ2_S 4K 1876 -> 2168, 16K 2009 -> 2336 (server) | no | `STRATA_GFX906_EXPERT_W8=0` |
| 0055 | Faster int8 form of dense weights | IQ4_XS weights 49 -> 3 ms a chunk | yes | `STRATA_DEQUANT_WIDE=0` |
| 0056 | Sparse-attention union with a bitmap | 179 -> 10 ms at 16K | yes | `STRATA_GFX906_QSA_UNION=0` |
| 0057 | Two blocks per workgroup in the experts' down product | +0.7 % at 16K | yes | `STRATA_GFX906_W8_DOWN_TILES=1` |
| 0058 | Borrowed expert slots restored from free VRAM | 157 -> 10 ms at 4K, 250 -> 104 ms at 16K | yes | `STRATA_GFX906_SHADOW_MIB=0` |
| 0059 | int8 rows padded by 256 bytes; the two-wave dense kernel for every shape | prompts +3-4 % on IQ2_S and UD-IQ4_XS | yes | `STRATA_GFX906_ROW_PAD=0` |
| 0060 | One weight tile a block again in the experts' down product (takes back 0057) | IQ2_S 16K 6764 -> 6710 ms (bench) | yes | `STRATA_GFX906_W8_DOWN_TILES=2` |
| 0061 | A 96-slot staging ring for Qwen4 when most experts are in VRAM | +0.3 to +2.5 % | yes | `STRATA_PREFILL_RING=384` |
| 0062 | Batch slots: one launch per stage for all conversations | with 0063: 16 users 194 -> 322 tok/s in total | yes (deterministic texts) | `STRATA_GFX906_BATCH_ROWS=0` |
| 0063 | Batch slots: faster admissions, copies on the card, parallel branches | see 0062 | yes (deterministic texts) | see the patch |
| 0064 | Short prompts (256-1023 tokens) on the int8 kernels, off by default | first token of 572 tokens 775 -> 482 ms | no | `STRATA_GFX906_SHORT_INT8=1` turns it on |
| 0065 | Hyper-connection read of 1-4 rows laid out for bytes in flight | IQ2_S forced text 146.5 -> 157.2 tok/s | no | `STRATA_GFX906_NARROW_HC=0` |
| 0066 | Dense products and output head of 1-4 rows | forced text 157.2 -> 164.3; with 0065, new text on the server 127 -> 145 | no | `STRATA_GFX906_NARROW_DENSE=0` |
| 0067 | Prompts of several conversations read in one chunk, off by default | 16 agents 156 -> 254 tok/s in total, worst wait 16.4 -> 6.1 s | same state on the same kernels | `STRATA_COALESCE_PREFILL=16` turns it on |

Patch 0067 is described in `docs/report-phase14-gfx906.md`.

Patches 0064-0066 are described in `docs/report-phase13-gfx906.md`. The messages of 0065 and 0066 say that only the order of the sums changes; that is wrong, see the correction in that report. Their effect on quality is being tested.

Patches 0062-0063 are described in `docs/report-phase12-gfx906.md`.

Patches 0052-0061 are described in `docs/report-phase11-gfx906.md`.

Patches 0046-0051 are described in `docs/report-phase10-gfx906.md`; the idea and the engine plumbing of wide windows are upstream's (pull requests 8211 by Zachary Blasczyk and 8149 by RubenTorney).

Patches 0038-0045 are described in `docs/report-phase9-gfx906.md`.

A correctly built Qwen4 engine prints "11 exact speed switches" and "prompt kernels: every chunk runs 40 of 40 layers on the int8 kernels" at start-up.

Quality of the non-bitwise prompt paths: long-document QA (8K and 17K tokens, 20 questions) 20/20, KL of the first answer token inside the image's run-to-run noise; GSM8K 0.95 and HumanEval 0.927 on the small set.

Suggested order for upstream review: 0003 (bug fix), then the bitwise decode patches (0004, 0005, 0008-0014, 0016, 0021-0026, 0033), then the default changes (0006, 0007, 0011), then the prompt paths with their switches. 0034 is a build fix for the gfx906 CMake path and can go first.
