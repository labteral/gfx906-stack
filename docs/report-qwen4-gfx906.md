---
title: "Qwen4-35B-A3B on AMD Radeon Pro VII (gfx906) with Strata: profiling, A/B and optimizations"
date: "2026-12-17"
lang: en
---

# Executive summary

[1 Jan · Adaptive uploads during decode](qwen4-promote328.md) tests reuse of file buffers while copies are pending. With a simulated delayed read, even a 96-expert round can lose its first source after three layer changes. The optional patch trades host buffers for correct copies. It leaves the all-resident speed figures unchanged.

[1 Jan · Prompt expert transfers](qwen4-issue326.md) tests the prompt ring with three copy streams, skipped experts and an issuer thread. A reversible patch checks submission errors and stops consumers waiting for events that will never arrive. The evidence comes from host tests.

[1 Jan · Reusing expert copies in VRAM](qwen4-shadow325.md) reproduces three incorrect restores after simulated partial writes. The optional patch rejects eight injected errors. Device validation is pending.

[31 Dec · Checking long continuations](qwen4-windows322.md) reproduces a stale diagnostic hash under an injected copy error. The optional CLI patch rejects the error. This leaves the historical measurements unchanged.

[31 Dec · Measuring delays with and without CPU experts](qwen4-wait316.md) adds an optional serial diagnostic. The tests so far cover compilation and synthetic records.

[30 Dec · Lane exchanges](qwen4-hcf266.md) and [Q8 packing](qwen4-hcq262.md) are separate offline trials for the hyper-connection reader. The device measurements below predate both changes.

[30 Dec · Verifying three positions without repeating the last input](qwen4-hc235.md)

[30 Dec · Temporary memory ownership in the narrow and wide HIP paths](qwen4-pools234.md)

[29 Dec · Q6_K verifier head across six widths, two paired schedules and the alignment check on 135,168 reads](qwen4-pair163.md)

[29 Dec · Bound the two staged expert launches by the available transfer slots](qwen4-staged154.md)

[29 Dec · Read-only vocabulary head with independent CPU and HIP checks](qwen4-head.md)

[29 Dec · Two verifier diagnostics corrected and checked in both builds](qwen4-head.md#two-independent-verifier-diagnostics)

[29 Dec · Full HIP compilation and host launch checks for the optional narrow kernels](qwen4-hip.md)

[28 Dec · Experimental Strata refill synchronization on Radeon VII](#experimental-queued-refills-on-radeon-vii-28-dec)

Goal: understand where the time goes in a speculative decoding round (MTP, `--spec 4`) and in the prefill of Qwen4-35B-A3B (UD-IQ4_XS) on a Radeon Pro VII (gfx906) with Strata, and improve it with configuration and code changes, always with verified output parity.

Main result (same 62-token prompt and 256 generated tokens of the standard arm, greedy output bit-for-bit identical across all arms of the table):

| Configuration | Decode tok/s (median) | n | Range | GPU wait per round (ms) | Parity |
|---|---:|---:|---|---:|---|
| Image `v0.2.31-rocm-10.1` (baseline) | 78.4 | 4 | 78.1 - 78.7 | 23.2 | reference |
| Image + `STRATA_SM90_PERF=1` (no rebuild) | 83.4 | 4 | 83.3 - 84.0 | 20.9 | identical (window hashes) |
| Image + `STRATA_SM90_PERF=1 STRATA_HIP_ROUTER_FAST=1` | 84.2 | 4 | 83.8 - 84.5 | 20.6 | identical |
| Own build with the 5 performance commits | 90.8 | 4 | 90.7 - 90.9 | 18.7 | identical |
| Same, clean build from the final commit | 90.5 | 3 | 90.2 - 90.6 | 18.8 | identical |
| Own build + `STRATA_HIP_ROUTER_FAST=1` | 91.5 | 4 | 91.4 - 91.9 | 18.4 | identical |

- Decode: +15.6 % (clean build) to +16.7 % (with `STRATA_HIP_ROUTER_FAST=1`) over the image, without changing a single bit of the output.
- Without rebuilding, with environment variables only: +7.4 %.
- 32K-token prefill: 426 -> 764 tok/s (+79 %) with `--prefill auto:16384` alone; 836 tok/s with the lossy int8 mode (`STRATA_Q4_ARCH=1`, opt-in).
- Panel of 6 chat prompts (512 tokens, no thinking, `--serve` mode, warm engine): median 95-98 tok/s (image) -> 105-112 tok/s (own build). The 2x RTX 3060 production reference is a 124 tok/s median (different harness: HTTP server; not directly comparable).

Findings worth taking upstream:

1. **ODR violation in `q4_opt.hpp`** in the gfx906 build: `q4_opt_enabled()` has two different bodies (HIP vs plain C++ units); which one wins depends on link order. A simple re-link of the same code enabled lossy paths (int8 in the prompt, fast router) and changed the generated text. Fixed.
2. **Dispatch pathology on gfx906**: a grid of about 2048 one-row wavefronts in 256-thread blocks takes 3-6x longer than its neighbours (for example, GEMV Q8_0 4096->2048: 49 us with any number of columns; 2560 rows: 12 us). It affects out-proj and the shared expert's down (80 calls per window). Fixed with another layout (bit-exact).
3. **HIP reports gfx906 as compute capability 9.0**, so the Hopper defaults table (`nv_defaults.cpp`) is already reachable on this card with `STRATA_SM90_PERF=1`; every switch in that table is bit-exact on gfx906 and together they give +6 %. Enabled by default on gfx906.

# Environment and exact versions

| Item | Value |
|---|---|
| Machine | Proxmox VM, Ubuntu 26.04.1 LTS, kernel 7.0.0-48-generic, 30 vCPU Xeon E5-2697 v4, 157 GiB RAM |
| GPU | AMD Radeon Pro VII, gfx906:sramecc+:xnack-, 60 CU, 16 GB HBM2, max sclk 1700 MHz, mclk 1000 MHz, power cap 190 W, PCIe link 16 GT/s x16 (H2D measured by Strata: 12.6-13.0 GB/s) |
| Reference image | `mixa3607/strata-gfx906:v0.2.31-rocm-10.1` (sha256:36d31f7e1940...), q4_lite engine 0.1.80, `build_id` 53f58154dc32c889d34be7ccd2a0985fc4fa97c7 |
| Strata source | github.com/Niko1221/Strata, tag `v0.2.31` = commit `53f58154dc32c889d34be7ccd2a0985fc4fa97c7` |
| Recipe | github.com/mixa3607/ML-gfx906 commit `bf16498143084e05d4fc519a8746009535590918`, `strata/build-context/patch/v0.2.29.patch` (the one the workflow uses for v0.2.31), empty `CMAKE_HIP_FLAGS` |
| Build base | `mixa3607/rocm-gfx906:10.1-complete` (sha256:b1d72163863a...), HIP 7.16.26385, AMD clang 24.0.0git; local image `local/strata-gfx906-build:rocm10.1` = base + cmake/ninja/ccache |
| CMake configuration | the recipe's one for q4_lite: `-DSTRATA_HIP_GFX906=ON -DSTRATA_ENABLE_HIP=OFF -DSTRATA_BUILD_INKLING=OFF -DSTRATA_BUILD_HY4=OFF -DSTRATA_GEOMETRY=q4_lite -DSTRATA_BUILD_TESTS=OFF -DSTRATA_PORTABLE=ON -DCMAKE_HIP_ARCHITECTURES=gfx906`, target `strata` |
| Model | Qwen4-35B-A3B (arch `qwen4exp`): 40 layers (30 GDN + 10 QSA), 256 experts, **top-8** per token (the GGUF says `expert_used_count = 8`; measured: 31.7 routed entries per layer in windows of 3.97 tokens), 4 hyper-connections of rank 256, PLE; `trunk40.gguf` UD-IQ4_XS (gate/up experts IQ4_XS, down Q4_K: 1 703 936 B per expert), Q6_K head (417 MB), native MTP Q5_K |
| Standard arm | `--pack ... --native trunk40.gguf --ple-gguf ...PLE-Q4.gguf --ple-io ram --expert-profile qwen4_strp_ranks.bin --expert-cache auto --max-context 262144 --kv q4_0 --spec 4 --prefill 2048 --max-new 256 --gpu 0 --kv-grow --mtp .../mtp` |

Code and artifacts (`<BUILD_DIR>` is the build directory with the Strata trees and binaries; `<WORK_DIR>` is the bench working directory mounted as `/work` in the containers):

- Working tree: `<BUILD_DIR>/src` (worktree of `strata-src`, detached branch with 7 commits on top of `v0.2.31`); clean verification tree: `<BUILD_DIR>/final-src`, build in `<BUILD_DIR>/build-final/strata`.
- Patches: `engines/strata/patches/0001..0007-*.patch` (`git format-patch 53f58154d..7d4baf118`). No push or PR has been made.
- Binaries: `<BUILD_DIR>/strata.base` (unchanged source), `strata.c6` and `strata.final` (final commit).
- Harnesses: `bench/ab_run.sh` (one run; records tok/s, acceptance, GPU wait, output hash, temperature, power and sclk sampled every 250 ms), `matrix.sh` (interleaved arms + parity with `--spec-follow`/`--window-hashes`), `serve_run.sh` and `serve_chat.sh` (`--serve` mode), `whcmp.py` (argmax agreement between window-hash files), `mkprompt.py`/`mkchat.py` (tokenization with Strata's reference tokenizer). Logs in `<WORK_DIR>/logs/{ab,serve,mmvq}`.

# Methodology

- One run = a fresh engine process (load ~15 s, warm page cache). Interleaved arms (A, B, C, A, B, C...), 2-4 repetitions per arm; the median and the range are given. The noise between repetitions of the same arm was +-0.3 % in decode.
- GPU without other jobs; no service of the VM touched. During each run the edge and junction temperature, mean power and maximum sclk were recorded: sclk always 1700 MHz, edge 43-73 °C, junction up to 76 °C. No power profile was changed. There were no GPU hangs.
- Parity: (1) hash of the generated text (`out=`), (2) `--spec-follow` (forced continuation) + `--window-hashes` + `--adapt-every 0`: 64-bit hash of the final residual per window and argmax per position; "identical" means a window-hash file byte-for-byte identical to the baseline's (`de20e2c6`). For lossy changes the per-position argmax agreement with the baseline is given.
- Beware of `--serve` mode: the adaptive expert tier is filled asynchronously and CPU and GPU round differently, so in `--serve` the text can vary between runs even with the same binary; that is why the parity A/Bs were done in bench mode (not serve), where the text is deterministic.

# Reproduced baseline

- Image: 78.2-78.7 tok/s, acceptance 0.622, 2.85 tokens/round, 91 rounds, "wait for rings" 23.1-23.3 ms/round, CPU pool 2.9 ms, MTP 4.0-4.5 ms. It matches the previous measurement (78.2).
- The earlier 69.7 tok/s was with `--stats`, which costs time (with the final build: 88.9 with `--stats` versus 90.6 without it).
- Build from source (v0.2.31 + v0.2.29.patch, same options): 78.5-78.6 tok/s, same text (hash `46c2b399`) and identical window hashes. The binary is not byte-for-byte identical (same size, 31 973 864 B; build paths and code objects differ), but it behaves the same.

# Breakdown of a decode round

## Where the time goes (internal profiler)

Tool: `STRATA_VERIFY_PROFILE=1 STRATA_DECODE_TIMING=1` with `--serve` (GPU timestamps inside the captured graph; on gfx906 it uses `wall_clock64()` at 25 MHz). `rocprofv3 --kernel-trace` hangs with the engine (the async handler waits for signals while the kernels wait for host rings) and `--no-capture` requires `--no-pool`, which in turn disables speculation; the internal timestamps are the only reliable view of the real graph. They add about 5 ms per window (31.2 versus 26.1 ms of unprofiled verify), so the absolute figures are ~20 % higher than the real ones; the relative shares are valid.

A 4-token verify window is a HIP graph with **1919 kernel nodes** in the image and **1648** in the final build (`STRATA_VERIFY_NODES=1`, enabled for gfx906 in commit 0002).

Share per stage (ms per window, profiled, warm engine, 40 layers summed):

| Stage | Image | Final build | Bytes read per window (T=4) | Floor at 833 GB/s | % of bandwidth (final) |
|---|---:|---:|---:|---:|---:|
| VRAM-resident experts (gate/up + down) | 4.49 | 4.24 | 1.37 GB (20.1 distinct experts/layer x 1.70 MB x 40) | 1.64 | 39 % |
| Hyper-connection read (norm + down + up, 2 per layer) | 6.24 | 5.67 | 0.68 GB (BF16 weights, 16.98 MB/layer) | 0.82 | 14 % |
| GDN projections (qkv, gate z, a/b, conv) | 3.59 | 2.69 | 0.53 GB | 0.64 | 24 % |
| QSA projections + KV/index | 2.10 | 0.74 | 0.23 GB | 0.27 | 37 % |
| Out-proj (GDN and QSA) | 2.59 | 1.06 | 0.36 GB | 0.43 | 40 % |
| Shared expert + quantization | 3.48 | 1.71 | 0.13 GB | 0.16 | 9 % |
| Router (projection + top-k) | 1.62 | 1.54 | 0.04 GB | 0.05 | 3 % |
| Q6_K head (248 320 x 2048) | 1.98 | 1.68 | 0.42 GB | 0.50 | 30 % |
| GDN recurrence | 0.62 | 0.78 | 0.13 GB (f32 state read and written) | 0.15 | 19 % |
| QSA attention (scores, top-k, attention, gate) | 1.05 | 0.98 | negligible with short context | - | - |
| Plan + doorbell | 1.14 | 0.40 | - | - | - |
| Waits for host/CPU, PCIe group, copy + combine | 2.29 | 2.10 | - | - | - |
| **GPU total (profiled)** | **31.2** | **23.6** | **~3.9 GB** | **4.7** | **~20 %** |

Full unprofiled window (`STRATA_DECODE_TIMING=1`, requests 2 and 3 of `--serve`, warm engine):

| | Image | Final build |
|---|---:|---:|
| ms per window | 30.1 - 30.7 | 25.3 - 25.6 |
| verify (GPU wait + host per layer) | 26.1 (21.7 + 1.8-2.1) | 21.2 - 21.3 (17.3 + 1.7-1.9) |
| MTP draft | 3.5 - 3.8 | 3.4 - 3.5 |
| adaptive tier wait | 0.4 - 0.6 | 0.6 |

Cost of the full round by window width (`STRATA_SPEC_T_CYCLE=1,2,3,4 --spec-oracle`, ms/round including draft and pool) and distinct experts per layer (`STRATA_ROUTE_STATS=1`):

| Width T | Image | Final build | Distinct experts per layer |
|---|---:|---:|---:|
| 1 | 24.5 | 21.5 | 8.0 |
| 2 | 24.8 | 21.7 | 12.7 |
| 3 | 29.9 | 25.6 | 17.0 |
| 4 | 33.7 | 29.7 | 20.1 - 20.6 |

## Decode roofline

- Measured bandwidth: 833 GB/s (4 GiB read kernel; the datasheet figure is 1 TB/s). Small kernels: 2 MiB in 4.6 us (456 GB/s), 8 MiB in 11.2 us (750 GB/s).
- Launch cost in a HIP graph with serial dependencies: 1.3-1.8 us per kernel (own microbenchmark), that is about 2.5-3 ms per window just for the ~1650 kernels.
- Bytes per 4-token window: ~2.4 GB dense (attention/SSM, BF16 hyper-connections, router, shared expert, head, PLE) + 1.37 GB of experts + 0.13 GB of GDN state = ~3.9 GB -> floor of 4.7 ms at 833 GB/s. The MTP draft reads on the order of 0.6-0.7 GB more per round (estimate, not measured).
- Measured: ~21 ms of GPU per window (final) versus a 4.7 ms floor: **decoding runs at 20-22 % of the bandwidth**. With 2.85 tokens per round, the bandwidth ceiling would be above 400 tok/s; the real limit is latency: many small kernels (router, shared expert, norms, waits) that individually read very few bytes, and multi-column GEMV with poor efficiency on GCN.
- Even a 1-token window costs 21.5 ms with only 2.6 GB to read (3.1 ms floor): the fixed cost per window dominates.

# Prefill with long prompts

8K and 32K-token prompts built with Strata's reference tokenizer (`terminal/tools/strata_tokenizer.py`) over the repo's own documentation, in ChatML format (`<WORK_DIR>/prompt_{8k,16k,32k}.tok`). `STRATA_PREFILL_TIMING=1` gives the breakdown.

| Configuration | 8K tok/s | 32K tok/s | Output |
|---|---:|---:|---|
| Image, `--prefill 2048` (standard arm) | 431 | 426 | reference |
| Final build, `--prefill 2048` | 431 | 426 | identical to the image |
| Image, `--prefill 4096` | 567 | 561 | changes (different chunking) |
| Image, `--prefill 8192` / `auto` | - | 675 / 674 | changes |
| Image, `--prefill auto:16384` | 678 | 754 | changes (same as the final build with the same chunking) |
| Final build, `--prefill auto:16384` | 679 | 764 | identical to the image with the same chunking |
| Final build, `STRATA_Q4_ARCH=1` (int8 in experts, lossy), `--prefill 2048` | 761 | 742 | different |
| Same, `--prefill 4096` / `8192` | - | 797 / 836 | different |

Breakdown at 32K (GPU ms, `--prefill 2048`, 16 chunks, 76.8 s in total): FP16 experts = dequantization 9371 + gate/up GEMM 22047 + down GEMM 11120 = **42.5 s (55 %)**; hyper-connection read 8.4 s; QSA attention (FP32 kernel on gfx906) 6.5 s; GDN 6.0 s (recurrence 3.1 s); QSA projections 2.0 s; QSA selection 1.5 s; router + shared 1.9 s. 79 248 experts were streamed by DMA (about 135 GB over PCIe).

With `--prefill auto:16384` (2 chunks, 42.8 s): experts 11.8 s (28 %), hyper-connections 7.1 s, QSA attention 6.5 s (15 %), GDN 5.7 s; experts streamed 14 588. The larger chunking amortizes the streaming and the dequantization, and the expert GEMMs go to ~512 rows per expert.

Prefill roofline (compute): ~6.6 GFLOP per token (2 x ~3.3 G active parameters) plus attention. GEMM measured with hipBLAS on this card: HGEMM (FP16 accumulation) 20.1 TFLOPS at 8192^3; `GemmEx` FP16 -> FP32 10.4 TFLOPS; expert-like shapes (256 x 512 x 2048) 3.3 TFLOPS. With the 10.4 TFLOPS ceiling, 32K tokens (~220 TFLOP) would take ~21 s, ~1500 tok/s; with `auto:16384` we are at ~50 % of that ceiling and the expert GEMMs reach 5.6 TFLOPS, ~73 % of what hipBLAS gives at that shape. The remaining gap is the FP32 QSA attention (15 %) and the hyper-connections (17 %).

# A/B of switches and options without code changes

Image (unmodified binary), 2 interleaved repetitions per arm; parity with window hashes against the baseline.

| Arm | Decode tok/s | GPU wait (ms/round) | Parity | Verdict |
|---|---:|---:|---|---|
| control | 78.6 | 23.1 | - | - |
| `STRATA_Q4_ARCH=1` | 83.5 | 20.9 | identical | gain (enables the cc 9.0 table, see below) |
| `STRATA_HIP_ROUTER_FAST=1` | 79.1 | 22.9 | identical | +0.6 %, adds up well |
| `STRATA_GR_SPLIT=1` | 80.4 | 22.9 | 93.1 % argmax | small lossy gain; discarded |
| `STRATA_HC_Q8=1` | 84.0 | 23.0 | 84.9 % argmax | the GPU does not get faster; the gain comes from a different text with more acceptance; discarded |
| `STRATA_GR_V3=1`, `STRATA_HC_PERSIST=1`, `STRATA_GR_FUSED=1`, `STRATA_IQ_STAGE_GRID_MMVQ=1`, `STRATA_OLD_IQ_MMVQ=1` | 78.2 - 78.6 | 23.1 - 23.2 | identical | neutral |
| `STRATA_EXP_MODE=2` | 77.2 | 23.7 | identical | -1.6 % (the default mode 7 is better) |
| `STRATA_HC_SPLIT=0` | 76.4 | 23.9 | identical | -2.7 % (the default value is better) |
| `STRATA_GFX906_ATTN_QUERY_SWIZZLE=1` / `STRATA_GFX906_ATTN_REDUCE12=1` | 78.2 / 78.3 | 23.1 | 94.6 % argmax | no gain and not bit-exact here (the documentation says they are); discarded |
| `--spec 3` | 81.1 | 20.6 | different text | with forced text (`--spec-follow`): 68.0 versus 68.4 for `--spec 4`; 4 is kept |
| `--spec 5` | 81.2 | 25.6 | different text | with forced text: 65.3; 4 is kept |
| `--kv int8` | 74.5 | 23.7 | different text | slower |
| `--pool-workers 7` / `10` (14 by default) | 78.5 / 78.9 | 22.4 / 22.9 | identical | neutral |
| `--expert-cache 5000` (auto = 6077) | 68.6 | 24.1 | different text | much slower: the maximum automatic cache is the right choice |

The "Hopper" table (cc 9.0) enabled by `STRATA_Q4_ARCH=1` / `STRATA_SM90_PERF=1`, switch by switch on the binary with commits 0004-0006 (2 repetitions, all with identical window hashes):

| Switch | Decode tok/s | Delta |
|---|---:|---:|
| control | 85.4 | - |
| `STRATA_SIDE_MIXER=2` | 88.8 | +3.9 % |
| `STRATA_EXP_MODE=8` | 87.1 | +1.9 % |
| `STRATA_Q4_D_PDL=1 STRATA_SMALL_UNR=3` | 86.2 | +0.9 % |
| `STRATA_QFUSE=1` | 86.1 | +0.8 % |
| `STRATA_DEQUANT_SIDE=1`, `STRATA_LFUSE=1`, `STRATA_PLE_COMPACT=1 STRATA_PLE_COPY_STREAM=1`, `STRATA_Q80_ROWS1=1`, `STRATA_HC_UPMIX=1` | 85.5 - 85.9 | +0.1 to +0.6 % |
| all together (`STRATA_SM90_PERF=1`) | 90.7 | +6.2 % |

Recommendation without rebuilding (current image): `STRATA_SM90_PERF=1 STRATA_HIP_ROUTER_FAST=1` and `--prefill auto:16384` -> decode 78.4 -> 84.2 tok/s (bit-exact) and 32K prefill 426 -> 754 tok/s (the chunking changes the output slightly, like any change of chunk size).

# Build from source

- Recipe reproduced by hand (only the q4_lite engine, target `strata`) in `local/strata-gfx906-build:rocm10.1` with the trees in `<BUILD_DIR>` (script `bench/tools/build_q4lite.sh`; full build ~8 min with 30 threads, incremental 1-4 min). The full Docker image was not rebuilt, nor packaged with `package_engine.py`.
- Reproduction: same speed and the same text as the image (baseline section).
- The final build was redone from scratch in a clean worktree at commit `7d4baf118` (`<BUILD_DIR>/build-final/strata`): 90.5 tok/s, window hashes identical to the baseline.

# Code changes

Seven local commits on top of `v0.2.31` (`engines/strata/patches`); the first one is the recipe patch. Gains measured in interleaved arms with the same text and window hashes identical to the baseline.

| # | Commit | What it does | Decode tok/s (median) | Parity |
|---|---|---|---|---|
| 0001 | `77c8f433b` | ML-gfx906 v0.2.29 recipe patch | 78.3 (= image) | identical |
| 0002 | `a3ef4e244` | Verify graph node listing and launch probe also on gfx906 (diagnostics) | no effect | identical |
| 0003 | `bdd8ec821` | A single definition of `q4_opt_enabled()` on gfx906 (fixes the ODR violation) | 78.3 (= image) | identical |
| 0004 | `1c466f8f6` | gfx906 MMVQ: 2 rows per wavefront and 2 wavefronts per block; new `gfx906_mmvq_bench` | 78.3 -> 83.8 (+7.0 %) | identical |
| 0005 | `b3ff4a1d9` | Hyper-connection read: token groups in the "staged" down (`down_tg`) also on gfx906 | 83.6 -> 85.4 (+2.1 %) | identical |
| 0006 | `af5862758` | q4_lite: exact parts on by default on gfx906, lossy parts only with `STRATA_Q4_ARCH=1` | neutral alone (85.4 versus 85.6); enables `Q4_D_PDL`/`SMALL_UNR` from the table | identical |
| 0007 | `7d4baf118` | The cc 9.0 defaults table on by default on gfx906 (`STRATA_SM90_PERF=0` disables it) | 85.4 -> 90.6 (+6.2 %) | identical |
| | | **Total** | **78.4 -> 90.5-90.8 (+15.6 to +15.8 %)** | identical |

Details of the causes:

- **0003 (fix, high priority for upstream).** The gfx906 toolchain compiles the `.cu` files as HIP (`__HIPCC__`) and the `.cpp` files as plain C++ (without `__HIPCC__` or `STRATA_USE_HIP`). `q4_opt.hpp` defines `q4_opt_enabled()` inline with one body for HIP (off on gfx906 unless `STRATA_Q4_ARCH=1`) and another for CUDA (on unless `STRATA_Q4_OPT=0`). The linker keeps a single COMDAT copy chosen by object order; where the call is inlined, each unit uses its own body. Observed consequence: after an incremental re-link of the same code, the prompt switched to the int8 kernels (prefill 41 -> 98 tok/s on 62 tokens) and the text changed (hash `46c2b399` -> `c4b094db`, argmax 88 % equal). With the fix the behaviour no longer depends on link order and matches the published image.
- **0004.** `native_mmvq_wave_kernel` used one row per wavefront in 256-thread blocks. Microbenchmark (`gfx906_mmvq_bench`, cold weights) with an n_out sweep: with about 2048 wavefronts (n_out ~2048 with R=1, or n_out ~4096 with R=2 and 4 wavefronts per block) the kernel takes ~49 us with any number of columns, while 1792 or 2560 rows take 10-13 us. In addition, with 2-5 columns (the window's tokens) each row reloaded the activations. The kernel now takes R and WPB as template parameters; R=2/WPB=2 from 2 columns up and near n_out 2048 with 1 column (Q5_K/Q4_K keep R=1 with 5+ columns). Each row keeps its per-lane sum and its 64-lane butterfly: the 9 layouts give the same hashes. Times with 4 columns: 4096->2048 Q8_0 47.7 -> 23.9 us; 2048->8192 Q8_0 91.1 -> 39.8 us; 512->2048 Q8_0 47.6 -> 8.0 us; 2048->8192 Q5_K 60.3 -> 54.2 us; Q6_K head 2101 -> 1774 us. `STRATA_GFX906_MMVQ_LAYOUT=0` restores the previous launch.
- **0005.** The hyper-connection's "staged" down is 33 blocks of 8 rows (LR 256), fewer blocks than CUs. `down_tg()` (gridDim.y = tokens / group; each (row, token) pair is still summed by the same warp in the same order) was compiled only for CUDA. On gfx906: token pairs for even launches of 4 or more, single tokens otherwise (`STRATA_GR_DOWN_TG=n` forces n). GPU wait 21.4 -> 20.7 ms per window.
- **0006/0007.** HIP returns 9.0 as the compute capability of gfx906, so `apply_nv_defaults()` enters the Hopper branch. It is enabled by default on gfx906, with each switch verified bit-exact (table in the previous section). 0006 separates the exact parts from the lossy parts of q4_lite (the latter only with `STRATA_Q4_ARCH=1` without `STRATA_Q4_ARCH_EXACT=1`).

Optional lossy mode (`STRATA_Q4_ARCH=1` on the final build): 32K prefill at 742 tok/s (`--prefill 2048`) and 836 tok/s (8192); the text changes (argmax 88 % equal to the baseline with forced text). As a reference for the engine's "benign" numerical variance on this same text: changing the expert cache size gives 90 %, `--kv int8` 87 % and `--spec 3` 73 %. Quality has not been evaluated (perplexity or benchmarks), so it must be treated as experimental.

# Negative results (also useful)

- **Activations in LDS in the MMVQ** (`STRATA_GFX906_MMVQ_LDS`, uncommitted experiment): slower in every shape (Q5_K 2048->8192 with 4 columns: 51.1 -> 61.9-71.6 us; head 1778 -> 1838-2329 us). The activations are already served well from L1/L2; the bottleneck is instructions/latency, not reuse.
- `STRATA_HC_Q8`, `STRATA_GR_SPLIT`, gfx906 attention switches: lossy and with no real GPU gain (A/B table).
- `--kv int8`, `--spec 3/5`, smaller cache: worse or equal with the same text.
- `rocprofv3 --kernel-trace`: hangs with the engine also with `--no-pool` (which besides breaks the 2048 prefill for lack of VRAM and disables speculation) and with `--no-capture` (requires `--no-pool`). It does work on the microbenchmarks (`gfx906_mmvq_bench`, `fused_gr_bench`), and that is how the individual kernels were measured.
- `fused_gr_bench` uses the "plain" variant of the down, not the engine's "staged" one, which is why it did not reflect the improvement of commit 0005; it was measured in the engine.

# What has not been verified

- Quality of the lossy mode (`STRATA_Q4_ARCH=1`): only argmax agreement, no perplexity or benchmarks.
- Decode with contexts longer than 32K tokens (only 8K and 32K: final build 67.5 and 68.4 tok/s after the prompt, versus 63.0 and 64.8 for the image; one run each and with different text between lengths), stability in long sessions, concurrency (`--batch`/several requests) and two cards.
- Strata's HTTP server end to end; the chat panel was done with the `GEN` protocol of `--serve` directly.
- `--prefill auto:16384` with contexts close to 262K or with little free VRAM; `auto:32768` was not tested.
- Other gfx906 cards (MI50/MI60/Radeon VII), although the ISA is the same.
- Packaging and the full image with the patches (only the q4_lite `strata` binary was built).
- The exact per-kernel share inside the captured graph (only per stage with the internal timestamps, which add ~20 % overhead).

# What remains and recommended next steps

Ordered by estimated gain / cost:

1. **Deploy**: final build (patches 0001-0007) with `STRATA_HIP_ROUTER_FAST=1` and `--prefill auto:16384` (+16.7 % decode bit-exact, +79 % prefill at 32K). If rebuilding is not possible: `STRATA_SM90_PERF=1 STRATA_HIP_ROUTER_FAST=1 --prefill auto:16384` on the current image (+7.4 % decode).
2. **Hyper-connections (5.7 ms per window, 14 % of bandwidth)**: gfx906-specific norm/down/up kernels with more parallelism (128 blocks of the up at 26 us per call when the floor is ~5 us; norm of 16 blocks). Potential ~3 ms per window (~12 %). Fusing the norm into the down without changing bits is possible by replicating the reduction order.
3. **Small kernels and orchestration** (router 1.5 ms at 3 %, shared expert 1.7 ms at 9 %, plan/waits/copies 2.5 ms): fuse router + top-k + plan, and the shared expert with the routed experts; probably 2-3 ms per window.
4. **Resident experts (4.2 ms, 39 %)**: IQ4_XS/Q4_K kernels for T=4 with better reuse across tokens of the same expert (20 distinct experts out of 32 entries per layer).
5. **Multi-column K-quant GEMV** (Q5_K qkv: 51 us with 4 columns, 226 GB/s): reduce VMEM instructions per block (16 B loads, precomputed scales); LDS does not help.
6. **MTP draft** (3.4-3.5 ms per round, ~13 %): each step's graph has 62-66 nodes; same treatment of small kernels.
7. **Prefill**: port the prompt QSA attention (FP32 on gfx906, 6.5 s of 42.8 s at 32K) to FP16/`v_dot2`, and make `auto:16384` the default on 16 GB cards after validating it with long contexts.
8. **Upstream**: propose 0003 (ODR fix) first; then 0004, 0005 and 0007 with their measurements; point out that the cc 9.0 table in fact applies to gfx906, and the ~2048-wavefront pathology.

# Appendix: key commands

Standard arm with an own binary (inside the image, to use its ROCm libraries):

    WORK_DIR=<WORK_DIR> bench/drun -v <BUILD_DIR>:/b -e BIN=/b/strata.final \
      --entrypoint bash mixa3607/strata-gfx906:v0.2.31-rocm-10.1 /work/ab_run.sh NAME 1

Interleaved A/B matrix with parity (arm format `name|binary|VAR=..|args`):

    cd bench && ./matrix.sh TAG 3 "base|strata.base||" "final|strata.final||"

Per-stage profile in serve mode:

    ./drun ... -e STRATA_VERIFY_PROFILE=1 -e STRATA_DECODE_TIMING=1 ... /work/serve_run.sh NAME 3

Build (incremental / full):

    BUILD_DIR=<BUILD_DIR> bench/tools/rebuild.sh strata gfx906_mmvq_bench
    docker run --rm -e SRC=/b/final-src -e BUILD=/b/build-final -v <BUILD_DIR>:/b \
      local/strata-gfx906-build:rocm10.1 /b/build_q4lite.sh

Microbenchmarks (sources and build scripts in `bench/tools`): `launchbench.hip` (graph launches and bandwidth), `wgbench.hip` (dispatch versus number of workgroups), `gemmbench.cpp` (hipBLAS FP16), `build-q4lite/gfx906_mmvq_bench` and `build-q4lite/fused_gr_bench`.


## Experimental queued refills on Radeon VII (28 Dec)

The Strata expert cache refills slots borrowed by prompt processing. This is separate from the Maya window fetch. A Qwen4 run with all experts resident cannot benefit from avoiding decode transfers that never occur.

Apply the [experimental patch](../tools/strata-refill-event.patch) with `git apply` on Strata after 0061. It is outside the default series. The queued batch normally blocks the caller on the legacy stream before issuing the first copy. With `STRATA_GFX906_REFILL_EVENT=1` on gfx906, the caller records a timing-disabled event and enqueues waits on each refill stream instead. The final synchronization still checks completion. Both paths propagate setup errors. Closing the cache drains and releases the refill streams and event. Unset the flag to restore the initial host wait. Rebuild without the patch to revert the cleanup changes.

The [standalone test](../tools/strata-refill-check.cpp) uses 96 one-MiB slots, half filled in two pieces. Before each batch it queues a scrub on the legacy stream. It alternates both synchronization modes, verifies every byte after the final wait and checks teardown. The single-stream arm is a negative control. These timings exclude verification and include the remaining scrub wait. This test does not run Qwen4 or establish a change in token speed.

From the patched Strata root, set `CHECK` to the absolute path of the test source and use the ROCm build environment.

```sh
/opt/rocm/llvm/bin/clang++ -O3 -std=c++20 -DSTRATA_HIP_GFX906=1 -DSTRATA_HAVE_Q4S=1 -DSTRATA_REFILL_CHECK=1 -D__HIP_PLATFORM_AMD__=1 -Iengine/include -isystem engine/include/strata/platform/hip_compat -isystem /opt/rocm/include -isystem /opt/rocm/core-10.1/include "$CHECK" engine/src/core/expert_cache.cpp engine/src/core/vmm.cpp -L/opt/rocm/lib -lamdhip64 -o refill-check
./refill-check
```

### Results for trial 129

![Enqueue and completion times for refilling the Strata cache](img/strata-refill129.svg)

[All 32 batches](data/strata-refill129.csv) passed full readback, including the first two pairs per stream count. The warm comparison excludes those two pairs to remove stream creation and retain balanced run order. The first three-stream host-wait batch took 46.432 ms including initialization. The first event batch took 9.581 ms with streams already allocated.

| Streams | Flag | Enqueue median (ms) | Completion median (ms) |
|---|---:|---:|---:|
| 1 | 0 | 0.455 | 19.527 |
| 1 | 1 | 0.481 | 19.302 |
| 3 | 0 | 0.847 | 9.572 |
| 3 | 1 | 0.526 | 9.460 |

With three streams the event reduced enqueue time in all six warm pairs. The completion median moved by just 0.112 ms. The single-stream control takes the same path for both flag values. Keep the event opt-in until a live Qwen4 comparison measures first-token latency, prompt throughput, generation quality and energy. The Qwen4 service remained stopped.

## IQ4_XS expert reduction on gfx906 (30 Dec)

The [31 December follow-up](qwen4-probe309.md) compares the modeled work of the IQ4_XS and IQ2_XXS gate and up projections and the Q4_K down projection for three levels of expert sharing. Device timing is pending for these trials.

The [fused gate and up trial](qwen4-fold257.md) covers the mode 8 kernel for IQ4_XS experts. The compiler emits 4,060 instructions in place of 4,294, with the same 79 vector registers and zero spills. The [chart](img/qwen4-fold257.svg) includes the extra no-ops and shared-memory stores. The [table](data/qwen4-fold257.csv) records both code digests. One to four entries in an expert group can come from the same conversation. Timing and quality checks on the Radeon remain open.

## Wide verification on gfx906 (30 Dec)

For a single verification window of 17–64 positions, the [combined Q5_K and Q8_0 experiment](qwen4-wide252.md) reduces the compiled wait count from 54 to 38 with no register spills. The [compiler table](data/qwen4-wide252.csv) covers five builds. The [exchange and scheduling chart](img/qwen4-wide252.svg) isolates the two kernels. The Q6_K head below follows a separate path. These offline checks leave the measured session rates unchanged.

## Narrow dense verification on gfx906 (29 Dec)

[Offline checks, compiler chart and opt-in switches](qwen4-offline.md) · [CPU comparisons](data/qwen4-offline.csv) · [Compiler output](data/qwen4-isa.csv)

Three-row verification currently computes a duplicate fourth column in patch 0066. Removing that work cut signed dot products by 25% on matching shapes. A separate Q5_K tail case reached the block barriers unevenly in the emulator. The candidate kept participation equal throughout the shape sweep. The output check compared 253,304 FP32 values across 50 cases with no bit differences.

The [full gfx906 HIP build](qwen4-hip.md) confirms the four-column Q4_K variant uses 114 vector registers instead of 128 and removes two spills. It issues fewer loads in advance and may expose more latency. Neither variant has live single-session, concurrent, energy or first-token results. Both remain disabled in the standalone experiment. The published hardware measurements above are unchanged.

### Packed weight alignment

[Alignment analysis and standalone fix](qwen4-alignment.md) · [Raw counts](data/qwen4-alignment.csv)

Even with aligned buffers, seven out of eight Q8_0 and half of IQ4_XS 16-byte weight accesses can fall off a 16-byte boundary. Host UBSan confirmed both invalid aligned dereferences. The candidate copies each field into an aligned value. It preserved all 2,454,528 checked bytes and all 24 assembly bodies in the Clang 23.1.8 device-only probe. In the full HIP build, 6 of 33 kernel bodies changed, all IQ4_XS. The evidence identifies a C++ source issue. There is no demonstrated GPU fault or performance improvement.

### Q6_K vocabulary head

A [second experiment](qwen4-head.md) shares high bits between pairs of lanes while retaining the original GGUF bytes. It avoids a second weight buffer and routes only the eligible verifier head through the new reader. All 993,670 synthetic FP32 results matched and the four added kernels preserved all 2,152 original device code hashes. The [full build comparison](img/qwen4-head.svg) shows the tradeoff between narrower reads and added exchanges. The switches stay off for hardware measurements until a separate trial.

[Source and layout analysis](qwen4-q6.md) · [Per-shape test and compiler results](data/qwen4-q6.csv)

In the UD-IQ4_XS file the head uses Q6_K. Patch 0066 declines this type, so the narrow-window test uses 0012. Reordering the same 1,680 bytes per row reduced requested weight bytes per lane from 36 to 28. All 1,000,040 synthetic FP32 outputs matched bit for bit. The compiler generated fewer load sites in all 24 cases and more VM wait sites in 19. A second copy for fallback would cost 397.85 MiB. Keep the prototype outside the serving path until all consumers can share one layout or the extra memory has a measured benefit.
