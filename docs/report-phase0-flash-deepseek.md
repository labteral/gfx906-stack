---
title: "Phase 0: Qwen3.8-Flash-Next and DeepSeek-V4.1-Flash-1214 on AMD Radeon Pro VII (gfx906)"
date: "2026-12-18"
lang: en
---

# Summary

Baseline of the other two models on a Radeon Pro VII (gfx906, 16 GB HBM2) inside a Proxmox VM. The machine has 157 GiB of RAM, 15 cores/30 threads Xeon E5-2697 v4 with AVX2 and PCIe at 13 GB/s measured. The references are the earlier runs on an RTX 3090 (`qwflash-bench.*` and `deepseek-3090-bench.*`).

| Model and engine on the Pro VII | Decode c1 (tok/s) | Prefill ~4K (tok/s) | Prefill ~32K (tok/s) | RTX 3090 reference (c1 / 4K / 32K) |
|---|---:|---:|---:|---|
| Flash-Next IQ3_S, Strata 0.1.80 from the image, MTP `--spec 4` | 34.5 | 408 | 433 | 97-105 / 929-947 / 2596-2646 |
| Flash-Next IQ3_S, own Strata (commits 0001-0007), MTP `--spec 4` | 38.0 | 409 | 433 | same |
| Same with `--prefill auto:16384` | 37.7 | 408 | 450 | same |
| DeepSeek Mix-128G, llama.cpp HIP gfx906, `--cpu-moe` | 6.1 (6 prompts) | 152 | 128 (31K) | 13.5 / 271 / 592 |
| DeepSeek Mix-128G, llama.cpp, `--n-cpu-moe 37` | 7.2 (2 prompts) | not measured | not measured | same |
| DeepSeek Mix-128G, **strata-dsv41 built for gfx906** (experimental), `--experts 6` | 13.1 (1 prompt, 256 tokens) | 89 (4.4K) | 158 (30K) | same |
| Same, `--experts 5` (the engine's default fast mode) | 15.0 (1 prompt) | not measured | not measured | same |

Main findings:

1. **Flash-Next** loads and works on the Pro VII with the image, but runs at ~1/3 of the 3090 in decode and at 1/2-1/6 in prefill. Only 4520 of 24 576 expert slots fit in VRAM (18 %). The round is dominated by the experts on the CPU (17-27 ms per window) and the GPU part (~24 ms). The DFlash2 draft used by the 3090 loads on gfx906 but barely proposes anything (mean windows of 1.0-1.09 tokens).
2. **DeepSeek-V4.1**: the `strata-dsv41` engine was removed from the Strata repository on 11-11-2026 ("DeepSeek out", commit `e5806740a`). Recovered from the last tree with sources (`efa9d6dbe`), **it builds for gfx906 with a small patch** (cmake + 4 names in the HIP shim) and **works**: its expert-kernel tests pass on the device and it answers with coherent text. With experts on the CPU it gives 13.1 tok/s in decode, the same as the reference 3090 (13.5, with another quantization and another checkpoint), and doubles llama.cpp in decode. llama.cpp is still better at short prefill (152 versus 89 tok/s).
3. For both models the main bottleneck is the same: **almost all experts live in RAM** (16 GB of VRAM versus 55-108 GB of experts), so the Broadwell CPU and its RAM set the decode ceiling.

# Environment and method

- VM, GPU and build recipe: the same as in `report-qwen4-gfx906.md`. Image `mixa3607/strata-gfx906:v0.2.31-rocm-10.1` (Flash-Next engine 0.1.80 in `/opt/strata/components/engine/0.1.80-linux-x86_64-hip-gfx906`) and image `mixa3607/llama.cpp-gfx906:v1.2.0-rocm-10.1` (commit `7b923e6`, supports `deepseek41`).
- Models copied from a network share (virtiofs, 120-240 MB/s and, above all, high latency on random reads) to local disk (`<MODELS_DIR>`): Flash-Next IQ3_S (84 GB, plus the MTP's `rt/`) and DeepSeek Mix-128G (225 GB). The first DeepSeek test reading the Engram table from the network share gave 0.33 tok/s with 50 % iowait; with everything on local disk, 6 tok/s.
- Flash-Next was measured as in the reference: Strata's OpenAI server (`serve.server`) inside the container and `bench.py` (the optimization skill's harness: 6 fixed prompts of 512 tokens, c2, cold prefill of 4K and 32K, temperature 0.6, no thinking). The reference's `bench.py` was a somewhat different version (fields `draft_metrics_path` and `idle_status_path`), so the acceptance metric is not identical. Configurations in `<WORK_DIR>/flash/` (`cfg-*.json`, `bench-*.json`, `ledger.jsonl`) and engine logs in `<WORK_DIR>/logs/flash/`.
- DeepSeek with llama.cpp: `llama-server` + the same `bench.py` (`<WORK_DIR>/ds/`). The 32K prompt failed with `-c 32768` (HTTP 400 due to length), so the long one was measured at 31K. DeepSeek with strata-dsv41: the engine's bench mode (`--ids`, prompts tokenized with `llama-tokenize` on the same GGUF), because Strata v0.2.31's server no longer supports DeepSeek. Logs in `<WORK_DIR>/logs/ds/`.
- A single GPU and one test at a time. No service, power profile or other VM touched.

# Qwen3.8-Flash-Next (IQ3_S)

## Identified reference

`qwflash-bench.r3..r11` are runs on an **RTX 3090** (each run's name says so and its `profile.json` points to `strata-0.2.13`, CUDA). They used the same IQ3_S with a native pack and these arguments: `--expert-cache auto --prefill auto --max-context 262144 --kv int8 --kv-resident 32768 --pool-workers 14 --vram-reserve-mib 700 --vision --draft dflash2 --draft-model ...dflash2.strata1.q4_0-selq4.pack --draft-fallback none --mtp-draft-vocab .../draft_vocab.bin --spec 6 --draft-conf 0.5` (r3-b: `--spec 5`; r8-b: `--spec 7`; r9-b/r10-b: `--draft-conf 0.6`; r11-b: 0.4). Values of the control arms: c1 97.2-102.3 tok/s, acceptance 0.62-0.70, c2 94-109, prefill 4K 929-947, 32K 2596-2646 tok/s. I found no 3060 runs for this model.

## What was measured on the Pro VII

Native pack built with `terminal/tools/iq_pack.py` for the IQ3_S GGUF (`<MODELS_DIR>/qwen3.8-flash-next-iq3s-pack`, 1.5 GB). Same arguments as the reference except `--vision`, and except the draft where stated.

| Arm | Binary | Draft | c1 (median of 6) | c1 per prompt | Acceptance (bench) | c2 aggregate | Prefill 4K | Prefill 32K |
|---|---|---|---:|---|---:|---:|---:|---:|
| img | image 0.1.80 | MTP (`rt/`, Q2_0) `--spec 4` | 34.5 | 44.9 34.6 32.5 34.4 39.7 32.5 | 0.47 | 38.5 | 408 | 433 |
| own | own (0001-0007) | MTP `--spec 4` | 38.0 | 47.1 37.0 35.0 39.1 43.7 34.7 | 0.47 | 39.7 | 409 | 433 |
| ownpf16 | own | MTP `--spec 4`, `--prefill auto:16384` | 37.7 | 50.8 38.8 35.4 36.6 44.0 35.7 | 0.48 | 40.7 | 408 | 450 |
| owndf2 | own | the reference's DFlash2 (`<REFERENCE_DIR>/strata-v0.2.13/...selq4.pack`), `--spec 6 --draft-conf 0.5` | 34.6 | 33.1 34.3 36.5 35.8 34.3 35.0 | 0.46 (see note) | 32.8 | 412 | 436 |

- The own build gives **+10 %** in c1 versus the image (38.0 versus 34.5). Bit-exact parity was not checked on this model.
- **DFlash2 on gfx906**: the drafter loads, but the engine barely speculates. `STRATA_DECODE_TIMING` gives mean windows of 1.00-1.09 tokens and the per-request logs show "drafts accepted 0 of 0 / 1 of 5 / 38 of 79". The 0.46 from `bench.py` comes from the server's counters and does not reflect that almost nothing is proposed. Without effective speculation decode stays at ~34-36 tok/s (27-30 ms per token). I did not investigate the cause.

## Breakdown (`STRATA_DECODE_TIMING=1`, arm ownpf16, 512-token requests)

| | ms per window |
|---|---:|
| Full window (mean T 3.9-4.05, 2.0-3.4 tokens per window) | 55.9 - 67.6 |
| GPU wait (verify) | 24.0 - 25.2 |
| Experts in the CPU pool (per layer: 4.9-7.8 distinct experts, 6.3-9.9 entries) | 16.7 - 26.0 |
| Wait for the adaptive expert tier | 6.2 - 7.6 |
| MTP draft | 4.8 - 5.7 |

With 1 token per window (DFlash2 inactive): 27.5-30.5 ms per token = GPU 19.5 ms + CPU 5.5-8.4 ms (1.6-2.5 experts on the CPU per layer).

- VRAM: expert cache of 4520 slots (8.62 GiB) out of 24 576 (18.4 %), decode hit rate 72-85 %; MTP draft 837 MiB; ~0.8 GB left over.
- RAM: 46.8 GiB of experts locked for the pool, 3.1 GiB of pinned KV (32 768 cells per QSA layer in VRAM, the rest in RAM) and the GGUF in the page cache.
- Prefill: all layers go through the int8 kernels on gfx906. It goes from 408 tok/s at 4K to 433-450 at 32K. The 3090 has tensor cores and its prefill is 2.3-5.8x higher; the Flash-Next prefill was not broken down here.

**Bottleneck:** with 16 GB only one sixth of the experts fits. Each 4-token verification window multiplies the experts the CPU has to compute (from 1.6-2.5 to 5-8 per layer), so speculation barely pays off: 34-38 tok/s with MTP versus ~34 without speculating. The next thing to try is the Q2_0 GGUF (63 GB, more experts in VRAM; not measured), and maybe `--spec 2-3` with MTP.

# DeepSeek-V4.1-Flash-1214 (Mix-128G)

## Identified reference

`deepseek-3090-bench.r5..r7` are runs on an **RTX 3090** with `strata-dsv41 0.1.59` (CUDA 13) and the `.strata` pack `deepseek-v4.1-flash-ist-das-2.25bpw`: the 1017 checkpoint, IQ2_XS set from ISTA-DASLab, not the 1214 checkpoint. Arguments: `--max-context 1048576 --eos 1 --vision on --dspark auto --dspark-conf 0.65 --experts 6`. Control r6: c1 13.46 tok/s, c2 13.47, prefill 4K 271 tok/s, 32K 592 tok/s, no draft offered. There was also another recipe (vLLM/EXL3 by 0xSero in the image `ghcr.io/0xsero/dsv41-flash-offload`), which was not used.

Model measured here: `Mix-128G` (225 GB on disk: 114 GB "in memory", that is IQ1_S/IQ1_M/IQ2_XXS experts of 108 GB and dense Q4_K-Q6_K, plus the IQ4_NL Engram table of 110.6 GB). `Mix-256G` (346 GB) does not fit in the 157 GiB of RAM.

## Does Strata's ds4 engine build for gfx906?

- In the current `v0.2.31`, no: the sources (`src/dsv41`, 112 files) were deleted on 11-11-2026 (`e5806740a`, "DeepSeek out (6/7)"). Besides, the CMake block had `if(STRATA_BUILD_DSV41 AND NOT STRATA_HIP_GFX906)` and it was only packaged for RDNA (`hip-rx9070`, `hip-rdna3`) and CUDA.
- On the last tree with sources (`efa9d6dbe`, worktree `<BUILD_DIR>/dsv41-src`), these were the errors, in order:
  1. CMake: "The language CUDA was requested ... but was not enabled" in the `ds4_*` tests (the gfx906 toolchain enables `STRATA_ENABLE_CUDA`, and the tests picked the CUDA language).
  2. Compilation: about 55 errors, almost all of them unmapped CUDA names (`cudaOccupancyMaxActiveBlocksPerMultiprocessor`, `CUBLAS_GEMM_DEFAULT_TENSOR_OP`, `cudaDevAttrIntegrated`, `cublasSgemm`, `cudaMemcpy2D`, `cudaStreamCreateWithPriority`...), `cuda_bf16.h` not found, unknown `__grid_constant__` and the PTX `asm("mov.u64 %0, %%globaltimer;")`. The dsv41 sources choose their HIP branches with `STRATA_USE_HIP`, which the gfx906 toolchain does not define.
  3. Link: `strata_pf_gemm_f16_ld` undefined (`wmma_gemm.cu` only went into the wave32 backend).
- Fix (patch `engines/strata-dsv41/dsv41-efa9d6dbe-0001-gfx906-experimental-build.patch`, 21 lines): remove the gfx906 exclusion; define `STRATA_USE_HIP=1` and force-include `include/strata/dsv41/hip_extra.h` in the dsv41 targets; build the tests as HIP; link `wmma_gemm.cu`, whose non-gfx11 stubs return false and leave the dense GEMM to hipBLAS; and 4 more mappings in `platform/hip_compat`. About 2 hours of work in total.
- Verification: `ds4_iq_test` on the Pro VII gives **ALL OK** (IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, IQ1_M; device lane and CPU lane versus the reference). IQ1_S, the majority type of Mix-128G (92.9 GB), is not among the types covered by that test. Other tests (`ds4_gguf_test`, `ds4_route_guard_test`) do not link ("undefined symbol: main") and were not reviewed.
- `tools/dsv41/pack_gguf.py` creates the pack from the GGUF (`<MODELS_DIR>/dsv41-pack`, metadata only): 47 582 tensors, Engram of 2 layers x 24 hash columns and the vision tower from the mmproj.
- Smoke test: with the prompt "Write a Python implementation of an LRU cache..." it answers *"Here's a complete implementation of an LRU cache with O(1) get and put operations, using a doubly linked list and a dictionary: ```python ..."*. The text is coherent, but there was no quality evaluation.
- Pending risk: the dsv41 HIP branches were written for RDNA wave32; on gfx906 warps are mapped to half wavefronts through the platform shim. Any kernel that assumes 32 lanes in some other way is unreviewed.

## Results

| Engine | Configuration | Decode | Prefill | VRAM | RAM |
|---|---|---|---|---|---|
| llama.cpp `7b923e6` HIP gfx906 | `-ngl 99 --cpu-moe -c 32768 -t 15 -np 1`, 6-prompt bench | c1 6.06 tok/s (5.9-6.1); another sample 6.8; c2 6.6 (1 slot) | 4.2K: 151.5; 31K: 128.2 tok/s | 8.4 GB | experts via mmap (RSS 39 GB, page cache 148 GB) |
| llama.cpp | same, `-t 28` | 6.9 (2 prompts) | - | 8.2 GB | same |
| llama.cpp | `--n-cpu-moe 37` (experts of 3 layers on the GPU) | 7.2 (2 prompts) | - | 15.9 GB | same |
| strata-dsv41 gfx906 (experimental) | `--experts 6 --dspark none --cpu-threads 15`, 28-token prompt, 256 generated | 13.1 tok/s | 28 tokens: 22 tok/s | 14.4 GB (5.3 dense + 8.8 of experts: 1202 of 15 360) | 99.8 GB of experts copied to RAM (load in 47 s) |
| strata-dsv41 | `--experts 5` (the engine's default fast mode) | 15.0 tok/s | - | same | same |
| strata-dsv41 | `--experts 6`, 4384-token prompt | 9.0 tok/s (16 tokens) | 89.2 tok/s | same | same |
| strata-dsv41 | `--experts 6`, 30 192-token prompt | 9.6 tok/s (16 tokens) | 158.5 tok/s | same | same |

strata-dsv41 breakdown per decode token (`--experts 6`): layers on the GPU 6.1 ms; CPU lane 46 ms (40 % of the routed experts: 24 361 of 61 200); the rest, host launches and waiting for the head. The Engram table reads 48 rows per token from disk (0.1 MB per token, 1-3 ms with a 256 MB row cache).

**Bottleneck:** the CPU lane. Only 1200 of 15 360 experts fit in VRAM (7.8 %), and the IQ1_S experts on 15 Broadwell AVX2 cores set the pace. In short prefill, strata-dsv41 (89 tok/s) is worse than llama.cpp (152); in long prefill it is somewhat better (158 versus 128). Versus the 3090: equal decode (13.1 versus 13.5), prefill 3 to 4 times lower (no tensor cores and 16 GB instead of 24).

# What has not been verified

- Quality of the answers of both models beyond a smoke test; numerical parity of strata-dsv41 on gfx906 versus CUDA; IQ1_S in the kernel test; wave64 in the rest of the dsv41 kernels.
- Repetitions: Flash-Next, one `bench.py` run per arm (6 prompts each); strata-dsv41, one prompt per configuration. The llama.cpp figures with `-t 28` and `--n-cpu-moe 37` come from 2 prompts. There are no confidence intervals.
- Real DeepSeek concurrency (llama.cpp with 1 slot) and the strata-dsv41 HTTP server (bench mode only).
- Flash-Next Q2_0, `--spec 2/3`, and the reason why DFlash2 does not propose on gfx906.
- The 3090 reference runs were done with different versions of Strata and `bench.py`, and DeepSeek also with another checkpoint and another quantization: the comparison is indicative.
