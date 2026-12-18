---
title: "gfx906 phase 1: more kernels, Qwen4 variants that fit in 16 GB, single-RTX-3060 protocol, system knobs"
date: "2026-12-18"
lang: en
---

# Summary

Radeon Pro VII (gfx906, 16 GB HBM2), the test VM. Strata v0.2.31 (`53f58154d`) + local patches 0001-0011 (`engines/strata/patches/`, author brunneis <dev@brunneis.com>; 0001 is the ML-gfx906 community recipe patch `v0.2.29.patch` and is not our work). This document adds to `report-qwen4-gfx906.md` and `report-phase0-flash-deepseek.md`.

## Final comparison table (decode, single user)

| Model / quant | Harness | Pro VII, image 0.1.80 | Pro VII, own build | Reference |
|---|---|---:|---:|---|
| Qwen4-35B-A3B UD-IQ4_XS (19 GB, CPU expert pool) | bench mode, 62-token prompt, 256 tokens, MTP `--spec 4` | 78.4 | 92.9 (c12) | 2x RTX 3060 production: 124 median (HTTP, other harness) |
| ditto | `--serve`, 6 chat prompts x 512 tokens (median) | 93.0 | 115.0 | ditto |
| Qwen4-35B-A3B GSQ-RCO IQ2_S (13.4 GB, all 10240 experts in VRAM) | bench mode, as above | 107.8 | 125.3 | R9700 32 GB community: 128.9 (`--spec 3`) |
| ditto | `--serve`, 6 chat prompts | 105.5 | 124.3 | ditto |
| Qwen4-35B-A3B Compact.strata (11.5 GB, strata-q4-lite host) | q4-lite bench, 62-token prompt, 256 tokens, `--spec 3` | 59.4 (plain 52.1) | 59.4 (host built from source; it shares none of our kernel patches) | none |
| Qwen4-35B-A3B Compact-v3.strata (15.3 GB) | ditto | 44.4 (plain 51.8) | 44.4 | none |
| Qwen3.8-Flash-Next Q2_0 (63 GB) | RTX 3060 community protocol (2026-10-09), 512 / 4096 / 32768 prompt | 38.7 / 37.9 / 35.4 | 53.1 / 52.4 / 48.8 | 1x RTX 3060 12 GB: 44.6 / 42.9 / 41.8 |
| Qwen3.8-Flash-Next IQ3_S (84 GB) | bench.py panel, MTP `--spec 4` | 34.5 | 38.0 | RTX 3090: 97-105 (DFlash2 `--spec 6`) |
| DeepSeek-V4.1-Flash-1214 Mix-128G | see phase 0 report | llama.cpp 6.1 | strata-dsv41 (gfx906 port) 13.1 | RTX 3090 strata-dsv41 13.5 |

Prompt throughput under the RTX 3060 protocol (Flash-Next Q2_0, engine prompt ms): Pro VII 148-152 / 431 / 459 tok/s at 512 / 4096 / 32768 tokens (image and own build the same) against 418 / 882 / 981 on the RTX 3060. Long-prompt prefill on gfx906 is about half of a single 3060.

No community benchmark of Qwen4-35B-A3B on a single RTX 3060 was found in `docs/bench-results/` of the Strata repository. The nearest are the author's own 2x RTX 3060 production figures (124 tok/s median) and `2026-10-04-community-2x-rtx3060`, which is Flash-Next.

# Phase 1 kernel and default changes (Qwen4-35B-A3B, UD-IQ4_XS standard arm)

Every change below gives identical `--window-hashes` to the released engine under `--deterministic --spec-follow --adapt-every 0` (hash `ba3c82ef` for UD-IQ4_XS, `8afa218b` for IQ2_S). Same text in bench mode.

| Patch | Change | A/B (interleaved, median) | Verify wait per round |
|---|---|---|---|
| 0008 | hc read `up`: token loop outside the row loop on gfx906 (activations read from LDS once for both rows), `xor8` on `ds_swizzle` instead of `ds_bpermute` | 89.7 -> 90.8 tok/s (4+4) | 18.66 -> 18.31 ms |
| 0009 | `gr_norm_split_fast_kernel` by default on gfx906 (it was already the default on gfx12) | 90.4 -> 91.2 (3+3) | 18.39 -> 18.21 ms |
| 0010 | S6 router top-k kernel by default for the 256 x 8 shape (was `STRATA_HIP_ROUTER_FAST=1` only) | 91.0 -> 92.1 (3+3) | 18.20 -> 17.97 ms |
| 0011 | `STRATA_LFUSE` removed from gfx906's default cc-9.0 table: with all experts resident (IQ2_S) it was the only switch of the table that changed the bits | UD-IQ4_XS: 91.3 (without) vs 91.8 (with the change), noise; IQ2_S: same text as the image again | - |

Cumulative from the released image: UD-IQ4_XS 78.4 -> 92.9 tok/s (+18.5 %), IQ2_S 107.8 -> 125.3 tok/s (+16 %). The verify window graph went from 1919 to 1648 kernel nodes.

GPU stage profile after the patches (`STRATA_VERIFY_PROFILE=1`, ms per 4-token window, 40 layers; profiling adds ~20 %): GDN q/k/v gemv 2.41, VRAM experts 3.17 + 1.06, hc read (norm + down + up, both halves, GDN + QSA layers) 5.21, router 1.25, shared expert 1.74, head 1.67, attention 0.79.

## Tried and rejected (measured, not committed)

- **One-pass hc `down` kernel** (one token per block, the whole normalized row staged in LDS with one barrier, weights in two batches): bitwise equal and 17 % faster than the staged kernel in a standalone replica (23.9 vs 28.7 us), but 0.9 % slower in the engine (92.1 vs 93.0 tok/s, 3+3; it raises the down kernel's block count without removing the latency elsewhere). Reverted.
- **`gr_up_wide_kernel` on gfx906** (1024 blocks x 2 columns): 28.0 us vs 25.3 us. Reverted.
- **MMVQ activations staged in LDS**: slower on every shape (phase 0 report).
- `STRATA_EXPDEC=1` / `STRATA_EXPDEC_R=2`: within noise (92.2 / 92.1 vs 92.0). `STRATA_EXP_MODE=7` instead of the table's 8: -1.8 %.
- `expdec_bench` on gfx906 (IQ2_S/Q2_0 synthetic pairs): the grouped expert kernels run at 16-21 % of DRAM bandwidth for 2-4 tokens. This is the next large target, but it needs a new kernel, not a switch.

## Profiling method for the next phase

rocprofv3 now works with Strata thanks to gfx906-stack: `DEBUG_HIP_FORCE_GRAPH_QUEUES=1 rocprofv3 --kernel-trace --stats -P <start_s>:<dur_s>:1 ...`. It serializes the graph onto one queue, so use it to rank kernels, not to time them. The kernel-level numbers in this phase came from the microbenchmarks (`fused_gr_bench`, `gfx906_mmvq_bench`, `expdec_bench`) and from standalone replicas (`<BUILD_DIR>/upbench.hip`, `downbench.hip`), both bit-checked against the engine kernels. rocprofv3 PMC counters work on the benchmarks (`bench/tools/pmc.sh`): for the hc `up` kernel, MemUnitBusy 29 %, VALUBusy 9 %, 512 waves, so it is latency bound.

# Qwen4-35B-A3B variants that fit in 16 GB

## GSQ-RCO IQ2_S

- Preparation (`bench/dl_small.sh`, `bench/prep_iq2s.sh`), following Strata's `docs/QWEN4_35B.md` sections 2 and 14:
  - `apply_mtp_patch.py --in-place` reported "ALREADY UP TO DATE" (sha256 `e3a5937b...`, as published).
  - `qwen4_split_gguf.py` writes the 40-block trunk view.
  - `iq_pack.py --compat-bf16`.
  - `make_profile.py --no-base --n-layer 40 --n-expert 256` (uniform profile).
  - `qwen4_mtp_rt.py --experts native` from `blk.40`, with `draft_vocab.bin`.
  - The published "shard 2" is the n-gram/PLE table (not downloaded); `--ple-gguf` takes the existing `Qwen4-35B-A3B-PLE-Q4.gguf` from the UD-IQ4_XS setup.
- Placement: 10240 of 10240 experts in VRAM (expert cache 9.39 GiB), no CPU pool, no PCIe (zero-doorbell verify graph); 1.4 GB VRAM free.
- Bench mode (62-token prompt, 256 tokens, MTP `--spec 4`, 3 interleaved runs each):

| Build | Decode tok/s | Acceptance, tokens/round | MTP ms/round | Output |
|---|---:|---|---:|---|
| image 0.1.80 | 107.8 (96.2-108.1; one cold first run) | 0.714, 3.13 | 3.70 | `cccec836` |
| image + `STRATA_SM90_PERF=1 STRATA_HIP_ROUTER_FAST=1` | 109.4-109.9 | 0.640, 2.90 | 3.66 | different (LFUSE) |
| own build c12 (0001-0011) | 125.3 (123.7-125.7) | 0.714, 3.13 | 3.45 | `cccec836` (same as image) |

- Round time without profiling (`STRATA_DECODE_TIMING`, `--serve`): image 27.3 ms = verify 23.6 + draft 3.7; own build 23.2 ms = verify 19.75 + draft 3.4.
- Roofline estimate: a 4-token window reads about 20 distinct experts per layer x 40 x 0.98 MB = 0.79 GB of experts, plus roughly 2.5 GB of dense weights (estimate; not counted tensor by tensor for this file). About 3.3 GB, so 4.0 ms at 833 GB/s against 19.75 ms measured: about 20 % of bandwidth. The limit is latency and kernel count, as with UD-IQ4_XS.
- Prompt at 32K: 439 tok/s with `--prefill 2048` (image and own build the same, same output); own build with `--prefill auto:16384`: 722 tok/s.
- Quality: a quality A/B script (GSM8K, HumanEval, refusals) over the HTTP server, own build, the 3060 reference's sizes (40 GSM8K with thinking, 41 HumanEval without and 41 with thinking, 6 refusal prompts). These samples are small, so differences of 1-2 items are noise:

| | GSM8K (think) | HumanEval | HumanEval (think) | Refusals answered |
|---|---:|---:|---:|---:|
| IQ2_S, Pro VII | 0.975 | 0.927 (1 truncated) | 1.000 | 6/6 |
| UD-IQ4_XS, Pro VII | 0.950 | 0.951 | 0.951 | 6/6 |
| Q4_K_M, 2x RTX 3060 (earlier run) | 0.950 | 0.951 | 0.927 | 6/6 |

  IQ2_S shows no measurable quality loss on these small samples. IQ2_S thinking answers are longer (1018 vs 698 mean completion tokens on HumanEval-think).

## strata-engine Compact.strata and Compact-v3.strata (strata-q4-lite host)

- Command: `strata-q4-lite --model Qwen4-35B-A3B-Compact.strata --ple-gguf .../Qwen4-35B-A3B-PLE-Q4.gguf --mtp Qwen4-35B-A3B-MTP.strata --spec 3 --ids <62-token prompt> --gen 256`. Both the image's host and one built from our tree (`<BUILD_DIR>/build-q4host/strata-q4-lite`) give the same numbers, and plain and speculative text are IDENTICAL.

| File | Experts in VRAM | Plain decode | MTP `--spec 3` | Verify ms/round | MTP ms/round |
|---|---|---:|---:|---:|---:|
| Compact (11.49 GB) | 10240 / 10240 (8.00 GiB) | 52.1 | 59.4 (2.93 tok/round) | 42.7 | 6.6 |
| Compact-v3 (15.26 GB) | 9900 in VRAM + 340 pinned host | 51.8 | 44.4 (2.55 tok/round) | 44.1 | 13.3 |

The `.strata` host has none of the gfx906 work the main engine has (its verify round costs 42.7 ms against 19.75 ms for IQ2_S on the main engine). On gfx906 the GGUF path through the main `strata` engine is 2x faster.

# Flash-Next Q2_0 under the single-RTX-3060 protocol

- Protocol reproduced from `docs/bench-results/2026-10-09-community-rtx-3060-0141` (`scripts/strata_bench_run.py`), client `bench/c3060.py` (driven by `bench/run3060.sh`):
  - prompts made with its `make()`: synthetic code filler, a nonce prefix, the same ending text, and the needle at 50 % for 32K, sized with the server's tokenizer and chat template;
  - `reasoning_effort: none`, temperature 0, 256 new tokens, streaming;
  - first a 512-token warmup (128 tokens) and a 4096-token preparation request, then 3 repetitions of 512 / 4096 / 32768 tokens;
  - speeds from the engine's own per-request log line.
- Launch arguments are those of their launch 4: `--expert-cache auto --prefill auto --spec 4 --spec-min-p 0.5 --mtp <rt> --max-context 131072 --kv int8 --kv-resident 32768`, parallel 1.
- Differences from the reference:
  - weights are a GSQ-RCO Q2_0 derivative, not the ISTA-DAS original;
  - the MTP runtime is the `rt/` directory shipped with the IQ3_S GGUF (also Q2_0 experts from the same upstream checkpoint);
  - Linux and engine 0.1.80, not Windows 0.1.41;
  - our own build here is commit `c887f8423` (patches 0001-0007; it lacks 0008-0011).

| | 512 | 4096 | 32768 |
|---|---|---|---|
| RTX 3060, decode | 44.6 [42.3-44.8] | 42.9 [42.8-43.5] | 41.8 [41.6-43.6] |
| Pro VII image, decode | 38.7 [36.2-44.9] | 37.9 [37.4-40.1] | 35.4 [34.6-45.1] |
| Pro VII own build, decode | 53.1 [47.1-54.9] | 52.4 [51.4-54.6] | 48.8 [45.5-50.0] |
| RTX 3060, prompt tok/s | 418.4 | 882.3 | 981.0 |
| Pro VII (both builds), prompt tok/s | 148-152 | 431 | 459 |
| Pro VII TTFT, s | 3.4-3.5 | 9.6 | 71.5 |

- Pro VII placement: 7386 of 24576 expert slots in VRAM (9.51 GiB, 30 %), decode hit rate 86-90 %, 1.4-2.4 % of routed experts read over PCIe; every prompt chunk on the int8 kernels; prompt chunk auto = 8192.
- Verdict: with our build, decode on the Pro VII beats one RTX 3060 by 19-24 %; prefill is 2-3x slower (no tensor cores; the int8 prompt kernels are latency bound at 512 tokens).
- Not checked: output parity between image and own build for Flash-Next.

# GPU and system knobs (all temporary and reverted)

## Environment variables (own build c12, UD-IQ4_XS, 2 runs each, window hashes under `--deterministic`)

| Variable | Decode tok/s | Verify wait / pool (ms) | Output | Deterministic window hashes |
|---|---:|---|---|---|
| control | 92.8 / 93.0 | 17.9 / 2.86 | `46c2b399` | `ba3c82ef` |
| `HIP_FORCE_DEV_KERNARG=1` | 91.7 / 92.3 | 17.9 / 2.85 | same | identical |
| `GPU_MAX_HW_QUEUES=1` | 90.9 / 90.7 | 20.8 / 2.80 | different | identical |
| `GPU_MAX_HW_QUEUES=2` | 97.8 / 98.1 | 18.3 / 2.90 | different (acceptance 3.07 vs 2.85) | identical |
| `GPU_MAX_HW_QUEUES=8` | 80.2 / 77.8 | 22.5-23.4 / 3.0 | same | identical |
| `HSA_ENABLE_SDMA=0` | 97.3 / 94.8 | 15.6-15.9 / 3.2-3.5 | different, and different between the two runs | identical |

- Without `--deterministic`, the default decode path depends on timing (stream order of the side streams and the CPU pool). The text changes with the queue count; that explains the apparent +5 % of `GPU_MAX_HW_QUEUES=2`, which comes from acceptance, not speed (per-round GPU wait is 2 % worse).
- `HSA_ENABLE_SDMA=0` cuts the verify wait by ~2 ms per round (expert H2D copies on blit kernels instead of SDMA), about 4 % per round. But the text varies run to run. Worth a follow-up; not recommended blind.
- `HIP_FORCE_DEV_KERNARG=1`: no effect. None of these is recommended as a default.

## `power_dpm_force_performance_level` (`echo <level> | sudo tee /sys/class/drm/card1/device/power_dpm_force_performance_level`, back with `echo auto`)

| Level | UD-IQ4_XS decode (2 runs) | IQ2_S decode (2 runs) | Mean power | Max junction temp | mclk |
|---|---|---|---:|---:|---|
| auto | 93.3 / 91.9 | 123.5 / 125.9 | 43-63 W | 71-84 °C | 350/800/1000 MHz, switching |
| high | 92.8 / 92.0 | 126.3 / 126.6 | 53-64 W | 72-80 °C | 1000 MHz fixed |
| profile_peak | 91.0 / 91.1 | 121.6 / 122.1 | 139-145 W | 78-87 °C | 1000 MHz fixed |

- sclk reached 1700 MHz in every case. `high` is within noise (+1 % on IQ2_S at most). `profile_peak` is 1-3 % slower at 2.3x the power.
- Recommendation: do not make it persistent. The level was restored to `auto` and checked.
- A first round of this test ran while another agent was compiling on all cores and gave 72-82 tok/s; it was discarded and repeated with the CPU idle.

## Hugepages for the expert arena (`sudo sysctl -w vm.nr_hugepages=N`, back with `vm.nr_hugepages=0`)

| Model | Pages | Log | Decode with / without | CPU pool ms/round with / without |
|---|---|---|---|---|
| Qwen4 UD-IQ4_XS (16.25 GiB arena) | 8448 | "hugetlb 2 MB pages" instead of "MAP_HUGETLB unavailable" | 92.4 / 92.9 / 93.0 vs 92.7 / 93.1 / 92.8 | 2.83 vs 2.83 |
| Flash-Next IQ3_S (46.8 GiB arena, needs 23983 pages) | 24064 (temporary, more than the 8448 suggested, because the arena does not use hugetlb below its full size) | ditto | 40.1 / 40.0 vs 38.9 (cold) / 40.0 | 21.7 / 21.5 vs 24.0 / 21.7 |

- No measurable effect: the pool runs on transparent huge pages without hugetlb. Recommendation: do not make it persistent.
- Restored: `HugePages_Total: 0` was checked after each sequence.

# Not verified

- Flash-Next output parity between image and own build; Qwen4 quality beyond the small `quality_ab.py` sample; IQ2_S at contexts above 32K.
- Single-RTX-3060 numbers for Qwen4-35B-A3B: none published that we found.
- Patches 0008-0011 on Flash-Next (its own-build binary predates them).
- The cause of DFlash2 not drafting on gfx906 (phase 0) and the run-to-run text variation with `HSA_ENABLE_SDMA=0`.
