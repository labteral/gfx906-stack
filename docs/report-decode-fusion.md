---
title: "gfx906 decode verify round: kernel fusion for Qwen4-35B-A3B (q4_lite)"
date: "2026-12-21"
lang: en
---

# Summary

Radeon VII (gfx906), the test VM, Strata v0.2.31 + gfx906 patches 0001-0019 (`<BUILD_DIR>/src` at
`f981617fc`). Six new commits (`patches/0001-0006`, branch `sdf-work` of the worktree `strata/`), all
**bitwise** (identical `--window-hashes` under `--deterministic`), each behind a switch:

| Patch | Change | Switch (=0 off) | Nodes, 4-token window (IQ2_S) | Decode IQ2_S, median [range], 3 interleaved reps |
|---|---|---|---:|---:|
| base (all switches off) | - | - | 1249 | 133.6 [133.5-134.5] |
| 0001 | shared expert: 7 launches a layer to 2 (q8_1 reuse, gate+up+SwiGLU+q8_1 kernel, gate row in the router GEMV + gated combine) | `STRATA_GFX906_SH_REUSE_Q8`, `_SH_GU`, `_SH_GATE` | 1049 | 133.4 [133.1-133.5] |
| 0002 | router top-k + all-resident expert plan in one launch | `STRATA_GFX906_ROUTE_PLAN` | 1009 | 134.0 [133.8-134.7] |
| 0003 | QSA norm+RoPE fused and PLE post-ops in one pass, on by default on gfx906 (existing opt-ins, measured bitwise here) | `STRATA_NORM_ROPE`, `STRATA_DF_PLE` | 944 | 134.8 [134.3-135.7] |
| 0004 | hyper-connection read: staged down + up in one launch (ticketed blocks, up blocks wait on a counter) | `STRATA_GFX906_GR_ONE` | 864 | 135.1 [134.8-135.4] |
| 0005 | hyper-connection read: the norm in the same launch too (one launch per read instead of three) | `STRATA_GFX906_GR_ONE` | **784** | **137.5 [137.4-138.1]** (second series, see below) |
| 0006 | batch windows keep their rows themselves (existing `STRATA_BATCH_SELF_COMMIT`) on by default | `STRATA_BATCH_SELF_COMMIT` | (batch only) | `--batch 8`, 8 clients: 131.2 -> 138.1 tok/s aggregate (+5.3 %) |

- Kernel count of the verify window: **1249 -> 784 nodes (-37 %)** on the IQ2_S all-in-VRAM model.
- Decode: 0001-0004 **+1.1 %** (133.6 -> 135.1 tok/s, same session, every rep above the base); 0005 another
  **+1.9 %** (second session: 0001-0004 135.0 [134.8-135.6] -> 137.5 [137.4-138.1], every rep higher). Together about
  **+3 %** (~21.6 -> ~20.9 ms per round incl. the 3.2 ms MTP draft, i.e. the verify GPU time ~18.4 -> ~17.7 ms).
- The target (half the kernels and half the GPU time) was **not** reached: the kernel count fell by 37 %, the round time
  by about 3 %. An empty graph node costs ~1.5 us here (measured below); the verify time is inside the large kernels
  (GEMVs and expert kernels at 15-30 % of bandwidth).
- UD-IQ4_XS (CPU expert pool): window hashes identical with and without the series (`b15bb384`). In bench mode its
  text changes from run to run (timing-dependent CPU pool), so tok/s is normalised by tokens per round: 34.1 rounds/s
  [34.0-34.4] off vs 34.0 [32.2-34.6] on (3+3 interleaved), wait for the CPU rings 16.9 vs 17.0 ms per round: neutral.
  That model's round is set by the wait for the CPU expert pool, not by launches.
- Multi-user serving (`--batch 4`, 4 concurrent temperature-0 chats of 256 tokens, own server `sdf-srv`): the four
  answers are **identical** with the series on and off; aggregate 138.6 vs 137.2 tok/s (one burst each).
- Rejected (measured): the norm folded into the staged down (-5.5 %), an IQ4_XS "wide" MMVQ (slower), an immediate
  IQ4 codebook (neutral), other wave layouts for the IQ4_XS GEMV (neutral).

# Setup and method

- Model: Qwen4-35B-A3B GSQ-RCO IQ2_S (`<MODELS_DIR>`), every expert in VRAM (zero-doorbell verify
  graph), MTP `--spec 4`, 62-token prompt, 256 new tokens, bench mode: the stack's `ab_run.sh` wrapped by
  `bench/arm.sh` (GPU lock per run; for UD-IQ4_XS also the CPU lock).
- A/B: the **same binary** with the switches off and on (`bench/off.env`), arms interleaved
  (`bench/ab.sh`), 3 repetitions. sclk reached 1801 MHz in every run, junction 65-83 C, mean power 34-55 W.
- Parity: `--deterministic --spec-follow follow_iq2s.tok --window-hashes --adapt-every 0` (`bench/par.sh`); md5 of
  the window-hash file. All arms: `8d028ea4` (IQ2_S), `b15bb384` (UD-IQ4_XS).
- Node lists: `STRATA_VERIFY_NODES=1/2` (patch 0002 of the stack).
- Microbenchmarks: `gfx906_mmvq_bench` (new: `--shgu`, IQ4_XS / Q4_K shapes).
- Note on the baseline: my first full build from `f981617fc` (`bin/strata.base`) ran with the q4_lite paths off
  (9 instead of 11 cc-9.0 switches, FP16 prompt kernels, window hashes `8afa218b`) while every later incremental build
  of the same tree ran them on (`8d028ea4`, as the stack's c24/c25). I did not find the cause; all comparisons
  here therefore use one binary with switches, never two builds.

# Where the verify window's launches were (IQ2_S, 4 tokens, 1249 nodes)

Per GDN layer 25 kernels: hc read attention side (norm, staged down, up), GDN (a/b on a side stream, qkv, z,
conv, recurrence, out), hc read FFN side (3), router (bf16 GEMV, top-k, plan), shared expert (quantize, gate,
up, SwiGLU+q8_1, down, gate GEMV, sigmoid scale), routed experts (gate/up, down), combine. QSA layers about 35.
After the series: 864 nodes (per GDN layer 17).

# The changes

## 0001 shared expert (7 -> 2 launches a layer)

- `sh_stream_on()` is true in the gfx906 build (it tests `STRATA_USE_HIP` only), so the shared expert runs on its forked
  stream and the QDEDUP path was off. The MoE input's q8_1 image that the FFN-side hc read writes (QFUSE
  `gr_q8_tail`, `native_quantize_q8_1`'s bytes) is now read by the shared expert too.
- `native_shared_gu_swiglu_q8`: 16 wavefronts a block, gate rows and up rows with the wave kernel's per-row code
  (R = 4: the same bits as R = 2), values to LDS, then the SwiGLU and quantizer of
  `native_swiglu_quantize_q8_1_kernel` per 32-lane group. Bench (stream launches, 2048 -> 512): bytes equal at 1-6
  columns; 1 col 12.1 -> 11.5 us, 2 cols 16.3 -> 14.0, 3 cols 16.2 -> 15.7, 4 cols 17.6 -> 19.1 (with all columns
  in one block; the engine launches one block row per column).
- The shared gate row as one more block of the router GEMV (`bf16_f32_mmvf_multi_aux_g906_kernel`: the multi
  kernel's text), and `native_moe_combine_multi_gated` (sigmoid(g) applied to the shared row with contraction off:
  the same rounded product and add as the scale launch + plain combine). Why the existing `STRATA_LFUSE` was not
  bitwise on gfx906 (patch 0011 of the stack): its gate/up pair kernel uses the CUDA multi layout, not the gfx906
  wave layout; with `STRATA_LFUSE=1 STRATA_LFUSE_PAIR=0` the hashes are equal, but on gfx906 the aux row was never
  used (the q4_lite router goes through `moe_route_window`).

## 0002 router + plan

`router_top10_plan_gfx906`: the fast top-k per token block, then the last block (counter) runs
`resident_plan_kernel`'s body over all ids. 40 launches fewer.

## 0003 existing opt-ins on by default

`STRATA_NORM_ROPE` (HIP opt-in "until rope_parity check 6 passes": the hashes are equal on gfx906) and
`STRATA_DF_PLE` (layer 1's PLE post-ops in one pass). 65 launches fewer.

## 0004 / 0005 hc read in one launch

`gr_read_one_kernel`: tickets 0..65 do the staged down (2-token groups), tickets 66..193 do the up: they load
their weight rows and epilogue inputs, then wait for the down counter, so the up's weight latency overlaps the
down. The staged read's own bit-for-bit self check passes with it. 80 launches fewer. 0005 puts the norm's 16
(token, stream) blocks first in the same launch: the down blocks load their first weight chunks and wait for the norm
counter. Another 80 launches fewer, and the gain (+1.9 %) is larger than the ~1.5 us per node would give because the
down and up weight loads now overlap the stage before them.

# What did not work (measured)

| Try | Result |
|---|---|
| norm folded into the staged down (every block recomputes rs in the norm kernel's order and builds xn from R, w_norm, bo_prev while staging) | bitwise, but decode 133.9 -> 126.5 tok/s (-5.5 %, 2+2 reps): the staging loads tripled and the norm is redone by 66 blocks. Dropped. |
| IQ4_XS "wide" MMVQ (4 wave-kernel lanes per lane, 16-byte loads, as q5k/q6k_wide) | bitwise (bench hashes equal), slower: 2048->8192 4 cols 45.9 -> 51.3 us (R=2: 49.3). Dropped. |
| IQ4 codebook as immediates instead of the `__device__` table | bitwise, neutral (46.1 vs 45.9 us): the compiler already hoisted the loads. Dropped. |
| other wave layouts for IQ4_XS (R 1/2/4 x WPB 1/2/4) | all 50-56 us at 4 columns, within noise. |
| `STRATA_HC_PERSIST` on wave64 | prepared, not measured (no GPU time left); not committed. |
| rocprofv3 kernel trace of the final binary (the stack's `--serve` + `DEBUG_HIP_FORCE_GRAPH_QUEUES=1` + SIGINT recipe, IQ2_S) | hung after the first request ("Async signal handler still waiting on signal") and aborted at exit, with and without `STRATA_GFX906_GR_ONE`: no per-kernel table for the final build. The ranking above is the older `prof2/iq2b` trace. |

# Multi-user serving (`--batch 8`)

Own server (`bench/batchchk.py`, container `sdf-srv`, port 18164): IQ2_S, `"parallel": 8` (engine `--batch 8`),
8 concurrent temperature-0 chats of 256 tokens, INT8 KV, 32K context. With 8 slots the expert cache drops to 8756 of
10240 slots, so some experts run on the CPU (2.1 ms per window).

| Run | Aggregate tok/s | ms per window (avg 7.78 rows) | Same 8 answers as the reference |
|---|---:|---|---|
| series on (`b8`, `b8r`) | 132.4 / 132.0 | 50.2 = run 45.0 + commit 5.1 | `b8` vs `b8r`: 0/8 (not reproducible run to run) |
| series off (`b8off`, `b8offr`) | 133.8 / 133.1 | 49.5 = run 44.4 + commit 5.1 | - |
| `STRATA_BATCH_SELF_COMMIT=1` | 138.7 | 47.5 = run 47.1 + commit 0.03 | - |
| `STRATA_QSA_SLOTS=1` | 132.4 | 50.1 | - |
| both | 139.9 | 46.9 | - |
| deterministic (`STRATA_DETERMINISTIC=1`), series on, twice | 127.8 / - | - | 8/8 (reproducible) |
| deterministic, series off | 128.8 | - | **8/8** (the series is bitwise in batch windows) |
| deterministic, `STRATA_BATCH_SELF_COMMIT=1` | 133.9 | - | **8/8** |

- Without `--deterministic` the batched answers change from run to run (CPU experts, slot timing), so on/off text
  comparisons need `STRATA_DETERMINISTIC=1`; under it the series and `STRATA_BATCH_SELF_COMMIT=1` give the same eight
  answers.
- The series itself is neutral in 8-row windows (132.2 vs 133.5 tok/s, within the run-to-run spread; window run time
  44.4-45.0 ms): the hc read and shared-expert launches are a small part of a 45 ms window.
- `STRATA_BATCH_SELF_COMMIT=1` removes the 5.1 ms commit graph per window: **+4.8 %** aggregate, bitwise. Made the gfx906
  default in patch 0006 (`=0` turns it off; a requested `STRATA_PIPED_MTP` already sets it to 0 in `main()`).
- `STRATA_QSA_SLOTS=1`: no measurable effect here.
- Per row the window costs ~4.6 ms (see docs/report-serving-power.md): with 8 different users each layer reads ~45 distinct experts
  instead of ~20, so the extra cost is mostly the expert kernels' efficiency (the extra expert bytes are ~1 GB per
  window, ~1.2 ms at full bandwidth).

# Where the time is now (and why fusion stops here)

- **What one graph node costs here:** `STRATA_DUMMY_NODES=10` (10 empty kernels per layer, +400 nodes per window) on the
  final binary, 2+2 interleaved: 135.25 [134.9-135.6] -> 131.5 [131.2-131.8] tok/s, i.e. +0.61 ms per round, **about
  1.5 us per node**. The series removed 385 nodes (worth at most ~0.58 ms by that measure) and gained 0.24 ms per
  round: the fused kernels give part of it back (fewer, longer blocks; the counter waits), and some removed launches
  were on side streams. Even removing *every* launch of the window would save about 1.9 ms of ~18 ms; halving the
  GPU time needs faster kernels, not fewer.

- A 4-token window reads about 3.9 GB (dense ~2.4 GB incl. BF16 hyper-connections, experts ~1.4 GB): 4.7 ms at the
  measured 833 GB/s against ~18 ms of verify GPU time (20-25 % of bandwidth), as before.
- Serialized kernel trace of an older build (`prof2/iq2b`, 6-token windows) per GDN layer: experts ~150 us
  (30 %), GDN projections ~150 us (qkv IQ4_XS 68 us = 131 GB/s), the two hc reads ~135 us, shared expert ~54 us,
  router ~42 us. The launches removed here were the 3-8 us kernels; the remaining time is in latency-bound GEMVs
  running at 15-30 % of bandwidth (`gfx906_mmvq_bench`: IQ4_XS 2048->8192 at 4 columns 46 us = 194 GB/s).
- `STRATA_VERIFY_PROFILE=1` in bench mode prints no stage table (only `--serve` does); with the stamps on, decode was
  118.0 (off) vs 122.1 tok/s (on), one run each.

# Next steps (ranked)

1. **Multi-column GEMV efficiency** (GDN qkv/z IQ4_XS, out Q5_K/Q4_K, QSA Q8_0): 2.5-3 ms per window at ~20 % of
   bandwidth. Needs a new kernel design (more independent loads in flight per wave, fewer dependent round trips),
   not a layout change (sweep above).
2. **Routed experts** (`native_gu_fused_kernel` / `native_down_lds_kernel`): every block re-stages the IQ grid
   table (up to 8 KB) and the activations; a persistent per-layer expert kernel that stages them once per CU.
3. **Multi-row (`--batch`) windows** (docs/report-serving-power.md: 9.5 ms fixed + 4.6 ms per row, so the expert and
   attention paths do not reuse weights across rows): group rows by expert in the batch plan; test
   `STRATA_BATCH_SELF_COMMIT=1`, `STRATA_QSA_SLOTS=1`.
4. hc read: the norm (81 launches) could move into the previous layer's combine epilogue (per-stream sums of
   squares by atomics would change the order: needs a two-pass bitwise design).

# Files

- `patches/0001-0006` (`git format-patch f981617fc..sdf-work`), worktree `strata/` branch `sdf-work`.
- `bin/strata.final` (= `strata.w9`, the tip of the series), `bin/strata.w*` (intermediate test builds).
- `bench/`: `arm.sh`, `ab.sh`, `par.sh`, `mmvqb.sh`, `sweep_lay.sh`, `batch7.sh`, logs in `bench/logs/` (`ab/` per
  run, `batch7.out`, `ab_s1.out`).
- `NOTES-resume.md`: the running log.

# Appendix: raw runs

IQ2_S, `bin/strata.final` (= `strata.w7`), bench mode, decode tok/s (all runs: acceptance 0.633, 2.88 tokens per
round, output `924cd340`, sclk max 1801 MHz). Arms: `off` = every switch of the series off; `sh` = 0001;
`shr` = 0001-0002; `nrp` = 0001-0003; `all` = 0001-0004. Interleaved in this order, three rounds:

| Arm | r1 | r2 | r3 | median |
|---|---:|---:|---:|---:|
| off | 133.62 | 133.52 | 134.46 | 133.6 |
| sh | 133.11 | 133.43 | 133.53 | 133.4 |
| shr | 133.97 | 134.69 | 133.79 | 134.0 |
| nrp | 134.33 | 135.65 | 134.79 | 134.8 |
| all | 134.76 | 135.10 | 135.44 | 135.1 |

Earlier series (`strata.w6`, with the norm folded into the down; two rounds): off 132.80 / 130.82, sh 133.83 / 133.89,
shr 133.76 / 133.92, nd (+ norm folded into the down) 126.56 / 126.41, all 126.23 / 126.22.

Deterministic teacher-forced runs (window hashes): IQ2_S off 138.24 / on 138.11 tok/s, both `8d028ea4`;
UD-IQ4_XS off 44.67 / on 44.40, both `b15bb384` (`--deterministic` computes every missed expert on the GPU there).

UD-IQ4_XS bench mode (text varies run to run): off 108.66 (3.20 tok/round), 103.97 (3.02), 98.33 (2.88); all 104.70
(3.08), 100.19 (2.90), 110.32 (3.43); CPU-ring wait per round off 16.89 / 16.75 / 16.88 ms, all 16.98 / 16.82 / 17.11.

Second series (`s8`, 3 rounds interleaved): `g1off` = `strata.w8` with `STRATA_GFX906_GR_ONE=0` (0001-0003),
`w7` = 0001-0004, `w8` = 0001-0005: g1off 135.94 / 134.74 / 135.51, w7 135.56 / 134.79 / 135.02, w8 137.36 / 137.53 /
138.08 tok/s. Deterministic run of w8: window hashes `8d028ea4` (identical), 141.70 tok/s (w7: 138.11).
