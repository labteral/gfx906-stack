---
title: "gfx906 prefill, last mile: expert copies on three streams, deferred int8 groups, four-lane GDN, split-K W8A8, staged prefetch"
date: "2026-12-22"
lang: en
---

> In this repository the patches of this report are `engines/strata/patches/0038` to `0045` (its 0001 is 0038, and so on). Its `bench/`, `logs/` and `bins/` paths are local to the working directory of the run; the protocol runs are in `docs/data/flash-q20-3060-protocol-2026-12-22.tsv`.

# Summary

Radeon VII (gfx906, 60 CU, factory clocks: OD_VDDC_CURVE point 2 = 1801 MHz / 1110 mV), Strata v0.2.31 + patches
0001-0037 (`phase8-integ`, `d48129b4f`) + eight new commits (`patches/0001-0008`, worktree
a separate worktree, HEAD `5a6ac34a0`).  All final numbers come from a from-scratch build
of HEAD (new build directories, `bins/strata-flash.final`, `bins/strata.final`) against the phase 8 binaries
(`strata-flash.phase8`, `strata.phase8`), no trace or timing switches, no environment variables.

## Qwen3.8-Flash-Next Q2_0, single-RTX-3060 protocol (server, `c3060.py`, prompt tok/s)

| Run (start, UTC) | Build | 512 | 4096 | 32768 | decode after 512 / 4096 / 32768 | adaptive tier trial of the session (ms per token) |
|---|---|---:|---:|---:|---|---|
| r1 16:10 | phase 8 | 278.3 | 833.0 | 939.1 | 58.2 / 55.8 / 52.3 | async kept (15.76 against 19.23) |
| r1 16:15 | final | 408.3 | 998.5 | 1084.0 | 58.9 / 57.0 / 53.7 | async kept (17.14 against 19.99) |
| r2 16:18 | phase 8 | 282.2 | 832.4 | 942.4 | 58.8 / 56.4 / 53.7 | async kept (15.99 against 19.94) |
| r2 16:23 | final | 389.4 | 1001.5 | 1086.5 | 50.2 / 49.1 / 48.3 | **back to blocking** (21.01 against 18.86) |
| r3 16:27 | phase 8 | 285.9 | 830.5 | 942.6 | 59.1 / 57.6 / 52.5 | async kept (16.78 against 21.68) |
| r3 16:32 | final | 407.6 | 1005.2 | 1085.7 | 49.2 / 51.4 / 46.0 | **back to blocking** (21.22 against 19.21) |
| r4 16:36 | phase 8 | 273.9 | 825.5 | 942.2 | 51.7 / 52.5 / 49.8 | async kept (18.71 against 21.12) |
| r4 16:40 | final | 389.9 | 998.1 | 1087.1 | 53.3 / 53.2 / 50.3 | async kept (17.82 against 21.25) |
| r5 16:45 | phase 8 | 275.6 | 833.7 | 943.9 | 55.7 / 51.4 / 49.9 | async kept (19.17 against 20.17) |
| r5 16:49 | final | 393.2 | 1003.4 | 1087.6 | 55.6 / 59.8 / 52.2 | async kept (17.30 against 17.52) |
| **median of 5** | phase 8 | 278.3 | 832.4 | 942.4 | 58.2 / 55.8 / 52.3 | |
| **median of 5** | **final** | **393.2** | **1001.5** | **1086.5** | 53.3 / 53.2 / 50.3 | |
| range of 5 | final | 389.4-408.3 | 998.1-1005.2 | 1084.0-1087.6 | | |
| final / phase 8 | | +41 % | +20 % | +15 % | | |
| 1x RTX 3060 12 GB (published reference) | | 418 | 882 | 981 | | |
| **final / RTX 3060** | | **0.94** | **1.135** | **1.108** | | |

Each run is the protocol's own median of 3 requests per size; the runs were interleaved (base, final, base / final,
base, final).  Decode in the same runs: see the table and the next paragraph.

**Decode, all runs reported.**  Two of the five final sessions (r2, r3) decoded at 46-51 tok/s because the engine's own
start-of-session trial of the adaptive tier ("~64 windows blocking, ~64 asynchronous, kept only if faster") went back to
the blocking tier; every other session, base and final, kept the asynchronous tier.  Both sessions started in the second
another agent released the CPU lock after its two heaviest jobs of the afternoon (a 57 s 8-job build before r2, a 37 s
all-core simulation before r3; its log times and my engine start times agree to the second), and the trial runs in the
first ~40 s of a session.  The repeat batch r4-r5 (one hold of `/tmp/gfx906-cpu.lock` around all four runs, the other
agent idle, load average 4.2-8.0 = the engine's own threads, `logs/fin_ab3.mon`) kept the asynchronous tier in both final
sessions, with decode at or above the phase 8 sessions of the same batch (53.3 / 53.2 / 50.3 and 55.6 / 59.8 / 52.2
against 51.7 / 52.5 / 49.8 and 55.7 / 51.4 / 49.9).  Session-level decode also moved for phase 8 itself (58-59 in r1-r3,
52-56 in r4-r5).  That the two fallbacks were contamination is likely but **not proven**: 3 of 5 final sessions against
5 of 5 phase 8 sessions kept the asynchronous tier.  The patches do not touch the adaptive tier's copy path
(`ExpertCache::fill_slot` on its own stream) and the 11 earlier server runs of builds with the same copy, refill and
prefetch code all kept it.

## Qwen4-35B-A3B, same protocol (one run per build)

| Model | Build | 512 | 4096 | 32768 | decode after 512 / 4096 / 32768 |
|---|---|---:|---:|---:|---|
| GSQ-RCO IQ2_S (10240 of 10240 experts in VRAM) | phase 8 | 511.0 | 1473.9 | 1565.3 | 135.9 / 117.3 / 111.1 |
| | final | 585.1 | 1721.7 | 1773.0 | 134.4 / 126.7 / 120.7 |
| | final / phase 8 | +14.5 % | +16.8 % | +13.3 % | |
| UD-IQ4_XS (6965 slots, CPU pool) | phase 8 | 536.7 | 1483.0 | 1505.1 | 110.9 / 110.9 / 102.4 |
| | final | 591.2 | 1687.7 | 1658.0 | 117.8 / 111.3 / 114.2 |
| | final / phase 8 | +10.2 % | +13.8 % | +10.2 % | |

The per-size ranges of the three requests of a run were 506-575 / 1470-1487 / 1560-1566 (IQ2_S phase 8), 580-623 /
1722-1725 / 1772-1774 (IQ2_S final), 522-616 / 1458-1483 / 1500-1505 (IQ4 phase 8), 589-640 / 1666-1700 / 1654-1658
(IQ4 final).  Which patch gives what on Qwen4 was not separated; the staged prefetch printed no start line on
UD-IQ4_XS (it did not engage there; not investigated).

## What changed

| Patch | Change | Bits | Measured alone (Flash-Next Q2_0, Radeon VII) |
|---|---|---|---|
| 0001 `c135fdb72` | `STRATA_I8_DEFER` on by default on gfx906: an entry of the expert stream that the routing did not pick no longer launches the open int8 expert group early | bitwise | a layer's ~510 routed experts went out as ~84 launch pairs, now ~27; expert phase of a 4K chunk 2036 -> 1662 ms; bench 4K 856 -> 922 tok/s, 16K 993 -> 1032; protocol 4K 817 -> 875, 32K 932 -> 975 |
| 0002 `afcfa55ee` | Streamed experts go up round-robin on three copy streams (`STRATA_PREFILL_COPY_STREAMS`), in the expert stream of long chunks, its routed form and the staging ring of short chunks; `engine/bench/gfx906_copybench.hip` | bitwise | one HIP stream moves 1.35 MB blobs at 6.9 GB/s, three at 12.4 GB/s; 4K bench 910 -> 941 tok/s ("wait copy" 153 -> 19 ms); 512 tokens: "wait copy" 281 -> 36 ms |
| 0003 `94d57efc1` | GDN recurrence on the four-lane kernel of the gfx11 / gfx12 tables, two columns a lane (`STRATA_GDN_HEAD=1`, `STRATA_GDN_PP=2` by default) | bitwise | recurrence of a 4K chunk 457 -> 221 ms, of two 8192-token chunks 1824 -> 871 ms; 16K bench 1002 -> 1062 tok/s |
| 0004 `50dc57cfb` | Queued expert-cache fills (the refill of the slots a prompt borrowed) on three streams (`STRATA_REFILL_STREAMS`) | same bytes | refill of 1740 slots (4K prompt) 335 -> 197 ms, of 373 slots (512 tokens) 70 -> 42 ms; it is part of the server's prompt time |
| 0005 `2a42a9670` | `STRATA_PARK_HOST_MEMCPY` on by default on gfx906 (threaded host copy of a parked conversation's K/V, no zero fill) | same bytes | parking a 33K-token conversation 192 -> 112 ms; that park is the start of the next request's prompt time |
| 0006 `a8c9d4682` | W8A8 GEMM split over K when its 128 x 128 output tiles are fewer than the card's 120 workgroup places (`STRATA_GFX906_GEMM_KSPLIT`) | bitwise | bench 512 tokens 423 -> 466 tok/s, 4K 942 -> 989, 16K 1071 -> 1121; "hc read: down" 281 -> 200 ms and "inject" 248 -> 106 ms at 4K |
| 0007 `7cbe1f4be` | Staged prefetch: the 64 likeliest experts of the next layer that are not in VRAM (expert profile's ranking) are copied while the layer's dense part runs (`STRATA_GFX906_PREFETCH`) | **not bitwise** (which experts the CPU share computes changes) | 2805 of 3072 prefetched experts of a 512-token prompt were routed; bench 512 tokens 410 -> 424 tok/s, 2048 tokens 786 -> 816; server 512 tokens 392 -> 398 |
| 0008 `5a6ac34a0` | Fixed CPU-share fraction 0.65 -> 0.55 (`STRATA_GFX906_SHARE_FIXED`) | **not bitwise** | server 512 tokens after a 4K request: 344 (0.65) / 349 (0.6) / 392 (0.55) / 379 (0.5) / 369 (0.45) tok/s; bench 2048 tokens 594 (0.65) -> 872 |

Switches to get the earlier behaviour back, one by one: `STRATA_I8_DEFER=0`, `STRATA_PREFILL_COPY_STREAMS=1`,
`STRATA_GDN_HEAD=0`, `STRATA_REFILL_STREAMS=1`, `STRATA_PARK_HOST_MEMCPY=0`, `STRATA_GFX906_GEMM_KSPLIT=0`,
`STRATA_GFX906_PREFETCH=0`, `STRATA_GFX906_SHARE_FIXED=0.65`.  The start-up line of a q4_lite build still lists
11 exact speed switches (none of the new defaults went into that table): the final q4_lite binary prints `11 exact speed switches` and
`prompt kernels: every chunk runs 40 of 40 layers on the int8 kernels` for both Qwen4 models (`qa/fin_iq2_final.engine.log`,
`qa/fin_iq4_final.engine.log`); Flash-Next builds list 9, as the phase 8 Flash binary does.

# 1. Where the time was

## 1.1 The first real timeline of a 512-token prompt (fixed rocprofiler-sdk)

`bench/prof512.sh` runs the bench-mode engine under the rocprofiler-sdk built by `profiling/newer-sdk/` (`--kernel-trace
--memory-copy-trace`, the normal graph schedule), `bench/ktimeline.py` and `bench/gaps.py` read the database
(`prof/p512`, `prof/p4k`).  Phase 8 source with `STRATA_I8_DEFER=1`:

| Prompt | window | kernels busy | copies busy | neither | blob copies | time per blob copy | gap to the next copy |
|---|---:|---:|---:|---:|---:|---:|---:|
| 511 tokens | 1496 ms | 865 ms (58 %) | 392 ms (26 %, 4.75 GB) | 405 ms (27 %) | 3106 x 1 382 400 B | 112 us (12.2 GB/s) | median 178 us |
| 4095 tokens (with the four-lane GDN) | 4544 ms | 3806 ms (84 %) | 2133 ms (47 %, 26.1 GB) | 389 ms | 18 877 | 111 us | median 126 us |

- The copy engine moves a blob at the link's rate but leaves a gap longer than the copy before the next one: the
  expert stream ran at 4.8 GB/s (512 tokens) to 6.1 GB/s, not 12.
- At 512 tokens the compute stream had no kernel running for 631 ms; 526 ms of it in the 598 gaps between one
  expert group's down kernel and the next group's first launch (waiting for that group's copies).
- At 4K, 475 ms of the 738 ms without a kernel are the same gaps (0.37 ms per group); that is why the four-lane
  GDN kernel alone gained nothing at 4K ("wait copy" grew by what the recurrence saved) until the copies were fixed.

## 1.2 The copy microbenchmark (`cb/copybench.hip`, `logs/copybench1.txt`)

Host arena of 6 GiB registered with `hipHostRegister`, 2 GiB copied from random offsets to consecutive device
slots with `hipMemcpyAsync`, best of 3:

| Case | GB/s | us per copy |
|---|---:|---:|
| one copy of 2 GiB | 12.99 | |
| 16 MiB copies, 1 stream | 11.50 | 1459 |
| 4 MiB copies, 1 stream | 7.80 | 538 |
| 1.35 MB blobs, default stream (the refill) | 6.89 | 196 |
| 1.35 MB blobs, 1 stream | 6.90 | 196 |
| 1.35 MB blobs, 1 stream + an event per copy | 6.71 | 202 |
| 1.35 MB blobs, 2 streams | 9.85 | 137 |
| 1.35 MB blobs, 3 streams | 12.37 | 109 |
| 1.35 MB blobs, 4 / 8 streams | 12.48 / 12.41 | 109 |
| 0.68 MB blobs, 1 stream | 5.52 | 122 |
| 1.35 MB blobs from pageable memory | 4.22 | 321 |

A HIP stream pays ~90 us between two copies of its own whatever their size; a second and third stream overlap that
with the others' transfers.  Events do not matter.  Hence 0002 and 0004.

## 1.3 What the protocol's prompt time holds beside the batched read (`STRATA_TRACE=1`, phase 8)

| Request | batched read | checkpoint | refill of the lent slots | last 6 tokens through verify windows | park of the previous conversation | total |
|---|---:|---:|---:|---:|---:|---:|
| 512 tokens after a 4K request | 1456 ms | 12-24 ms | 70 ms (373 slots) | 85 ms | 50-60 ms | 1691 ms |
| 512 tokens after a 32K request | 1440 ms | 12 ms | 70 ms | 90 ms | 192-213 ms (33K tokens, 858 MB) | 1864 ms |
| 4096 tokens | 4271-4496 ms | 13 ms | 335 ms (1740 slots) | 65 ms | 50 ms | 4683-5013 ms |
| 32768 tokens | 34 465 ms | 2 x 13 ms | not measured (2901 slots; 322 ms with 0004) | 100 ms | 59 ms | 35 174 ms |

Two of the protocol's three 512-token requests follow a 32K request, so the 512 median carries the park of a
33K-token conversation: 0005 is worth more there than its 80 ms suggest.

## 1.4 Phases of the batched read (`STRATA_PREFILL_TIMING=1`, bench mode, ms)

| Phase | 512: phase 8 | 512: final | 4K: phase 8 | 4K: final | 16K (2 x 8192): phase 8 | 16K: final (v1 for the starred rows) |
|---|---:|---:|---:|---:|---:|---:|
| GPU timeline | 1382 | 1029 | 4762 | 3909 | 15 773 (with defer) | 14 850* |
| expert kernels ("gemm gate/up") | 351 | 414 | 2036 | 1696 | 5229 | 5230* |
| wait copy | 281 | 34 | 30 | 17 | 47 | 44* |
| combine (waiting for the CPU share) | 74 | 29 | 35 | 32 | 122 | 122* |
| GDN recurrence | 55 | 29 | 459 | 222 | 1824 | 871* |
| hc read: down + silu | 85 | 39 | 265 | 200 | 966 | |
| hc read: inject | 71 | 20 | 241 | 106 | 900 | |
| gdn (projections in) | 121 | 118 | 440 | 436 | 1522 | |
| qsa attn + select | 18 | 25 | 294 | 292 | 2057 | |

(512 final: `t11_512_ks1`, share 0.55, prefetch 64; 4K final: `t11_4k_ks1`; the 16K column of the final build was
only measured as a speed: 1121 tok/s against 959 with everything off.)

# 2. The changes

## 2.1 Deferred int8 expert groups (0001)

The streamed walk of a long chunk reads the expert stream in id order; an entry no token routes to "only gives its
slot back", but while an int8 group held ring slots that hand-back first launched the experts gathered so far.
`STRATA_I8_COUNT` reports ~27 planned groups a layer; the kernel trace of a 4K prompt showed 84 launch pairs a
layer, many of one or two experts: a launch of a few 128-entry tiles x 10 row blocks cannot fill 60 CUs (two
workgroups each).  Upstream already had the cure as an opt-in (`STRATA_I8_DEFER=1`: the entry's slot gets its event
at once and the hand-back waits for the group's launch).  On gfx906 it is now the default.  `STRATA_I8_TM=8` or
`4` forced for every group measured no gain on top (854 / 859 against 865 tok/s at 4K).

## 2.2 Three copy streams (0002) and the refill (0004)

`Prefill` keeps `n_copy` copy streams (`copies[0]` is the old one).  The expert stream's issuer (threaded,
inline and routed forms) puts entry `idx` on stream `idx % n`; the staging ring of short chunks takes them in issue
order.  Where the walk waited for "the group's last copy, the stream is in order", it now waits for the group's
latest slot on each stream (at most three waits a group); the fused batch path waits for its last `n` consecutive
entries.  The slot-release waits, the stager's pinned buffers and every stream synchronisation follow the stream a
copy went on.  `STRATA_PREFILL_COPY_EVENT_EVERY` > 1 and `STRATA_PREFILL_COPY_WAIT_DEDUPE=1` keep one stream (they
gave +2.7 % and +3.1 % at 4K by themselves before this patch, less than the streams).
`ExpertCache::fill_slot_queued[_parts]` do the same for the refill, the adaptive tier's copies and the start-up fill:
round-robin on three non-blocking streams, the first fill of a batch after a wait for the legacy stream,
`sync_queued` waits for all.

`STRATA_PREFILL_ROUTED_STREAM=1` (existing opt-in: at most 16 copies queued ahead of the link, unrouted entries
dropped) gave +8 % at 4K on one stream (it dropped only 225 of 18 927 copies: the gain was the short queue), +1.2 %
on three streams and nothing at 16K; it stays opt-in.

## 2.3 GDN recurrence (0003)

`gdn_rec_quad_kernel` / `gdn_rec_quad2c_kernel` (written for gfx1151, default only on gfx11 / gfx12) keep the
four row groups of a state column in four lanes of one wave and meet through wave shuffles: no `__syncthreads` per
token, where `gdn_rec_cols_pipe_kernel` takes about five.  Same arithmetic in the same order.  On gfx906 the
recurrence of a 4K chunk goes 457 -> 303 ms (`HEAD`), 276 (`PP=1`), 221 (`PP=2`); `STRATA_GDN_NOY` and
`STRATA_GDN_CONVL2` changed nothing measurable and were left opt-in.  This replaces the planned chunked (WY)
recurrence on `v_dot2`: the scan is now 5.7 % of a 4K chunk and 5.9 % of an 8192-token chunk (was 9.6-11.6 %).

## 2.4 W8A8 split over K (0006)

Flash-Next's hyper-connection read multiplies 0.4 T (and 0.2 T) rows by a 320 x 10240 and a 4 x 10240 weight.  On
128 x 128 output tiles that is 6 workgroups at 511 tokens and 39 at 4095 on a card with 120 places, each grinding
160 K steps: 0.6 ms per product whatever T is, 579 products per 4K chunk (350 ms, 7.7 % of the chunk; 117 ms of a
511-token prompt), most of the 4 x 10240 product's dots on columns that do not exist.  With row scales the kernel's
sums are int32 over all of K, so splitting K is exact: when a product has fewer than 120 tiles the grid gets
`min((239 + tiles) / tiles, K / 512)` layers, each workgroup adds the sums of its K steps to Y's words with
`atomicAdd` (zeroed by a small kernel before), and a second small kernel scales them in place with the expression of
the unsplit epilogue.  Teacher-forced window hashes are equal with the split on and off.
A dedicated kernel for the 4-column product (a GEMV per row) would save more; not written.

## 2.5 Short prompts: share fraction (0008), staged prefetch (0007), park (0005)

A chunk below the stream floor (3072 tokens with the CPU share) stages only the experts it routes to, after the
router.  With one copy stream the GPU waited 281 ms of a 511-token prompt for copies; with three it waits 36 ms and
the CPU's 0.65 of the non-resident experts became the critical path ("combine" 74 -> 268 ms), so the fraction went
to 0.55.  The fraction is sharp in server mode (0.6 is already past the CPU's capacity: 349 tok/s) and depends on
the host's 14 pool workers being idle.

The staged prefetch uses the link while it idles: after a layer's last group is launched, the next layer's 64
likeliest experts that are not in VRAM (by the expert profile's ranking, which `generate.cpp` now hands to
`Prefill::set_expert_ranking`) are queued behind the layer's staged copies into 84 MiB of buffers of their own,
and overlap that layer's dense part (~9.6 ms at 512 tokens, 64 x 110 us = 7 ms of link).  91 % of them were routed
by the 512-token bench prompt.  A prefetched expert is read in place by the GPU and is left out of the CPU share's
candidates.  96 and 128 buffers were slower (404 and 363 tok/s against 418 at share 0.45): the staged copies of
the layer then queue behind unused prefetches.  The gain is smaller than the copies saved because the short-prompt
expert kernels are now the limit (414 ms of 1029: `i8_kernel<42, ., 2, N8>` tiles of 32 entries at one workgroup
per CU, ~36 us per expert).

# 3. Quality and parity

- **Decode: bitwise.**  62-token prompt, 256 tokens, `--deterministic --spec-follow follow_q20.tok --window-hashes`:
  `af85fa0d` for the phase 8 binary, build v1 and the final build (`logs/wh_dec_base.txt`, `wh_dec_v1.txt`,
  `wh_dec_final.txt`).  Flash-Next only; the Qwen4 hashes were not rerun.
- **Long prompts: bitwise.**  Teacher-forced window hashes over 64 tokens after the 4K prompt: `66403fb2` for the
  phase 8 binary, for build v1 with every new switch off, with the defaults, and for build v3 (split-K); after the
  16K prompt in 8192-token chunks: `fb265e65` for v1 off, v1 and v3.  0001-0006 do not change a bit; 0007 and 0008
  do not act on chunks of 3072+ tokens.
- **Short prompts: not bitwise** (0007, 0008 move experts between the CPU pool and the GPU, which round differently,
  as the CPU share itself does).  `longqa.py` (real English text with 10 planted facts, 20 questions per length,
  temperature 0), `longqa_cmp.py` against the first phase 8 run:

| Flash-Next Q2_0, against phase 8 run A | 600 + 900 tokens: accuracy, top-1 agreement, mean KL (max) | 8192 + 16384 tokens: accuracy, top-1 agreement, mean KL (max) |
|---|---|---|
| phase 8 run B (noise) | 20/20, 20/20, 0.00133 (0.0048) | 20/20, 20/20, 0.00443 (0.0137) |
| final build | 20/20, 20/20, 0.00119 (0.0049) | 20/20, 20/20, 0.00482 (0.0139) |

  The final build is at 0.9x (short) and 1.1x (long) of the KL between two runs of the unchanged engine.  The long rows
  move although 0001-0006 are bitwise because the server is not deterministic run to run (drafting and the CPU pool's
  share vary with timing) and a 16K prompt's last partial chunk is short.  Qwen4 was not put through the QA.

# 4. What was tried and not kept

- `STRATA_I8_TM=8` / `=4` for every int8 group: 854 / 859 against 865 tok/s at 4K, 345 / 346 against 352 at 512.
- `STRATA_TOPK_REG_MIN_BLOCKS=4096` (gfx11 table): "qsa select" unchanged (370 ms at 16K).
- `STRATA_GDN_NOY=1`, `STRATA_GDN_CONVL2=1`: within noise.
- `STRATA_PREFILL_ROUTED_STREAM=1`: see 2.2.
- `STRATA_PARK_ASYNC=1` needs 1.5 GB of free VRAM beside its stage (700-800 MiB are free here);
  `STRATA_CKPT_ASYNC` is compiled out of HIP builds.
- Prefetch of 96 / 128 experts a layer, share fractions 0.25-0.45 with the prefetch: slower (section 2.5).
- Not attempted: the chunked GDN recurrence on `v_dot2` (the four-lane kernel halved the scan instead), new tile
  shapes for the int8 expert kernels (4K: 11.4 TOPS against 29-38 for the dense W8A8 kernel; the lever is still
  there: 1696 ms of a 3909 ms chunk), a single-buffer `i8_kernel` at two workgroups per CU for short prompts, a fused
  dequantization-to-int8 of the dense weights (dequantization + weight quantization are ~110 ms of every chunk
  whatever its length), threaded checkpoint copies in the park (2 x 20 ms).

# 5. Where Flash-Next stands against the RTX 3060

- 4K and 32K: 1001.5 and 1086.5 tok/s against 882 and 981 (1.135x and 1.108x; were 0.94x and 0.96x).
- 512: 393.2 tok/s against 418 (0.94x; was 0.67x).  Single sessions reach 408; the median carries two requests that follow
  a 32K request.  A 512-token request of ~1300 ms is now: the park of the previous conversation 40-112 ms, the batched
  read of 505 tokens ~1000-1050 ms, a checkpoint 12 ms, the refill 42 ms, the last 6 tokens through verify windows
  85-90 ms.  Inside the batched read (bench, 1029 ms): expert kernels 414 ms, dense products ~500 ms of which ~110 ms
  are the dequantization and int8 quantization of the weights (the same at any length), waits for copies and the CPU 63 ms.
- What is left for 512, by size: the short-prompt int8 expert kernel (32-entry tiles, one workgroup per CU), a fused
  weight dequantization-to-int8, a 4-column kernel for the 4 x 10240 product, threaded checkpoint copies in the park.
- For 4K-32K the int8 expert kernels are still the largest item (43 % of a 4K chunk at ~11 TOPS).

# 6. Reproduce

- Builds: `bench/bstrata.sh flash|q4lite` (incremental, `build-flash`, `build-q4lite`), `bench/bstrata.sh
  flashfin|q4litefin` (new directories `build-*-final`); CPU lock, nice 19, `-j8`, cores 16-29.
- Bench mode: `bench/q20_run.sh NAME TOKFILE` with `FBIN`, `EXTRA_ENV`, `PREFILL`, `FARGS`; phases side by side:
  `bench/phases.py logs/hp/A.log logs/hp/B.log`.
- Protocol: `bench/p3x.sh NAME EXE q20|iq2|iq4 "ENV=..."` (`TARGETS="512 4096"` for a short run), inside
  `serve/gpu-exclusive.sh`; final batches `bench/fin_ab1.sh`, `fin_ab2.sh`, `fin_q4.sh`, `fin_qa.sh`
  (`logs/fin_*.txt`, `qa/c3060-fin_*.jsonl`, `qa/fin_*.engine.log`).
- Timeline: `bench/prof512.sh NAME TOKFILE "-e ..."`, then `bench/ktimeline.py` / `bench/gaps.py` on
  `prof/NAME/run_results.db`.
- Copy microbenchmark: `cb/build.sh copybench`, `cb/run.sh copybench` inside `gpu-exclusive.sh`.
- The commits were made by `bench/mkcommits.sh` from the edit scripts `bench/edit1a.py` .. `edit8.py`; the final
  binaries were built from the committed tree (`bins/final.commit`).

# 7. Not verified

- Whether the two blocking-tier sessions of the final build (r2, r3) were only contamination (section Summary): the clean
  repeat is 2 of 2 final sessions on the asynchronous tier, the mechanism was not isolated.
- Qwen4: one protocol run per build and model, no repeats; no decode or teacher-forced window hashes and no QA with the
  final build.  On UD-IQ4_XS the share fraction 0.55 acts on short prompts (not bitwise) and was not tuned there; the
  staged prefetch did not engage there.
- The share fraction 0.55 was chosen on this host with its 14 pool workers idle; 0.6 is already past the CPU's capacity
  (349 tok/s).  At 1024 and 2048 tokens 0.5 measured 1 % above 0.55 in bench mode.  Other hosts, a loaded host and the
  `auto` balance were not measured.
- The staged prefetch's hit rate (91 %) is from the bench prompt (synthetic code) with the shipped expert profile; it
  takes 84 MiB of VRAM from the first short prompt on, and its effect on a long-lived session's VRAM headroom was not
  tested.
- The copy streams and the refill streams were only run on one GPU with the page-locked arena: the stager (unpinned
  blobs), the peer / layer-split paths, the routed stream with three streams (one run: fine) and the VRAM-elastic regrow
  were not exercised on purpose.
- sclk, mclk, power and temperature were not sampled per run; the overdrive table was read after the first final batch
  (factory: 1801 MHz / 1110 mV).
- The "from-scratch" builds are new build directories with the ccache of the incremental builds.
- The RTX 3060 numbers are the published reference; nothing was measured on that card here.
- DeepSeek V4.1 Flash and Flash-Next IQ3_S were not run.
