---
title: "Project Maya on a Radeon VII: DeepSeek-V4.1-Flash-1214 with the DSpark drafter"
date: "2026-12-29"
lang: en
---

# Summary

[1 Jan · Whole-task GPU energy](serial327.md) integrates the original rank 131 traces across the entire task. The energy figures later in this report cover the first request through the final response. The extra margins add 0.005 Wh on A1 and 0.008 Wh on the passing B1 attempt.

**1 Jan · Expert cache correctness.** The [landing audit](maya-landing324.md) reproduced a case in which Maya reported a mismatch and still published the slot. The optional correction withholds that slot and fails the affected window. These are CPU fault tests. There is no evidence linking this case to the live sessions below.

[Selective admission](maya-admit172.md) saved another 0.13% of modeled traffic over voting. The [comparison by width](img/maya-admit172.svg) shows the original penalty at 7–16 positions all but disappeared. CPU planning took longer in all 12 paired tests. The engine is unchanged.

**29 Dec · Expert placement.** [Changing the initial fixed expert](maya-static171.md) moved planned PCIe traffic from 201.265 to 198.377 MB/row at the same rank131 settings. Compare voting against its own matched control. [The width breakdown](img/maya-static171.svg) shows the wider windows regressed under all three starting profiles. No hardware throughput or energy estimate follows from the replay.

**29 Dec · Host-side expert transfers.** The [optional reader bypass](maya-inline174.md) keeps the GPU handshake and moves the completion check to the next join. The rank131 replay found 70,296 batches with nonempty transfers. The real proportion with every matrix pinned remains unknown. Measure reader and service CPU time together.

**29 Dec · Device-side expert transfers.** [Experiment 177](maya-ack177.md) starts mapped copies after the initial address publication and waits for each reader before completion. It keeps the original host reader. Synthetic schedules and a linked gfx906 build passed. The older 116 session below used a different protocol.

**29 Dec · Transfer correctness.** [Experiment 178](maya-flags178.md) reproduces two ways in which an old device flag can match a new matrix request. Separate outcome channels fixed both in a CPU scheduler running the kernel body. No session in the results below has been traced to this condition.

**29 Dec · CPU scheduling.** The [ready queue](maya-queue169.md) lets a worker start the next expert whose hidden vector is complete. The [batch chart](img/maya-ready169.svg) separates replayed sizes from a synthetic delay. With the first of six entries deliberately held back, 400 down bands completed before release compared with zero in the control. Live stall frequency and timing remain open.

**29 Dec · CPU job size.** In [experiment 179](maya-pair179.md), two 64-row output bands share one work claim on large, resident, single-position expert groups. The [rank 131 projection](img/maya-pair179.svg) puts the largest reduction at width six. A native CPU comparison matched all 1,136,640 output values, including 942,080 with pairing active.

**29 Dec · Sampling.** The [single-readback experiment](maya-bonus166.md) samples the next token alongside five decisions. The [by-value version](maya-point167.md) sends five IDs in the launch arguments and removes 3,900 bytes of explicit input copies per eligible window. The [window counts](img/maya-bonus166.svg) show how often the next draw was needed. CPU sampling checks and Linux linking passed. Hardware timing and device parity remain open.

**29 Dec · Request budgets.** The [breakdown by turn](maya-requests164.md) shows where the passing sessions spend the most time below 30 tok/s. [A1 turn three and B1 turn four](img/maya-requests164.svg) have the largest deficits. These figures reuse the existing serial runs.

**28 Dec · One user with live tools.** Best verified decode was **22.61 tok/s for A1** and **23.92 for B1**. Only 11 of 28 A1 and 4 of 9 B1 sessions passed live checks at ≥20 tok/s in the later series. Two more B1 results needed offline review. The next sustained target is 30 tok/s per task, with 50 as a longer-term goal.

[Progress chart](img/milestones-deepseek-decode.svg) · [Settings and outcomes](#which-configurations-passed) · [Date errors](#why-did-the-year-change) · [TTFT and task time](#session-log) · [Time per verified row](#time-per-verified-row)

The [fixed-input experiment](#fixed-inputs-faster-rows-different-predictions) measured 9.41% higher row throughput with mapped reads and changed expert placement. Predictions also changed. This does not establish a speedup at equal agent quality.

## Short benchmark · 25 Dec

[Project Maya](https://github.com/mw00/project-maya) v1.2.35 builds for gfx906 without a patch, and its DeepSeek engine passes the parity tests that run on AMD (one is skipped there). With the Maya-XS model and its DSpark drafter it decodes at 13 tok/s as shipped and about 20 tok/s with five switches that are off by default on AMD.

Radeon VII, stock clocks, Xeon E5-2697 v4 (15 cores, AVX2), 157 GB DDR4-2400 in 4 channels, PCIe 3.0. `maya.sh --bench` with `--max-context 131072 --tp 1 --threads on --dspark on`, the settings of the published RTX 5070 run ([pull request 1812](https://github.com/mw00/project-maya/pull/1812)):

| Run (cold page cache, tables on NVMe, 2026-12-25) | Decode, median (range) | Prompt 2K | Prompt 8K | Drafts accepted |
|---|---:|---:|---:|---:|
| As shipped | 13.3 (12.2-14.4) | 86 | 144 | 87 % |
| Tuned, 1 | **20.9** (17.4-21.8) | 119 | 209 | 87 % |
| Tuned, 2 | **19.8** (17.3-21.9) | 119 | 210 | 86 % |
| Published: RTX 5070 12 GB, EPYC 7302, DDR4-2666 in 4 channels, PCIe 4.0 | 32.0 (26.9-37.2) | 459 | 1094 | 87 % |

Tuned: `DS4_STREAM_WIN=1 DS4_LAND=1 DS4_STREAM_ZC=1 DS4_IQ1S_ROWS=1 MAYA_DS4_EXPERT_MMQ=1`. The benchmark and its settings are those of the published run (v1.2.21 there). **One difference in the model:** for lack of space these runs use Maya-XS with the Engram tables of another file (IQ4_NL, 110.6 GB) instead of its own (Q6_K, 161.3 GB). The quality with that table was not measured.

**Keep the Engram tables on a fast disk.** Earlier runs read them from a SATA SSD: with a cold page cache each read took 24-74 ms and answers fell to 5-13 tok/s; on NVMe a read takes 0.8 ms. Those runs gave 12.8-13.1 tok/s as shipped and 17.4-20.5 with the one-GPU path.

What separates 20 from 32 tok/s: the accepted drafts are the same, so it is time per round. An estimate puts about 100 of the 165 ms of a typical round in the experts computed on the CPU (Xeon E5-2697 v4, AVX2) and 65 ms in the GPU, the PCIe 3.0 link and launches.

# The one-GPU path

```sh
DS4_STREAM_WIN=1 DS4_LAND=1 DS4_STREAM_ZC=1 DS4_IQ1S_ROWS=1
```

The first three are the requested PCIe settings, not proof that the full NVIDIA path ran. The fourth explicitly enables Maya's own IQ1_S rows. On this Radeon the server warns against forcing window streaming and landings, and the engine reports the automatic one-GPU path **off**. In [v1.2.35 source](https://github.com/mw00/project-maya/blob/48e7fc22b7821641eaef1f323f15aa414a63a418/src/ds4/ds4_model.cu#L13111-L13150), HIP excludes automatic selection, but explicit `DS4_STREAM_WIN` and `DS4_LAND` still set separate flags. Window streaming also depends on the layer's PCIe class; landing requires an eligible cache slot. The repeated live agent control reported 28 layers eligible for single-token streaming. Its nonzero streamed counts alone do not establish how many transfers came from multi-token windows or stayed in VRAM. Treat the rows below as measurements of configurations, not attribution to a specific transfer mechanism.

Effect of each switch: Maya-XS, Maya's benchmark session, three starts of three 256-token answers each, medians of the nine answers, host quiet:

| Setting | Decode, tok/s, median (range) |
|---|---:|
| No drafter | 14.4 (5.5-16.7) |
| DSpark, as shipped | 12.2 (7.2-14.9) |
| DSpark + `DS4_IQ1S_ROWS=1` only | 16.6 (15.1-18.3) |
| DSpark + the three path switches only | 17.5 (14.1-19.3) |
| DSpark + all four | 18.2 (15.9-20.3) |
| DSpark + all four + `MAYA_DS4_EXPERT_MMQ=1` | 19.9 (16.0-21.1); second batch 18.6 (12.6-21.6) |

As shipped, the drafter makes this card slower than no drafter. Speeds vary a lot between starts, for a reason not found; `HSA_USERPTR_FOR_PAGED_MEM=0 HSA_USE_SVM=0`, which stops the stalls of `strata-dsv41`, does not help here (17.1, range 10.2-21.9).

# Two more settings with the drafter

Tuned switches, Maya-XS with DSpark and the IQ4_NL Engram tables, cold cache, 128K context, three sessions of three 256-token answers per row (2026-12-25). `HSA_USERPTR_FOR_PAGED_MEM=0 HSA_USE_SVM=0` was set in every row.

| Setting | Decode, tok/s, median of nine (range) | ms per token |
|---|---:|---:|
| Tuned, first control | 20.1 (17.0-21.2) | 51.9 |
| Tuned, second control | 19.8 (16.9-21.3) | 52.7 |
| **`DS4_DRAFT_VRAM=32`** | **20.5** (17.9-23.2) | **49.4** |
| `DS4_DRAFT_VRAM=64` | 20.4 (17.6-23.3) | 49.5 |
| Fast copies of experts (own patch, not published) | 18.3 (12.2-19.5) | 56.0 |
| Fast copies and `DS4_DRAFT_VRAM=32` | 19.5 (17.8-20.1) | 52.3 |

Giving the drafter less VRAM leaves room for more experts of the main model and saves about 5 % of the time per token; 32 and 64 are equal within the noise. The fast copies, worth about 4 % without a drafter, make this case slower and take 36 GB of RAM, so they were dropped.

# Live general agent: first XS baseline, below 20 tok/s

On 2026-12-25 XS completed A1, a synthetic four-turn agent workload with real sandbox tools, a fixture for the documentation page, medium reasoning and a simulated history rebuild on turn 4. No private conversations were used. This is a separate workload from B1, not a production app measurement. [Requests](data/maya-a1.csv) and [verification counters](data/maya-a1-counters.csv) cover one fixture seed only.

| User turn | Output | Decode tok/s | First-token waits (s) | Request time (s) |
|---|---:|---:|---:|---:|
| Meeting actions | 1168 | 17.85 | 102.15 | 166.16 |
| CSV script and table | 2635 | 18.32 | 32.97 | 176.51 |
| Documentation and client settings | 5938 | 17.82 | 21.43 | 354.37 |
| Spanish status after rebuild | 1608 | 19.24 | 78.96 | 162.35 |
| All | 11349 | **18.13** | **235.50** | **859.39** |

All 18 requests generated at least 32 tokens; median decode 18.51 tok/s, only 4/18 reached 20. Median TTFT was 4.69 s, maximum 82.40 s. After rebuilding history, request 16 reused 10,873 of 22,870 tokens and waited 67.6 s. The session took **868.91 s** including tools, excluding startup (13.06 output tok/s). Fivefold would require **173.78 s**, less than first-token waits alone. Even removing all time after the first token of each request would give just 3.55× with unchanged waits and overhead. Reproduce with `python3 tools/maya_budget.py docs/data/maya-a1.csv docs/data/maya-a1-counters.csv --wall 868.91368`.

The driver recorded 16 tool calls, no malformed calls and four normal stops. We checked the saved actions (four owner/reviewer/date matches), priorities, the script's recorded output (20/20 region-month amounts against a decimal reference, warning for order 10999), client limits and Spanish status including the 158,351.85 total. This checks the fixture, not arbitrary malformed CSV or financial rounding in general; the generated script used floats. No quality equivalence to a different reasoning policy or Engram quantization is implied.

## Rejected A1 policy: no reasoning

With `reasoning_effort=none` instead of `medium`, the same four tasks took 460.52 s rather than 868.91 s. **This is not a speedup at equal quality.** The third answer claimed the client settings had been corrected, and the final status repeated that claim. Both the sandbox judge and a separate snapshot showed the file was byte-for-byte unchanged from the fixture. The five tool calls on that turn read the file and investigated the documentation; none wrote the changes. The revenue table did match all 20 reference cells and the five monthly totals were correct.

The run produced 4,469 tokens instead of 11,349, with zero reported reasoning characters. Weighted decode was 19.79 tok/s (median 20.27; 10/20 requests at or above 20), median TTFT 6.42 s and summed first-token waits 241.76 s. All four turns stopped normally and the driver counted 18 tool calls with no malformed calls. Those checks alone would have missed the failure. Reject this run even before considering control variance; it does not establish a general quality rate or a change in engine throughput.

The subsequent `medium` control also failed a quality gate, but a different one. It wrote and re-read the correct configuration, and the saved Spanish summary had the correct total and all four changed limits. However, the third task used its entire six-request allowance on tool calls (the last was a memory operation). It never returned the requested explanation on that turn. All six responses contained zero visible answer text. The driver proceeded to task four. No response hit its token limit. This distinction matters: a complete session file and a correct workspace do not imply a complete user interaction.

That control took 736.87 s for 9,045 output tokens in 22 requests with 23 tool calls. Weighted decode was 18.37 tok/s (median 19.27; 8/22 at least 20); median TTFT was 4.86 s, with 235.29 s of summed waits. The original and repeated `medium` runs differed by just 0.21 s in summed waits but by 132 s in wall time. Neither that difference nor the shorter `none` run measures an engine change.

# Fixed A1 input replay: useful for profiling, not an engine comparison

Replaying all 18 recorded prompts with greedy sampling and `DS4_DRAFT_COST=0` preserved every prompt length but changed prefix reuse on 15 requests. The driver fed back the original history, not the new replies. The token cap was the recorded output plus 64, bounded to 32–4096. Requests 1, 12, 13 and 16 hit it; calls differed on 11 requests. No tools were executed. Stop the proposed cost-policy comparison here: the control already fails the no-extra-truncation gate.

The replay generated 9,818 tokens in 870.29 s. Weighted decode was 18.76 tok/s (median 19.86; 7/18 at least 20). It processed 35,848 new prompt tokens vs 26,024 live. Median TTFT was 13.83 s and summed waits 340.74 s, about 105 s more than live. A fixed sequence of prompts does not fix prefill work when generation diverges.

`DS4_ROUTE_TRACE` recorded 145,200 trunk layer-windows, 40 layers and 807 initial slots. Count one group per distinct expert in a layer-window, **before** the PCIe lane takes any work. The trace mixes prefill and decode. Of 3,575,280 assignments there were 2,398,631 distinct groups, 1,589,917 not resident. Of those, 1,265,566 (79.6%) served one row. Charging each nonresident group of size n `ceil(n/4)` passes as in the AVX2 IQ1_S loop gives 1,611,627 passes; even eight rows per pass would only reduce this by 1.2%. This is a work proxy, not measured CPU calls, memory traffic or time.

Keeping the initial placement would have missed 2,121,116 groups. Per-layer cumulative frequency, counting each group once, retaining incumbents on ties and replacing after every 32 or 256 windows, missed 1,627,452 (+2.36%) or 1,690,158 (+6.30%) respectively, even ignoring transfer cost. Even a retrospective fixed placement by frequency per layer missed 1,606,388. Reject both periodic replacements. This does not rule out more adaptive caching.

## CPU and PCIe probes, 2026-12-26

Three AVX2 variants compressed the IQ1_S lookup table from 16 to 8 KiB and reconstructed signs in registers. All 24,576 row comparisons matched bit for bit. None of the variants beat both adjacent controls in any of 54 trials. On a single Broadwell logical CPU with a warm working set, 1,024 rows of 20 blocks took **579, 537 and 506 µs** (medians of nine, gather, reordered gather and scalar loads). The corresponding faster control medians were **441, 434 and 428 µs**. Reject all three. Control drift was 1.6–2.9% there and 4–6% for nine blocks; don't quantify a speedup from the shorter case.

On the repeated live `medium` run, excluding warmup, the engine counted 10,550 decode rows, **117.3 CPU expert assignments and 13.9 streaming selections per row**, averaging 46.58 ms per row including 31.96 ms of CPU lane time. A streaming selection can serve multiple rows in a window; it is not a measured physical transfer. The times overlap; do not sum them. At PCIe 3.0 ×16 the encoding ceiling is 15.75 GB/s per direction, at least 439 µs to move a 6,912,000-byte expert even before packet overhead. Sending 117 different full experts per row instead of computing them on the CPU would alone cost at least 51 ms. Reuse across rows matters.

[HIP probe](../rocm/expert_pull.cpp) · [all timings](data/rocm-expert-pull.csv). The Radeon VII reported `gfx906:sramecc+:xnack-` and 60 CUs. Compare a mapped-memory copy kernel (one 256-thread block per CU, 16-byte reads), a four-load variant, three `hipMemcpyAsync` submissions and one contiguous submission. Median host µs per expert, including dispatch and synchronization, not pure device time. Each cell shows **default / `HSA_ENABLE_SDMA=0` / default**, separate processes. Within each, rotate the three alternatives for 12 rounds after three warmups, sandwiching each between mapped reads. The mapped column uses the first control next to `async1` in each round.

| Mode | Bytes | Mapped | Four loads | Three copies | One copy |
|---|---:|---:|---:|---:|---:|
| Sync | 6,912,000 | 630 / 630 / 633 | 625 / 634 / 636 | 1354 / 695 / 1370 | 569 / 738 / 568 |
| Sync | 7,649,280 | 692 / 689 / 689 | 697 / 695 / 694 | 1347 / 766 / 1356 | 633 / 823 / 625 |
| Queue | 6,912,000 | 659 / 652 / 654 | 640 / 642 / 643 | 1048 / 722 / 1014 | 798 / 744 / 792 |
| Queue | 7,649,280 | 720 / 709 / 716 | 718 / 715 / 720 | 1051 / 797 / 1057 | 840 / 833 / 842 |

Run without arguments for `Sync` (HIP-allocated pinned RAM, eight transfers with a wait after each, verify the final destination and padding). Run with `--queue` for `Queue` (registered pages, eight distinct destinations, one wait, verify all eight plus padding). The modes differ in **both** allocation and scheduling. Do not isolate a queue-depth effect from their difference. No clock trace was recorded. The smaller queued three-copy case had 3.3% default-to-default drift, just outside the 3% gate.

With defaults, one copy beat both surrounding mapped reads in **48/48 synchronous trials and 0/48 queued trials**. It beat three submissions in all 48 queued rounds, by 1.25–1.31× on median times. The faster mapped kernel competes with compute for CUs. The [prompt copy path](https://github.com/mw00/project-maya/blob/48e7fc22b7821641eaef1f323f15aa414a63a418/src/ds4/ds4_model.cu#L9569-L9577) can submit three copies per pinned expert on one NUMA partition. Test collapsing these **only** when all three matrices are contiguous at both ends. Decode uses a different handshake and fetch kernel, not three such submissions. No change to driver settings or engine defaults is justified by these isolated timings.

## Prompt streaming on the Radeon VII: one copy vs three

**One contiguous submission reduced total time to first content by 3.36% against the faster of two direct-copy controls.** All 12 requests improved against both controls. This tests prompt processing, **not decode**, and the controls here already bypass the usual staging buffer for eligible experts.

[Per-request data, including the confounded runs](data/maya-prompt-flow.csv). One experimental XS binary (`6c5a66b60623`), new server per run, 15 CPU threads, 14,844 experts copied into pinned RAM on one NUMA partition. After warmup, six synthetic color retrievals in 2/8/12/12/8/2 Ki-token order, each followed by a changed question on the same data. Seed 1214, temperature zero, reasoning off, output cap 12. All nine runs had the same request hashes and exact correct responses (34 output tokens per run). TTFT runs from the client request to the first nonempty SSE content delta. Times below are sums in seconds, excluding startup and inter-request gaps.

| Fixed restore point | Fresh TTFT (6) | Follow-up TTFT (6) | All TTFT | Engine prompt time | Full requests | Staged / eligible / merged |
|---|---:|---:|---:|---:|---:|---:|
| Direct, three copies | 272.534 | 37.220 | 309.754 | 309.250 | 312.622 | 672 / 87,110 / 0 |
| Direct, one copy | 264.586 | 33.855 | 298.441 | 297.936 | 301.236 | 616 / 87,097 / 87,097 |
| Direct, three copies | 271.644 | 37.166 | 308.810 | 308.309 | 311.579 | 627 / 87,209 / 0 |

With `MAYA_DS4_RESTORE_TAIL_AUTO=0`, each fresh input split 512 tokens before its end. Each follow-up read 517 new tokens. All three runs read **48,300** and reused **42,126** tokens, with identical chunk boundaries. Control drift was 0.31% on summed TTFT. Relative to the faster control, fresh waits fell 2.60% and follow-up waits 8.91% (median 6.15 → 5.56 s). One bracketed run, not a deployment qualification.

The change is in the prompt flow pump, not the decode fetch kernel. With `DS4_FLOW_COPY_DMA=1`, eligible entries point into pinned RAM. The experimental switch `DS4_TEST_MERGE_DMA=1` submits one asynchronous host-to-device copy on the same stream only for whole, single-part experts with contiguous source **and** destination matrices within the slot bounds. Other entries keep their original path. Merged counts are a subset of eligible counts. Expert selections varied slightly (624.5–625.4 GB of logical payload per run, **not** measured bus traffic). Do not attribute every millisecond to dispatch overhead.

**Why the first comparison was misleading.** With automatic restore decisions, staging, direct and merged took 401.591, 406.389 and 299.891 s of TTFT. Only the merged run kept all six restore points; the others dropped the last three and read **21,063 extra tokens**. For the first six matched requests alone the sums were 153.927, 155.703 and 150.353 s. Bypassing staging alone showed no win there. Neither the full automatic comparison nor that unbracketed subset establishes a speedup over staging. The live coding and agent sessions below already retained all but at most one token of the preceding prompt plus output on 25/25 and 16/17 follow-ups respectively; the exception rebuilt the history. This synthetic cache effect does not explain their long waits.

### Does this beat the original staging buffer?

**Consistently on the six follow-ups, not on fresh inputs.** A separate bracket (`stage-left`, `stage-merged`, `stage-right` in the CSV) kept the same fixed restore points, chunk boundaries and token counts. The controls used `DS4_FLOW_COPY_DMA=0`. The middle run bypassed staging **and** merged eligible copies, so this measures their combined effect, not the cost of the buffer alone.

| Fixed restore point | Fresh TTFT (6) | Follow-up TTFT (6) | All TTFT | Engine prompt time | Full requests | Staged / eligible / merged |
|---|---:|---:|---:|---:|---:|---:|
| Original staging | 266.213 | 38.350 | 304.563 | 303.992 | 307.320 | 87,918 / 0 / 0 |
| Direct, one copy | 263.844 | 34.023 | 297.867 | 297.367 | 300.686 | 654 / 87,234 / 87,234 |
| Original staging | 269.786 | 38.386 | 308.172 | 307.655 | 311.051 | 87,889 / 0 / 0 |

Summed TTFT fell **2.20%** against the faster control (controls differed by 1.19%). All six follow-ups beat both controls, saving **11.28%** in aggregate. Only three of six fresh requests did. The two fresh 2K requests saved 3.55 s together against the faster 2K control, but the four fresh 8K/12K requests took 1.22 s longer than their faster control. Fresh median TTFT rose from 49.718 to 49.843 s. **Keep the default unchanged.** These short retrieval answers do not test sustained generation or live agent quality.

## Decode: reading mapped expert weights on the Radeon VII

**Promising on short generations, not a live-task pass.** In a control / mapped / control test, enabling `MAYA_DS4_PIN_BY_NEED=1` raised aggregate streaming throughput by **8.8%** over the faster control. It beat both controls on 11 of 12 inputs and used less time per verified row on all 12. None of the three runs produced the same response hash on any input, even comparing the two controls. The amount of output was fixed, not the tokens or the expert assignments.

[36 requests with hashes and counters](data/maya-decode-mapping.csv). Each server ran one excluded warmup, then six Python implementation requests and six tool-planning requests in alternating pair order. No tool ran. Every request had zero prefix hits and ended at the **192-token limit** (temperature 0, seed 1214, medium reasoning). The response hash covers reasoning and content together. Decode is `sum(output − 1) / sum(last_s − first_s)` between nonempty SSE deltas. TTFT and elapsed are sums over requests, excluding startup and gaps.

| Requests | Control | Mapped | Control | Control drift | At least 20 tok/s, in run order |
|---|---:|---:|---:|---:|---:|
| Python, tok/s | 19.27 | 21.23 | 19.39 | 0.66% | 1 / 5 / 2 of 6 |
| Planning, tok/s | 19.65 | 22.02 | 20.35 | **3.61%** | 3 / 6 / 4 of 6 |
| Combined, tok/s | 19.45 | 21.61 | 19.86 | 2.10% | 4 / 11 / 6 of 12 |
| Combined median, tok/s | 19.42 | 21.50 | 19.80 | | |
| TTFT, s | 29.57 | 26.48 | 29.12 | | |
| Elapsed, s | 147.40 | 132.54 | 144.53 | | |
| Drafts kept | 78.41% | 79.64% | 78.48% | | |
| Verified rows | 2,648 | 2,618 | 2,651 | | |
| Decode ms / verified row | 44.49 | 40.51 | 43.53 | | |
| CPU assignments / row | 103.75 | 79.81 | 101.69 | | |
| Stream selections / row | 13.59 | 28.74 | 13.81 | | |
| CPU lane ms / row | 30.38 | 24.98 | 29.77 | | |

All three used the same experimental XS binary (`344ce1c17a58`, experimental window override off), 15 CPU threads, 900 experts in VRAM and 14,844 in RAM. `DS4_DRAFT_VRAM=32`, `DS4_STREAM_ZC=1`, `DS4_STREAM_WIN=1`, `DS4_LAND=1`, `DS4_IQ1S_ROWS=1`, `DS4_FAST_GB=0`, `DS4_LANE_CAL=none`, `DS4_LANE_CHECK=1`. Prompt DMA override, adaptive tail restoration and draft cost override were off. Only the pin-by-need switch changed (0/1/0). All three timed 40 layers from scratch. All pinned the prompt weights; only the middle run confirmed **106.8 GB registered for in-place decode reads**, not 106.8 GB transferred per request.

The fitted fixed cost per expert-stream request for the all-IQ1_S class fell from 0.764 / 0.839 ms to 0.019 ms. The per-expert term barely changed (0.633 / 0.608 vs 0.610 ms). The engine continued adapting: both controls stopped streaming the mixed IQ2_XXS class in the measured single-token split after it lost to CPU alone. With mapping, that split beat CPU alone by about 18% for both classes. This is a local timing, not whole-model speedup. Stream selections can serve multiple rows, so do not add them to CPU assignments to infer total picks.

The two startup CPU-vs-stream checks each compared 20,480 values. Maximum absolute differences were 1.43e−6 and 1.91e−6, not bit parity. Planning drift exceeds the 3% gate, one mapped Python response ran at 19.75 tok/s, and correctness was not tested. **Do not promote this setting on these measurements.**

## Mapped reads with live tools: neither workload passes

**Coding reached 20.54 tok/s but did not produce the requested program. The agent reached 19.68 tok/s and backdated four deadlines.** Neither result qualifies. Only one of the six sessions completed all requested work, the first agent control. Keep the setting experimental.

[111 requests and engine counters](data/maya-live-mapping.csv), 2026-12-26. Same XS binary, settings and 0/1/0 switch as the short test above, with a fresh server and excluded warmup per session. All six timed 40 layers. Each workload used the same first input, user turns and seed-1 fixture across runs; later prompts depended on live model choices and isolated tool results. The agent uses a synthetic workspace, not real user data. These are **one session per cell**, not independent repetitions per request.

| Workload / run | Decode tok/s | Median | ≥20 / eligible | Output | Tools | TTFT median / sum, s | Wall, s | Result |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Coding B1 / left | 19.35 | 18.40 | 5/16 | 15,479 | 18 | 3.22 / 217.52 | 1,020.05 | No exporter or summary |
| Coding B1 / mapped | 20.54 | 20.23 | 13/19 | 12,215 | 21 | 2.13 / 271.36 | 873.52 | No exporter; acknowledged |
| Coding B1 / right | 18.83 | 19.12 | 7/16 | 9,897 | 19 | 2.22 / 243.11 | 778.85 | No exporter; claimed success |
| Agent A1 / left | 17.79 | 18.70 | 6/17 | 6,332 | 16 | 10.74 / 219.35 | 576.73 | All four tasks passed |
| Agent A1 / mapped | 19.68 | 20.41 | 14/21 | 9,639 | 19 | 4.39 / 239.00 | 731.50 | Wrong year in actions and report |
| Agent A1 / right | 18.63 | 19.46 | 9/19 | 11,401 | 18 | 6.21 / 236.24 | 850.05 | Missing explanation |

Group by `task,run`. For `output >= 32`, compute `sum(output) / sum(output / decode_tps)` and the median of request rates. This uses the live harness rate `(output − 1) × 1000 / decode_ms`, **not** short-test SSE timing. Only the opening 30-token response of each coding session drops out. All other totals include every request, including reasoning, tool calls and failed turns. Wall includes tools and harness gaps, not startup. The mapped runs delivered 13.98 and 13.18 output tokens/s end to end respectively. No malformed tool calls were recorded; that does not establish success.

* **Coding:** The six existing Python files matched the expected minimal repair and rename in every run. The ten original tests passed. Each exporter turn then spent 4,096 tokens without emitting text or a tool call. Neither the CLI nor its test file existed in any final snapshot. The first control also hit the limit on the summary. The second control claimed it had added five passing tests. The mapped run accurately reported the omission.
* **Agent:** All three runs changed the configuration correctly, warned about the invalid order and matched all 20 region-month amounts in both command output and reply against an independent decimal calculation. All reported 158,351.85 in Spanish. But the mapped run put all four January deadlines in **2026**, before the December 2026 meeting, instead of 2027. It repeated the error in the saved status. A check for complete replies and valid configuration alone missed it. The last control wrote and reread the configuration but ended its six-step turn on a memory tool call, without the requested explanation.

The engine spent **43.80 / 41.11 / 44.59 ms per verified row** in coding and **49.06 / 43.04 / 45.37** in the agent (`sum(decode_ms) / sum(verified)` over all requests). This is consistent with the direction of the short test. But the agent controls differed by **4.72%** in decode rate, above the 3% limit (coding: 2.73%). Even the coding controls kept 4,143 vs 935 lookup drafts. Neither the rate differences nor the errors can be attributed solely to mapping. A shorter failed session is not a faster solution.

## Fixed inputs: faster rows, different predictions

Does the time saving survive when the text cannot change? **Yes, for short, fixed feeds.** The mapped process beat both controls in all 72 matched comparisons. It processed **9.41% more rows/s** than the faster control (9.09% on code, 9.74% on plans). These are not generated tokens/s or successful tasks. There were 12 distinct measured texts, not 72 independent prompts or 6,912 independent samples.

| Rows per call | Left ms/row | Mapped | Right | Row rate gain vs faster control | Top-1 changes: left/right | Left/mapped | Right/mapped |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 84.36 | 76.93 | 84.84 | 9.66% | 0 | 41 | 41 |
| 2 | 60.81 | 54.72 | 61.07 | 11.13% | 38 | 41 | 44 |
| 3 | 51.31 | 46.68 | 51.74 | 9.93% | 31 | 46 | 40 |
| 4 | 47.03 | 42.93 | 47.45 | 9.55% | 39 | 39 | 40 |
| 6 | 40.41 | 37.51 | 41.37 | 7.71% | 40 | 39 | 38 |
| 16 | 29.90 | 28.06 | 30.41 | 6.57% | 39 | 46 | 41 |
| Equal rows per width | **52.30** | **47.81** | **52.81** | **9.41%** | **187** | **252** | **244** |

Each width has 1,152 positions. The table uses elapsed time divided by rows, not an average of rates. Median sequence times per row were 48.91 / 44.55 / 49.10 ms across widths. Control drift was 0.97% overall and at most 2.38% by width. The order was fixed: one process per arm, not a randomized series of restarts.

**Not lossless.** At width one, both controls agreed on every recorded top-1 ID, margin and target loss at printed precision. Mapping changed 41 top IDs across 11 of 12 texts. CPU assignments fell from 183.12 to 153.70 per row while streamed experts rose from 35.82 to 65.33. The pin switch also changes the measured cost and hence which device computes each expert. This does not isolate a copy error. At larger widths even the controls disagreed; across all widths there were 150 positions where the controls agreed on top-1 and mapping differed. Mean target NLL in nats was 1.77092 / 1.77040 / 1.77299. Small differences in means hide mean **absolute** differences of 0.04409 between controls and 0.05476 / 0.05631 against mapping. This small corpus cannot establish task quality or explain the January errors above.

### Reproducing the fixed-feed diagnostic

* [Exact input IDs](data/maya-fixed-ids.csv): headerless `width,BOS,96 targets`. One warm-up text at six widths, then six code snippets and six English/Spanish plans, each repeated at all widths in interleaved order. Each sequence resets model position, not lane calibration. The timer includes `feed` and copying full logits to host, excludes reset and CPU scoring. No sampling, speculative verification, rollback, tool use or long-context prefill. Expert swaps were deliberately frozen and checked. Routing decisions were **not** frozen.
* [Paired results](data/maya-fixed-mapping.csv): one row per measured text and width, in run order. Times and counters are totals for 96 positions; counters overlap. `cpu` counts assignments, `stream` counts streamed experts grouped within a window. `nll` and pairwise `mae` are means; `max_gap` is the larger top-two logit margin on either side of any top-1 disagreement (zero if none). Run `python3 tools/maya_fixed.py` to recompute the table. [Parser](../tools/maya_fixed.py) requires Python 3.10+.
* The measured HIP build (`42c1a94563c9`) used a local experimental branch (`d7609d7`, fast copies disabled) based on [Maya 51748ca](https://github.com/mw00/project-maya/commit/51748ca0ee993e970e7dd15f06bbac624531e102). The [test-only CLI patch](../tools/maya-fixed.patch) targets the public base, omitting only the assertion on a fast-copy counter absent there. Apply with `git apply` and rebuild `maya-ds4` without fast math. The public variant passed patch application and a CPU stub test, **not** a separate HIP run. It reproduces the protocol, not the experimental binary.

Use the same XS pack, read-only profile and hardware placement as above. Run three fresh processes on an idle, dedicated device, `pin=0`, `1`, `0` in that order. Set `pack`, `ids` and distinct `run` names. Verify 40 timed layers, both lane checks, 900 resident experts and 14,844 copies in RAM, with in-place decode registration only in the middle process. Reject incomplete runs.

```sh
HSA_USERPTR_FOR_PAGED_MEM=0 HSA_USE_SVM=0 DS4_SERVE_STATS=1 MAYA_REUSE_CHECK=1 \
DS4_STREAM_WIN=1 DS4_LAND=1 DS4_STREAM_ZC=1 DS4_IQ1S_ROWS=1 MAYA_DS4_EXPERT_MMQ=1 \
DS4_DRAFT_VRAM=32 MAYA_DS4_RESTORE_TAIL_AUTO=0 MAYA_DS4_FLOW_COPY_DMA=0 DS4_FLOW_COPY_DMA=0 \
MAYA_DS4_PIN_BY_NEED="$pin" DS4_LANE_CHECK=1 DS4_FAST_GB=0 DS4_LANE_CAL=none \
MAYA_DS4_DRAFT_COST=0 DS4_DRAFT_COST=0 DS4_CACHE_MARGIN=1e9 DS4_CACHE_BONUS=1e9 \
DS4_CHUNK_MIN=512 DS4_PPL_STEP=1 DS4_TEST_FIXED79=1 \
maya-ds4 --pack "$pack" --max-context 131072 --tp 1 --threads on --profile-readonly \
  --dspark on --ppl "$ids" > "$run.log" 2> "$run.stderr"
# After all three runs, from this repository:
python3 tools/maya_fixed.py left.log mapped.log right.log > paired.csv
```

## Single rows: separate the transfer from the choice of device

**Changing the transfer preserved every measured output fingerprint at fixed placement. Changing placement alone did not.** With the same aggressive split forced in four fresh processes, even the slower mapped run processed **35.39% more rows/s** than the faster staged run. Both mapped runs beat both staged controls on all 12 texts. This measures the cost of staging a deliberately large number of experts, **not** a 35% improvement over the adaptive engine. The adaptive single-row comparison above was only +9.66% and did not preserve the predictions.

| In run order, ms/row | Code (6) | Plans (6) | All (12) | Median | CPU / streamed per row | Top-1 changes vs B1 |
|---|---:|---:|---:|---:|---:|---:|
| A1 staged, `0001112` | 107.08 | 100.59 | 103.84 | 103.84 | 155.09 / 63.93 | 0 |
| B1 mapped, `0001112` | 77.69 | 74.11 | 75.90 | 75.98 | 155.09 / 63.93 | reference |
| C mapped, `0000011` | 79.08 | 76.39 | 77.74 | 77.75 | 183.12 / 35.82 | 46 |
| B2 mapped, `0001112` | 78.19 | 75.20 | 76.69 | 76.88 | 155.09 / 63.93 | 0 |
| A2 staged, `0001112` | 107.70 | 101.26 | 104.48 | 104.93 | 155.09 / 63.93 | 0 |

Here A/B/C denote **test conditions**, not the live tasks. The digit at zero-based index *n* sends that many of the first *n* nonresident picks to the GPU. Each layer has six picks; resident experts stay on the GPU. We fixed the rule, not the router's output. Drift (larger mean / smaller mean − 1) was 0.62% for A and 1.05% for B. Comparing the slower B to the faster A separately gives +36.96% rows/s on code and +33.76% on plans. The host missed a device pull completion signal in A1 and B1; the engine then timed only the CPU lane for that counter. We retained both runs and used elapsed time through logits readback, not lane time. A2 and B2 had no such warning.

* **A vs B:** All four traces were byte-identical, including 807 initial trunk slots and 49,920 ordered layer records (40 layers × 13 texts × 96 positions). All 1,248 full-vector fingerprints agreed, as did top IDs, margins and target losses. The timing table excludes the first 96 warm-up positions. A fingerprint is a check, not a proof of bit equality.
* **B vs C:** Even at BOS, all 40 layers chose the same ordered experts but the split sent 70 vs 40 to the GPU from RAM. Top ID 5 remained first, yet its margin changed from 0.599202 to 0.599485. On the first measured text the first route difference came **later**, at position 1, layer 10 (zero-based). Across 1,152 measured positions, every fingerprint changed. Of 46,080 layer records, 23,061 changed order or membership, including 11,295 different sets. Top IDs changed at **7/576 code** and **39/576 plan** positions. Mean NLL moved from 1.77101 to 1.77415, mean absolute change 0.05629, maximum 0.91542. C matched both earlier adaptive staged controls on all 1,152 printed triples, not necessarily every logit. C ran only once. This shows that the split alone can change predictions; it does not identify a faulty kernel or establish which answers are better.

### Reproducing the placement test

1. Apply [the incremental patch](../tools/maya-placement.patch) **after** the fixed-feed patch above and rebuild. Same source caveat as above: the tested HIP binary was `a51fdf18d68b` on the experimental branch. The public CLI variant was checked for application and exercised with a CPU stub, not benchmarked on HIP. It fingerprints all 129,280 FP32 logits per row (FNV-1a 64 over native little-endian bytes, outside timing).
2. Select only lines beginning `1,` from the exact input file above, preserving order. Use the same command with that file, **replace** `DS4_TEST_FIXED79=1` with `DS4_TEST_FIXED80=1` and `DS4_LAND=1` with `DS4_LAND=0`. Also set `DS4_RECENT=0`, `DS4_STREAM_FORCE` to the seven-character rule from the table and `DS4_ROUTE_TRACE` to a new writable path per run. Do not use this force switch to prescribe multi-row splits: it disables streaming for those windows. Run in table order with `pin=0,1,1,1,0` respectively. Check the same placement and lane diagnostics as above, including the force marker and full 106.8 GB registration for mapped runs. Save stdout as `scores` and the binary trace as `route.bin` in each run directory. Keep stderr separately.
3. Run `python3 tools/maya_placement.py left mapped few repeat right` with the five directories to generate CSV, or omit arguments to summarize [the recorded results](data/maya-placement.csv). The [parser](../tools/maya_placement.py) checks fixed residency, reconstructs expected stream masks in pick order and checks both expert counts against engine totals per text. The trace precedes the split; masks are inferred, not a device log. Times and counters are totals per 96 positions. Differences are relative to the first mapped run. SHA-256 columns cover the initial header, raw per-text records, one mask byte per layer record and concatenated fingerprint bytes in printed order. `warm` is retained for checks only.

## Fixed windows: matching placements, uneven speedups

**Do not promote this split.** Reading directly from mapped memory improved aggregate fixed-row throughput, but the result depended on the text and window width. At widths 3 and 6, code lost 4.61% and 3.42%. Both comparisons also failed the 3% repeatability gate. These are teacher-forced rows, **not generated tokens**, and the plans do not invoke any tools.

| Texts | Staged A1 | Mapped B1 | Mapped B2 | Staged A2 | Row rate | Both B beat both A |
|---|---:|---:|---:|---:|---:|---:|
| Code | 54.18 | 51.78 | 52.46 | 54.28 | +3.28% | 26/36 |
| Plans | 53.38 | 48.49 | 49.24 | 53.72 | +8.40% | 33/36 |
| Combined | 53.78 | 50.13 | 50.85 | 54.00 | +5.76% | 59/72 |

Mean ms/row, in process order. Rate compares the slower B with the faster A by total time. The 12 texts repeat at six widths; these are not 72 independent tasks. Median sequence times in ms/row were 51.43 / 48.54 / 49.91 / 50.67 for code and 50.05 / 45.60 / 46.36 / 49.17 for plans. Each width below has six sequences per domain. Drift is the larger/smaller aggregate time minus one within each pair.

| Width | Code rate | Code drift A / B | Plan rate | Plan drift A / B |
|---:|---:|---:|---:|---:|
| 1 | +1.27% | 2.37 / 4.71% | +11.78% | 1.73 / 1.98% |
| 2 | +2.14% | 2.19 / 1.99% | +2.81% | 2.45 / 1.46% |
| 3 | −4.61% | 2.33 / 6.26% | +1.88% | 2.49 / 2.13% |
| 4 | +4.67% | 0.01 / 2.45% | +8.49% | 2.66 / 2.68% |
| 6 | −3.42% | 7.54 / 2.50% | +4.47% | 4.36 / 3.04% |
| 16 | +5.43% | 5.67 / 4.51% | +14.39% | 0.43 / 1.99% |

**What stayed fixed.** All four runs matched on the pre-split routes, published slot assignments, top IDs, printed margins and losses, and all 7,488 full-vector fingerprints (6,912 measured and 576 warm-up). Mean measured NLL was 1.77299. Excluding warm-up, each run sent 984,865 picks to CPU and 528,640 picks shared 212,773 streamed expert slots. The host published direct matrix pointers for **zero** of those slots in A and **all** in B. That represents 1,518,880,020,480 logical bytes per run, not measured bus traffic. The trace observes the host plan, not GPU completion. Matching fingerprints on this sample do not guarantee deterministic FP16 expert GEMMs or equivalent live answers.

At width one the routes and fingerprints matched the earlier `few` run, including warm-up. Across widths the final adaptive control above matched every **measured** printed triple and per-sequence expert count, but not two warm-up sequences (192 triples, five top IDs). The first adaptive control and the adaptive mapped run differed from this fixed split on 187 and 244 measured top IDs respectively. The adaptive runs had no vector fingerprints and used different instrumentation and settings. Do not subtract these experiments to estimate a causal effect.

**Long waits remain in the totals.** Each run logged one 200 ms host polling timeout, at pull sequence 26286 / 27072 / 8856 / 26245. The observed completion number initially lagged by 64 (one ring length). It matched at worker join, 1342 / 1064 / 1656 / 1665 ms after job start. Those elapsed times include other work; they are neither GPU copy times nor additional waits to add to the table. The engine then stopped polling this completion flag. The first disabled sample was the next record in all four cases, during warm-up in B2. Other slow sequences occurred after polling stopped. Neither PCIe nor trace I/O is established as the cause.

### Reproducing the window diagnostic

1. Apply [the windows patch](../tools/maya-windows.patch) **after** both single-row prerequisites above, then rebuild. As before, the measured HIP executable (`3fe8394f672b`) used the experimental branch. On the public base we tested patch application and the CLI with a CPU stub, not a second HIP build. Use only in an isolated test process: the environment flag also changes the engine's placement policy.
2. Use the full [input schedule](data/maya-fixed-ids.csv) and fixed-feed command above. Replace `DS4_TEST_FIXED79=1` with `DS4_TEST_FIXED81=1`, set `DS4_LAND=0 DS4_RECENT=0 DS4_ROUTE_TRACE="$run/route.bin"`, leave `DS4_STREAM_FORCE` unset, and run fresh processes with pin **0, 1, 1, 0**. Use separate directories; save stdout as `scores` and stderr as `engine.log` in each. Check the same residency, lane checks and pinning as before, the `fixed81: token=0000011 window=frozen-right79-us` marker and 40 forced layers. Inspect `pull81:` timeout and join lines separately.
3. Width one streams the first miss only for five or six misses. Larger windows group misses by expert, preferring higher frequency then lower ID. The patch freezes rounded costs from the last adaptive control, not the candidate. It minimizes the slower of CPU and pull time plus GPU time over 0–16 eligible slots, taking the first minimum. Forcing the token table alone would suppress multi-row streaming.
4. Run `python3 tools/maya_windows.py left mapped repeat right` with the four directories to generate CSV. The [parser](../tools/maya_windows.py) reconstructs the plan and checks 115,440 layer records per run against slot masks, pick destinations, source type and engine totals. Without arguments it summarizes [the recorded data](data/maya-windows.csv). Times and counts are totals per 96 positions. `assigned` counts streamed picks, `logical` counts expert bytes once per streamed slot, `first_off` is the first global disabled sequence number or zero if no transition in this text. `fingerprints`, `triples` and `flips` count differences from A1. SHA-256 covers the initial header, raw pre-split records, plans (little-endian 32-bit blob length and mask, then signed slot bytes), and concatenated fingerprint bytes separately. Keep `warm` for validation only.

## Timing the CPU and GPU during expert transfers

On 2026-12-27 the fixed-window timing probe (82) matched all 115,440 completion numbers. HIP reported a 25 MHz wall clock. Host brackets placed it between 24,999.65 and 25,000.18 kHz. At width one, median CPU expert compute took 1.480 ms and the GPU operation 1.398 ms per layer with a transfer. At width 16 the medians were 9.793 and 6.600 ms. The two lanes overlap. The device interval includes waiting for the host to publish data.

Two long gaps included 1,489 and 1,225 ms inside that GPU operation. A third, 558 ms, occurred with no expert transferred. Page migration coincided with the three gaps. It occurred without comparable stalls as well. These observations cannot establish a driver fault. No kernel or driver settings were changed.

### Publish the first matrix early

In experiment 83 the CPU made each staged RAM matrix available as soon as it was copied. The [four processes](data/maya-early.csv) followed control, variant, control, variant. The faster control for each subset is the reference. All four agreed on routing, destinations and output fingerprints including warmup.

| Fixed inputs | Control 1 s | Early 1 s | Control 2 s | Early 2 s | Gain 1 | Gain 2 |
|---|---:|---:|---:|---:|---:|---:|
| Code, one row | 49.399 | 46.167 | 48.858 | 46.903 | +5.83% | +4.17% |
| Plans, one row | 48.288 | 44.330 | 47.836 | 45.089 | +7.91% | +6.09% |
| All measured feeds | 368.008 | 349.712 | 357.312 | 357.477 | +2.17% | −0.05% |

The repeat lost the overall gain. The [one-row variant](../tools/maya-one-row.patch) restricts the change to token requests. In live test 84, B1 decoded at 18.66 tok/s in 854.98 s and passed ten tests without the exporter. A1 decoded at 19.08 tok/s in 775.91 s with incorrect dates and unchanged configuration. Each hit the output limit once. Both are rejected. To reproduce the scheduling change, apply **either** the [general patch](../tools/maya-early-ram-publish.patch) **or** the one-row variant to Maya 48e7fc22b7821641eaef1f323f15aa414a63a418, rebuild, and set `MAYA_DS4_EARLY_RAM_PUBLISH=1` for the variant only. These standalone patches apply and reverse on that revision. Measurements used instrumented builds on the experimental branch with staged reads. Mapped reads bypass that copy.

### HIP workgroup count

![Transfer timing versus full feed timing](img/maya-grid.svg)

In experiment 85 the grid changed every feed, alternating 60 groups with 32, 16, 8 and 4. A second process shifted the sequence by one feed. Both processes matched all 7,488 reference fingerprints, top IDs and placements, including the first six warmup sequences. Each grid has 666 matched measurements after warmup. All stalls remain in the totals.

| Groups | GPU median gain | Full aggregate gain | Paired median, control first | Paired median, control last |
|---:|---:|---:|---:|---:|
| 32 | +4.778% | +0.033% | +1.961% | −1.799% |
| 16 | +10.381% | +0.109% | +1.989% | −1.746% |
| 8 | +11.510% | +0.193% | +2.075% | −1.712% |
| 4 | +2.859% | +0.136% | +1.976% | −1.812% |

The order effect dwarfs the change in total time. Keep 60 groups. The [per-width CSV](data/maya-grid.csv) uses width 0 for all widths. Gains are control time divided by candidate time minus one. The GPU calculation sums raw wall-clock ticks over 40 layers per feed.

For an isolated **HIP gfx906 test build only**, apply [the grid probe](../tools/maya-grid.patch) after the three window diagnostic patches above. Run the same full schedule twice with pin 1, `DS4_TIME82=1`, first `DS4_GRID85=0` then `DS4_GRID85=1`. Leave `DS4_BLOCKS82` unset. Start each in a separate empty writable directory with absolute paths for the model and inputs. Save scores, engine.log and route.bin as above. The probe creates stamps.bin there and refuses to overwrite it. Run `python3 tools/maya_grid.py left_dir right_dir` for the CSV. The [reader](../tools/maya_grid.py) checks timing, actual device grids and the archived route, placement and logits hashes. The measured HIP build (`4ca6c5f8ecb7`) wrote the binary trace at a mounted path. The public port changes the output location and was checked for patch application and reversal only. We ran the reader on the original recordings.

### Mapped expert reads

Experiment 99 tests whether the GPU can skip per-matrix readiness checks when all three matrices already have direct mapped addresses. The CPU publishes a slot mask with the addresses before releasing the sequence number. The GPU still waits for the sequence. Storage reads, calibration and incomplete mappings retain the per-matrix checks. The CPU reader still performs its usual work.

Apply [the experimental direct-read patch](../tools/maya-direct.patch) after the grid probe in an isolated HIP test build. Repeat the two schedules above with the same shifts. Both use 60 workgroups. The candidate runs on alternate feeds and the shifts swap their order. The high byte records 61 when the device uses the mask and 60 otherwise. Use `python3 tools/maya_grid.py --direct left_dir right_dir` for fully mapped runs. The reader expects the candidate marker on every streamed candidate layer and rejects ordinary grid traces. The public patch series applies and reverses cleanly. The isolated HIP build (`0bc88e1e2c6d`) completed both passes. As in 85, only the output path was adapted for the public trace writer. Both passes matched all 7,488 reference fingerprints, top IDs and placements, with 115,440 completed layer records per pass.

![Timing of direct reads at six widths](img/maya-direct.svg)

| Width | Paired feeds | Full aggregate | Device median | Control first | Control last |
|---|---:|---:|---:|---:|---:|
| All | 2664 | +0.053% | +1.846% | +0.150% | -0.139% |
| 1 | 1152 | 0.000% | +2.705% | +0.082% | -0.088% |
| 2 | 576 | +0.095% | +1.556% | +0.335% | -0.369% |
| 3 | 384 | +0.050% | +1.515% | +0.249% | -0.179% |
| 4 | 288 | -0.041% | +1.455% | +0.114% | -0.192% |
| 6 | 192 | +0.215% | +1.464% | +0.005% | +0.020% |
| 16 | 72 | +0.049% | +1.512% | -0.159% | +0.288% |

The [paired measurements](data/maya-direct.csv) total 346.193 seconds in the control and 346.008 seconds with the mask. The device operation improved consistently, but the median full-feed change switched sign with process order. Width four regressed slightly. Keep the original synchronization. These fixed feeds measure verification time and do not establish an agent throughput gain.

### CPU rows per job

Experiment 101 changes the number of matrix rows assigned to each CPU worker job in the IQ gate/up and down projections. Keeping expert placement and GPU workgroups fixed isolates CPU scheduling. Smaller jobs can reduce time spent waiting for the last worker and add dispatch overhead.

For an isolated diagnostic build apply [the job patch](../tools/maya-jobs.patch) immediately after the grid probe on a fresh checkout. Omit the direct-read patch. Follow the grid probe schedule and shifts with 15 CPU workers. Each feed uses one size across its 40 layers. The cycle is 64, 16, 64, 24, 64, 32, 64, 48 rows. The second pass advances by one entry. The GPU stays at 60 groups. The high byte records the size consumed by the IQ dispatcher or zero for an idle CPU lane. The test stops if the dispatcher is bypassed on an active layer.

Run `python3 tools/maya_jobs.py left_dir right_dir` for the CSV. The [reader](../tools/maya_jobs.py) requires matching placements and reference output hashes. CPU medians use the sum of active layer compute intervals per feed. Full times include waiting and logits readback. The public patch applies and reverses on the pinned base. The measured HIP build (`05fc02531281`) used the mounted trace path. Both schedules completed 115,440 layer records and matched every reference placement, top ID and all 7,488 fingerprints. Each size has 666 matched feeds after warmup.

![CPU work size and order effects](img/maya-jobs.svg)

| Rows per job | Full aggregate | CPU median | Control first | Control last |
|---|---:|---:|---:|---:|
| 16 | -1.759% | -1.940% | -2.517% | -0.763% |
| 24 | -0.544% | -0.563% | -1.315% | +0.479% |
| 32 | +0.149% | +0.101% | -0.756% | +0.968% |
| 48 | +0.135% | +0.371% | -0.563% | +1.122% |

Keep 64 rows. Both 32 and 48 show small aggregate gains but lose when the control runs first. The [breakdown by verification width](data/maya-jobs.csv) shows that the 48-row order effect persists across all six widths. No live throughput improvement is established.

## CPU kernels, cache reuse and draft confidence

**Compiler comparison, experiment 102.** Keep the existing GCC build. The 15-worker IQ1_S benchmark found no consistent benefit from targeting Broadwell globally. AMD Clang lost over a third of throughput on the two- and four-activation inputs. This test covers a CPU kernel only.

Each column denotes blocks per row × activations. Values are median speed changes over 12 comparisons against the faster of two adjacent generic GCC controls. Each trial processes 122,880 synthetic rows in jobs of 64. The four candidates matched the reference bit for bit over all six shapes and four accumulation settings before timing. Timings use accumulation mode 3.

| Compiler flags | 9 × 1 | 9 × 2 | 9 × 4 | 20 × 1 | 20 × 2 | 20 × 4 |
|---|---:|---:|---:|---:|---:|---:|
| GCC tune | -1.64% | +1.28% | +0.14% | -1.10% | +1.10% | -4.57% |
| GCC arch | -1.28% | +1.13% | +0.14% | -1.17% | +1.18% | -3.72% |
| Clang | -3.03% | -38.08% | -36.66% | -3.58% | -39.45% | -36.43% |
| Clang arch | -2.64% | -37.01% | -37.44% | -4.07% | -37.79% | -37.50% |

The reference is GCC 13.3 with AVX2, FMA and F16C enabled on the kernel. Tune adds `-mtune=broadwell` and arch adds `-march=broadwell`. Clang is AMD Clang 24.0.0git (`d6f6cb691863`). The [288 comparisons](data/maya-compilers.csv) use compiler IDs 1–4 in table order. Regenerate the summary with `python3 tools/maya_compiler_results.py`.

To rerun on equivalent hardware, use the same pinned upstream source as experiment 86. The [generator](../tools/maya_compilers.py) uses the existing checked kernel fixture. The [build script](../tools/maya_compilers.sh) expects an empty scratch directory, GCC and Clang with C++20, one worker per even logical CPU from 0 to 28 and a coordinator on CPU 1. Set `CLANGXX` to the AMD compiler path.

```bash
root=$PWD
scratch=$(mktemp -d)
python3 tools/maya_compilers.py "$MAYA_SOURCE" > "$scratch/source.cpp"
(cd "$scratch" && bash "$root/tools/maya_compilers.sh" < source.cpp > results.csv)
```

**AVX2, experiment 86.** Six IQ1_S variants agreed bit for bit in 344,064 comparisons on synthetic inputs, over four accumulation settings. The single-thread test uses 1,024 rows, 9 or 20 blocks and 1, 2 or 4 activations. Each of nine rounds brackets each candidate with the original kernel and compares against the faster control. No single-activation variant consistently improved both lengths. Specializing the block count won 9/9 with four activations and 20 blocks (+3.5% median), but only 6/9 with nine blocks (+0.6%). This does not justify a general replacement.

Generate the [microbenchmark](../tools/maya_iq1.py) from a local checkout of Maya 48e7fc22b7821641eaef1f323f15aa414a63a418. The generator verifies the complete source hash before printing it. We compiled with GCC, pinned the benchmark to one Broadwell logical CPU and used the same compiler flags for every variant. The [paired timings](data/maya-iq1.csv) are microseconds per call, eight calls per timing. Variants 1–6 specialize the block count, then respectively try that specialization alone, AVX2 gather, prefetch, five-block segments, two-way unrolling and a tree reduction.

```sh
python3 tools/maya_iq1.py "$MAYA_SOURCE" > iq1-bench.cpp
g++ -std=c++20 -O3 -march=broadwell -fno-fast-math iq1-bench.cpp -o iq1-bench
taskset -c "$CPU" ./iq1-bench
python3 tools/maya_sweeps.py
```

**Cache simulation, experiment 87.** The archived agent trace contained 1,589,917 distinct nonresident groups counted per layer and window. With one, two, four or eight *additional* slots per layer the LRU simulation reused 3.74%, 6.72%, 11.30% or 18.03% of these groups. It treated about 29% of candidates as streamed, preferring higher frequency then lower expert ID, and protected the current window. These estimates omit the cost of displacing static slots, copy traffic and competition for memory. No throughput gain is claimed.

**Fixed-capacity cache replay.** The [simulator](../tools/maya_cache_replay.py) replays 14,897 rows from an older trace that mixes prompt and decode. The [aggregate table](data/maya-cache-replay.csv) reports decimal MB per evaluated row. PCIe traffic is a subset of host traffic. All policies use the 105 planner. The reference uses observed residency. Replacement policies reserve one static entry and one spare per layer, start 767 dynamic entries empty and keep only experts already selected for transfer. Initial rank is unknown, so the static entry uses the lowest initial expert index.

| Simulated policy | Host MB/row | PCIe MB/row |
|---|---:|---:|
| Recorded residency | 762.59 | 228.55 |
| Least recently used | 707.73 | 212.29 |
| Least frequent over 8 windows, break transfer ties by frequency | 680.95 | 204.25 |
| Least frequent over 32 windows, break transfer ties by frequency | 666.08 | 199.91 |
| Same policy, 64 windows | 665.24 | 199.62 |
| Same policy, 128 windows | 666.64 | 200.01 |
| Filter admissions, 8 windows | 697.56 | 209.19 |
| Filter admissions, 32 windows | 704.54 | 211.41 |
| Filter admissions, 64 windows | 713.89 | 214.26 |

Extending history from 32 to 64 windows cut modeled PCIe traffic by just 0.15%. Refusing to evict a more frequent resident reduced admissions from 379,287 to 73,412 at 32 windows but increased PCIe traffic by 5.75%. Keep the live policy unchanged. For comparison, the A1 cache repeat would need a 25.6% reduction in effective time per verified row to reach 30 tok/s at unchanged rows per token. Traffic and time need separate measurements.

The 32-window policy reduces modeled PCIe traffic by 12.5%. It requires RAM copies for replaceable entries. The trace cannot measure synchronization, memory pressure, changes in generated text or elapsed time. Run `python3 tools/maya_cache_replay.py` to check the arithmetic from the published counts. Full replay requires the private routing trace.

#### Moving expert slots toward layers with longer waits

![Mean sampled wait per row in each layer of the general agent and coding sessions](img/maya-layer-waits.svg)

[Simulator](../tools/maya_layer_budget.py) · [Per-layer counts](data/maya-layer-budget.csv) · [A1 timings](data/maya-stages-114-a1-solo.csv) · [B1 timings](data/maya-stages-114-b1-solo.csv)

Within each expert format, shift four dynamic slots per layer from the bottom quarter to the top quarter of the ranking. Moving 40 slots this way preserves both the 767-slot total and the exact byte budget. The wait rankings average the final CPU wait divided by window width over decode samples from experiment 114. They measure one session, so width four means four verification rows, not four concurrent users.

The reuse policy estimates pull savings for adding four slots and the cost of removing four on the first half of the 3,630 windows. It greedily pairs distinct layers of equal format with positive net savings. All policies start the second half with empty dynamic slots and use 32-window frequency. This older trace mixes prompt and decode. The held-out 6,255 rows give the following simulated traffic.

| Ranking | Host MB/row | PCIe MB/row |
|---|---:|---:|
| Unchanged | 691.499 | 206.870 |
| Earlier layers first | 692.700 | 207.275 |
| Longest A1 wait | 693.196 | 207.473 |
| Longest B1 wait | 693.405 | 207.432 |
| Predicted net reuse | 688.434 | 205.990 |

The best traffic reduction was 0.43%. This does not measure changes in time spent waiting for the CPU. The observed waits and the replay come from different runs. A concurrent service needs its own timings and a live comparison before adopting a new split. Run `python3 tools/maya_layer_budget.py` to check the totals or supply the private trace to regenerate the counts.

#### Experiments 159–160 · Comparing the first and last 20 layers

[Matched observations and capacity search](maya-halves159.md) · [Width breakdown](data/maya-halves159.csv) · [Training costs](data/maya-capacity160-curves.csv) · [Evaluation counts](data/maya-capacity160.csv)

![Early and late waits per verification window, matched by width](img/maya-halves159.svg)

At the same mix of widths 1–6, the early layers spent 29.5% longer in the transfer stage in A1 and 35.3% longer in B1. The corresponding differences in final CPU wait were 5.8% and 15.9%. These are single-session observations from 114. The separate route replay compared 25 capacities per layer. With voting, the fitted allocation reduced planned transfers from 197.457 to 197.404 MB/row versus an even split on the last interval, while adding 138 CPU expert-row assignments. Test the simpler even split first.

#### Experiment 161 · Change expert capacity once at load time

The [isolated placement trial](maya-even161.md) moves 56 dynamic slots while keeping the same 5,453,383,680 bytes, one static expert and one spare per layer. Its three startup reports must agree on prompt borrowing, draft allocations and CPU copies. With rank131 held fixed, the replay predicts 201.265 → 200.265 MB/row and 420,595 → 418,143 CPU assignments. These estimates give no device timing or quality result.

#### Predicting the next layer without sending speculative copies

![Hit rate and coverage for predicting a nonresident expert](img/maya-predict.svg)

The [next-layer router pilot](maya-next184.md) measures a different predictor using the actual next gate on the current normalized input. Its CPU tests and Linux link check are complete. No Radeon hit rate is available yet.

[Replay code](../tools/maya_predict.py) · [Raw counts for both width groups](data/maya-predict.csv). Run `python3 tools/maya_predict.py` to validate the counts. To refit with NumPy, pass the private routing trace. Neither weights nor requests are published.

For each adjacent layer pair fit a ridge regression on expert multiplicities over the first 1,815 windows (penalty 16, unpenalized intercept). Evaluate on the next 1,815 with cold 32-window frequency caches. Before revealing the target route, exclude resident experts and choose at most one candidate. The combined score adds previous-window frequency times current width divided by 128 to the regression score. The width is known from the preceding layer. Scores are not probabilities. Widths 1–6 include speculative verification and may also include prompt work.

| Predictor, widths 1–6 | Guesses | Needed by next layer | Already planned GPU pulls | Unused |
|---|---:|---:|---:|---:|
| Frequency only | 69,147 | 10,379 | 9,124 | 58,768 |
| Previous layer only | 69,147 | 38,327 | 23,018 | 30,820 |
| Combined | 69,147 | 38,925 | 24,890 | 30,222 |
| Combined score ≥1.5 | 16,383 | 11,494 | 8,927 | 4,889 |
| Combined score ≥3 | 1,039 | 831 | 730 | 208 |

Training directly on the planner's pulls matched 19,439 of 69,147 guesses. An exact previous-layer lookup issued only 67 guesses. The threshold sweep is exploratory and shares one evaluation suffix. A score of at least 3 matched 70.3% of issued guesses to planned pulls but covered only 0.46% of all 159,708 pulls. CPU-assigned experts count as needed, yet copying them adds PCIe traffic under unchanged routing. No predictor ran on the GPU. The replay excludes inference cost, cache pollution from new copies and overlap time. Keep automatic speculative transfers off.

#### Predicting which transferred experts to keep

![Transfer volume for five retention policies](img/maya-retention.svg)

[Simulator](../tools/maya_retention.py) · [Per-layer totals for 14 policies](data/maya-retention.csv) · [Opt-in lab patch](../tools/maya-rank131.patch)

Use the same split and cold start as the layer budget replay. Each layer retains its original capacity. Score only eligible victims, protecting current hits. The order variants also rank current misses of equal multiplicity before the planner transfers its chosen count. No prefetch is issued. Different evictions can affect future miss counts. The held-out suffix was also used for other exploratory comparisons, so it is not an independent confirmation.

Train ridge regression with penalty 128 and a free intercept on binary presence in one layer. The target counts visits in the next four windows of the target layer. The last training feature window is index 1,810 and its targets end at 1,814, before evaluation starts at 1,815. The full blend averages predictions from the current and preceding layers, using the current layer alone for layer zero. Add the previous 32-window count divided by eight. The compact model uses just the current layer and rounds the intercept and coefficients in units of 1/4096.

| Policy | Host MB/row | PCIe MB/row |
|---|---:|---:|
| 32-window frequency | 691.499 | 206.870 |
| Blend for eviction only | 678.310 | 202.832 |
| Blend for eviction and transfer ties | 672.207 | 200.999 |
| Fixed point for eviction and transfer ties | 672.717 | 201.265 |

The compact model reduced simulated PCIe traffic by 2.71%. It uses 11,827,200 bytes of host coefficients. At runtime the CPU adds one row per distinct expert in the current window to the intercept. The score includes 512 times recent frequency. Changing transfer order can change floating-point results, so live task checks remain necessary.

**Reproduction.** Run `python3 tools/maya_retention.py` to validate the public aggregates against all 40 reference layers. With NumPy, supply the private trace and a new private output path as arguments to regenerate the CSV on stdout and the little-endian signed 16-bit table on disk. Tables are model-specific and can encode routing history. They are excluded from publication. Apply trial 131 after 105 and 123, without 128. Set `DS4_TEST_RANK131` to the table path and verify the ready marker and 40 layer markers. Unset the variable to restore 123. A missing or malformed-length table cannot count as a predictor trial.

**131 A1 solo · All four answers passed.** The binary (`012bd15ef84b`) loaded the fixed-point table once and scored all 40 layers. It used the one-reader startup settings of 130, with second-stream fetch off. All 40 first landings matched and there were no allocation failures. The shell returned the correct table and a warning for line 200. Manual review confirmed the script wrote the warning to stderr and the Spanish status note matched the saved configuration.

Decode reached **22.610 tok/s** over 10,283 measured tokens. Turn rates were 21.18, 23.22, 22.01 and 24.22. Effective time per verified row fell from 38.46 ms (123 repeat) to 37.60 ms. At unchanged rows per token, 25 and 30 tok/s require 34.00 and 28.33 ms respectively. The request paths differ, so one pass cannot isolate the predictor's contribution.

Median TTFT was 6.27 s. Task time was 702.4 s after 139 s startup, compared with 701.8 s for 123 repeat. GPU energy including gaps rose from 28.09 to 28.60 Wh. After first tokens the card averaged 149.0 W and 0.1517 tok/J. [Samples](data/maya-power-131-a1-solo.csv) · [Request windows](data/maya-power-131-a1-solo-requests.csv)

**131 B1 solo · All five replies and 16 tests passed.** The same binary logged the predictor on all 40 layers. The first landing per layer matched and there were no allocation failures. The exact rename, bug fix, exporter and final summary passed. Engine decode reached **23.923 tok/s** over 12,191 measured tokens. Turn rates were 21.12, 29.00, 26.82, 22.99 and 21.52. One of 18 qualifying requests fell below 20. The 25 tok/s session target requires 34.45 ms per row at this acceptance rate. Measured cost was 36.01 ms.

| Coding run | Rows/token | Draft acceptance | Effective ms/row | Median TTFT | Task seconds | GPU Wh | After first tokens, tok/J |
|---|---:|---:|---:|---:|---:|---:|---:|
| 123 solo | 1.177 | 79.2% | 37.79 | 4.45 s | 953.8 | 39.03 | 0.1516 |
| 131 solo | 1.161 | 81.5% | 36.01 | 3.82 s | 794.2 | 32.82 | 0.1588 |

The new run used 22 tool calls versus 25 and generated 2,313 fewer measured tokens. Its shorter task and lower GPU energy therefore reflect a different path as well as a faster decode. Startup was 139 s, excluded from both task time and energy. [Samples](data/maya-power-131-b1-solo.csv) · [Request windows](data/maya-power-131-b1-solo-requests.csv)

**131 B1 repeat · Exact rename failed.** The engine reached 25.814 tok/s over 17,059 measured tokens. The run passed 15 tests, but the task required preserving every character outside three substitutions. Comparing the expected and returned files found one missing final newline. The run stays outside verified records. One request hit its length limit during turn two. Draft acceptance rose to 86.0% and effective cost fell to 34.48 ms per row. The changed output and acceptance rate limit the comparison.

Median TTFT was 1.80 s. Task time reached 945.3 s after 139 s startup and GPU energy including gaps was 40.16 Wh. All 40 layer markers and first landings passed. [Samples](data/maya-power-131-b1-repeat.csv) · [Request windows](data/maya-power-131-b1-repeat-requests.csv)

**Why the repeat looked faster.** Turn two grew from 24.2% to 42.1% of measured tokens. At 94.2% draft acceptance it was also the fastest turn. Weighting each repeat turn's seconds per token by the original token counts gives 12,191 / Σ(original tokens per turn / repeat rate per turn) = **24.45 tok/s**. This accounts for about 72% of the apparent speed gain through the change in turn lengths alone. The remaining difference still includes different text and acceptance within each turn. Both sessions used the same executable and settings.

| B1 turn | Original tokens | Repeat tokens | Original tok/s | Repeat tok/s | Drafts kept, original → repeat |
|---|---:|---:|---:|---:|---:|
| 1 | 1,943 | 1,275 | 21.119 | 20.926 | 72.1% → 70.4% |
| 2 | 2,948 | 7,179 | 29.002 | 30.409 | 90.9% → 94.2% |
| 3 | 407 | 377 | 26.817 | 25.152 | 90.7% → 82.3% |
| 4 | 6,564 | 7,916 | 22.992 | 23.705 | 79.2% → 81.2% |
| 5 | 329 | 312 | 21.524 | 20.916 | 78.5% → 76.2% |

Source data from [request timing](data/maya-resume.csv) and [verification counters](data/maya-decode.csv), using the same 32-token minimum as the session table.

[Reconstruction by turn and client interval](maya-rounds142.md) · [Numeric results](data/maya-rounds142.csv) · [Direct counter patch for future runs](../tools/maya-rounds142.patch)

The failed B1 repeat produced 22.16% more tokens per estimated round and took 13.21% longer per round than the passing run. It used the same binary and required 22.36% more GPU energy overall. The [round audit](../tools/maya_rounds142.py) keeps it separate from valid results.

![Why the coding repeat looked faster](img/maya-rounds142.svg)

The [first text or tool-call audit](maya-visible146.md) matches all 60 client requests against these sessions. The median for a first text or tool-call entry was 17.72 s in A1 and 11.31 s in B1. The earlier first-payload medians of 6.27 s and 3.82 s include reasoning. [Paired timings for both passing sessions](img/maya-visible146.svg).

The [client timing audit](maya-stream144.md) finds that three requests accounted for 68.5% of all initial waits in A1 and 76.6% in B1. The [task time chart](img/maya-stream144.svg) holds those waits fixed in a hypothetical 30 tok/s scenario. Endpoint and gap measurements are separate from engine timing.

**Prompt lookup already contributes to both workloads.** Within measured requests, lookup supplied 716 of 6,847 accepted drafts for the agent (10.5%) and 2,440 of 8,639 for the verified coding session (28.2%). In the failed coding repeat it supplied 6,147 of 12,994 (47.3%). In turn two alone, lookup kept 4,553 of 4,653 proposals in that repeat, versus 1,559 of 1,657 originally. These shares describe accepted drafts. Measuring the speed benefit would require replaying identical requests with lookup disabled. [Counts by turn and source](data/maya-draft-sources.csv) sum to the kept and offered columns for the corresponding measured spans.

#### Can shorter draft windows reach 30 tok/s?

We replayed the two verified 131 sessions, omitting warmup and requests below 32 tokens. We counted the first mismatch separately from later positions in that round. For each hypothetical saving of S rows, the estimate is measured tok/s × verified rows / (verified rows − S). This assumes the same output, round count and average cost per row. Narrower windows can raise that cost. Both scenarios need advance knowledge of the mismatch and include lookup and DSpark. Neither is a measured acceleration.

| Task | Measured tok/s | Rows after first mismatch | Modeled tok/s removing those rows | All unaccepted rows | Modeled tok/s removing all unaccepted rows |
|---|---:|---:|---:|---:|---:|
| A1 | 22.610 | 608 | 23.807 | 1,819 | 26.612 |
| B1 | 23.923 | 717 | 25.199 | 1,967 | 27.784 |

Even in the second scenario, 30 tok/s requires about 33.35 ms per remaining row, down from 37.60 ms in A1 and 36.01 ms in B1. Counts use the engine's verified rows directly, including its span boundary conventions.

**What a confidence cutoff can actually identify.** Stop before the first verified DSpark position with logged confidence below the threshold. Count the accepted and unaccepted positions removed from each recorded prefix. At 0.70, A1 would lose 668 accepted positions while avoiding 655 unaccepted positions. B1 would lose 650 and avoid 677. The lost positions may need extra rounds. These counts cannot predict the next round after a change. Lookup proposals have no confidence field and remain unchanged. Keep the existing cutoff for now and prioritize reducing verification cost per row.

[Counts at four cutoffs](data/maya-draft-trim.csv) · [Calculation](../tools/maya_draft_trim.py). Run `python3 tools/maya_draft_trim.py` to check the published aggregates and regenerate the estimates. Passing the private directory containing the two live131 solo folders regenerates the counts, checking every span against the engine counters.

#### Experiment 133 · Pair independent PCIe reads (host checks only)

[HIP patch](../tools/maya-pair133.patch) · [Host loop test](../tools/maya_pair133.py)

The fetch kernel reads two 16-byte vectors a grid stride apart before issuing their stores. Adjacent lanes still read adjacent vectors. The final partial iteration handles a single vector. The original matrix readiness checks, barriers, destination selection and completion signals stay in place. The compiler may reorder instructions or increase register usage. Check generated gfx906 instructions and occupancy before interpreting any timing change.

Apply the patch on top of the rank 131 source with the original PCIe header (SHA-256 `e2c1c5b6cc3eff6015499ef195c3ef20b5c0eb1ea6fb4b1de577ab4a8f0e44ce`). Compile the HIP model translation unit with `-DDS4_TEST_PAIR133=1`. Omit the define and rebuild for the control, or revert with `git apply -R` on the patch. Leave experiment 116 disabled. No released binary uses this change.

Run `python3 tools/maya_pair133.py` with a C++17 compiler. Each branch passed 799 host cases checking every read and write index, zero length, partial grids and full expert sizes. Patch reversal restored the original header. The [full HIP build](maya-fetch-hip.md) passed. Memory ordering on device, performance and quality remain unverified. Compare matched prefixes first, then run A1 and B1 separately with rank 131 settings and record answer checks, TTFT, wall time and GPU energy.

#### Experiment 134 · Queue CPU inputs only for wider windows (host checks only)

[Selector patch](../tools/maya-xq134.patch) · [Host test and width counter](../tools/maya_xq134.py) · [Round histogram](data/maya-xq134.csv)

Experiment 98 put every eligible input row on the worker queue. The CPU already allows each expert to proceed once its inputs are ready. Experiment 134 tests whether to use that queue only when at least four distinct input rows actually reach the CPU. Shorter groups retain serial input preparation. The threshold is a hypothesis about scheduling overhead. The patch changes neither the quantizer nor the expert ranking.

| Verified 131 session | Logged rounds | Width ≥4 | Rows represented | Verified rows outside the log |
|---|---:|---:|---:|---:|
| A1 | 3,240 | 1,305 | 11,906 | 191 |
| B1 | 3,405 | 1,446 | 14,011 | 142 |

For measured requests, width is one plus the number of draft positions verified in the round. The eligible count is an upper bound within logged rounds. Some routed rows need no CPU expert. The trace cannot tell which layers would cross the threshold. Unassigned rows stay outside this histogram.

Apply to rank 131 alone. Hold `DS4_CPU_FLOW=1` and `MAYA_DS4_LANE_PAR_QUANT=0` fixed. Compare serial (`MAYA_DS4_LANE_XQ=0`), always queued (`MAYA_DS4_LANE_XQ=1`) and adaptive (also set `DS4_TEST_XQ134=1`). Explicitly set the test switch to zero on both controls. Keep the 132 and 133 experiments off. Start with matching prefixes and compare output and timing per verified row. Then check A1 and B1 separately with tool outcomes, TTFT, wall time and energy. Revert to the unpatched rank 131 build and previous environment.

The host test compiles the selector in isolation, checks both call sites and exercises valid, disabled and malformed flag values. Patch application and reversal reproduced the source byte for byte. Run `python3 tools/maya_xq134.py` to validate the published totals or pass the private directory of live131 solo folders to regenerate the histogram. Full engine compilation, correctness on hardware and performance remain unverified.

#### Experiment 135 · Recover a code match after repeated lines

[Experiment 180](maya-ramp180.md) compares this source offset and the original index under fixed and progressive limits. It includes a separate run through Maya’s lookup policy and synthetic round costs.

[Opt-in patch](../tools/maya-anchor135.patch) · [CPU tests](../tools/maya_anchor135.cpp) · [Replay](../tools/maya_anchor135.py) · [Results](data/maya-anchor135.csv) · [Observed lookup counts](data/maya-lookup135.csv)

A common three-token sequence can displace an earlier source from Maya's four-entry index while a file is being copied. The candidate remembers the previous source distance when eight or more tokens match. For the next window it checks one extra location against the actual history. It must match every newly appended token, at least eight tokens in all, and beat the best normal match. It keeps the original result on ties. The state resets with the request. The model still verifies every proposal it selects.

**Why keep longer windows available?** In measured requests from the two verified 131 sessions, limiting recorded lookup prefixes to seven drafts would cut 233 accepted and 73 unaccepted positions in A1, and 1,005 accepted and 193 unaccepted positions in B1. These are counts at recorded positions. Changing the window also changes where the next round starts.

![CPU replay of suffix matching with a remembered source distance](img/maya-anchor135.svg)

The B1 rename accounts for 1,559 of 2,440 accepted lookup positions. The [origin counter](maya-origin147.md) can distinguish a continuation from the current input from one copied out of the ongoing response. Historical lookup counts alone cannot make that distinction.

**Replay assumptions.** The original and patched C++ lookup implementations see only the input and the committed prefix. The test uses an eight-token minimum match, proposes up to 15 tokens and compares them with fixed target text. It appends the matching prefix plus one target token. When fewer than three drafts are available or the match is too short, a simulated fallback commits up to three correct tokens. This replaces DSpark and the online cost policy in the simulation. Each round charges one row per committed token plus one per rejected proposal. All counts include the last partial round.

| File workload | Target tokens | Rounds, original → candidate | Rows, original → candidate | Files with fewer / same / more rounds |
|---|---:|---:|---:|---:|
| Verified B1 rename in isolation | 2,215 | 197 → 180 | 2,371 → 2,359 | 1 / 0 / 0 |
| Text substitution | 257,119 | 25,184 → 22,792 | 297,578 → 286,789 | 95 / 0 / 0 |
| Continue from the midpoint | 126,541 | 40,001 → 39,985 | 152,247 → 152,195 | 9 / 83 / 3 |

The B1 file pair appeared in several successful sessions and counts once. Re-encoding the files excludes the agent's prompt, tool syntax and surrounding turns. The public cases use all 95 top-level Python files of 4,096 to 16,384 bytes under the pinned Maya tools directory. Each edit appends a suffix to the most frequent identifier-shaped word of at least six characters, including occurrences in comments. Continuations use the second half of the same files as targets. The CSV includes fallback sizes one and five and a seven-draft cap. With a five-token fallback and 15 proposals, one substitution got more rounds. The much smaller reduction in rows than in rounds limits what the result can tell us about GPU performance.

**Reproduce on CPU.** Supply a local Git repository containing Maya commit `51748ca0ee993e970e7dd15f06bbac624531e102`. The test reads the commit directly, applies the patch to temporary files, compiles both implementations and the actual DS4 lookup wrapper, runs upstream unit tests and 12,800 randomized steps for each of six switch settings, and checks byte-for-byte reversal. To replay public files, supply a local DeepSeek 3-format tokenizer from the same model pack and Python `regex`. The optional private inputs are never included in the repository.

```sh
python3 tools/maya_anchor135.py
python3 tools/maya_anchor135.py --maya "$maya"
python3 tools/maya_anchor135.py --maya "$maya" --tokenizer "$tokenizer" --sanitize
# Private fixture holders can also reproduce the B1 row and live histogram.
python3 tools/maya_anchor135.py --maya "$maya" --tokenizer "$tokenizer" --session "$session"
python3 tools/maya_anchor135.py --rounds "$rounds"
```

**Next hardware check.** Rebuild the DS4 executable with the patch and leave the other 131 settings unchanged. Compare `DS4_TEST_ANCHOR135=0`, `1`, then `0` on identical prefixes, with fixed expert profiles. In single-request serve logs, `anchor135 recovered` counts proposals improved before the cost policy chooses a window. Require exact greedy output, including trailing newlines. Then check the full B1 task and A1 control separately, measuring time to first token, task time, energy and decode. The flag defaults off. Unset it and restart to disable or reverse the patch and rebuild. No live performance, quality or energy gain has been measured for this change.

#### Experiment 136 · Pair PCIe reads with a uniform loop bound

[Standalone patch](../tools/maya-pair136.patch) · [Host copy checks](../tools/maya_pair133.py) · [Cross-compiler probe](../tools/maya_fetch_isa.py) · [Assembly metrics](data/maya-fetch-isa.csv)

Trial 133 issued two 16-byte reads before storing the results. Moving the second-read bound out of the loop gives every lane the same comparison limit. If the entire input fits in one grid stride, the paired loop runs zero times and each active lane handles its own final vector. Mode 2 also asks Clang to keep the three-matrix loop rolled.

| gfx906 compiler probe, -O3 | Vector registers | Scalar registers | Code bytes | Max loads before wait or store | Compiler occupancy |
|---|---:|---:|---:|---:|---:|
| Original | 18 | 66 | 3,620 | 1 | 8 |
| 133 | 42 | 72 | 4,104 | 2 | 5 |
| 136 mode 1 | 28 | 74 | 4,012 | 2 | 8 |
| 136 mode 2 | 26 | 51 | 2,612 | 2 | 9 |

Both optimization levels produced the same register counts and load grouping, with 704 bytes of shared storage and zero reported spills. Clang's occupancy estimate describes a resource limit. A 60-block launch on 60 compute units can average only one four-wave block per unit. The table cannot establish more active waves, higher PCIe bandwidth, or a faster agent.

The probe extracts the original kernel and data structures from the pinned Maya commit, applies one patch at a time and undoes it. It compiles device assembly for `gfx906:sramecc+:xnack-` using Clang 23.1.8 and [stand-ins for the HIP headers](../tools/maya_fetch_probe.hpp). These substitute dimensions, fences, atomics, vector types and attributes. They cannot establish runtime memory ordering, device safety or the register counts of a production ROCm build. The host checks audit every source and destination index in 799 cases per configuration, including incomplete grids. The [full HIP comparison](maya-fetch-hip.md) now uses the ROCm headers and device libraries. Neither check uses a GPU.

```sh
python3 tools/maya_pair133.py
python3 tools/maya_fetch_isa.py --maya "$maya" --clang "$clang" > probe.csv
diff -u docs/data/maya-fetch-isa.csv probe.csv
```

For the hardware test, apply the 136 patch directly to the original PCIe header on rank 131. Leave 133 unapplied. Rebuild the model with `-DDS4_TEST_PAIR136=1` for the first candidate. Omit the define and rebuild for the original. Only compare mode 2 against mode 1 once paired copies pass. Inspect the actual code object, compare fixed placements and output hashes and retain all stalls. Measure the full task, TTFT and GPU energy on A1 and B1 separately before changing any default. Reverse the patch with `git apply -R` and rebuild to remove it.

#### Experiment 137 · Quantize each hidden block on its producer

[Patch and reproduction](maya-cpu-offline.md) · [Native CPU checks](data/maya-cpu-native.csv) · [Scheduler stress tests](data/maya-cpu-offline.csv)

A worker now has the option to quantize 256 hidden values as soon as its four gate and up calls finish. This reduces jobs per eligible entry from 117 to 89 and completion increments from 36 to 9, at the cost of eight additional quantizer calls per slot. The CPU test with real operators on arm64 matched every output and quantized byte in 36 cases with generated weights. The broader synthetic test exercised 546 cases, including 134 fallbacks. The switch defaults off. Keep the hardware comparison separate from input scheduling. Physical traffic and wall time remain open questions.

#### Experiment 138 · Vote on the next experts to keep

[Method and cross-checks](maya-policy.md) · [Per-layer counts](data/maya-policy.csv) · [Time and width breakdown](data/maya-policy-blocks.csv)

A rolling history of similar routing windows supplies votes for transfer ties and eviction. With unchanged capacity in each layer, voting reduced planned bytes from 201.265 to 198.473 MB per evaluated row. All 40 layers required fewer planned transfers. Wide windows of 7–16 rows saw a 0.34% increase in bytes. Redistributing slots improved the overall result to 197.457 MB per row but increased transfers in 17 layers. Keep the two interventions separate. This replay uses mixed prompt and verification work with fixed routes. It cannot establish an answer-quality or timing change.

[The standalone patch](../tools/maya-vote138.patch) uses the current slot layout. Its CPU harness matched the ordered transfers and resident sets after every layer of all 1,815 evaluation windows. [Interleaved CPU timing](maya-policy.md#cpu-cost) still shows a cost over rank 131 on the test host. The median paired difference is 19.60 µs per row, before any real transfers or expert computation.

![Simulated PCIe changes compared with rank 131](img/maya-policy.svg)

[Weight reuse by window width and lane](maya-reuse.md) shows that 404,882 of 412,649 CPU groups serve a single row under rank 131. Only three groups exceed four rows. Moving from four to eight rows per CPU pass would save 3,433 logical bytes per evaluated row. Prioritize single-row work on CPU and preserve the device's grouped reads.

#### Experiment 139 · Sum scaled byte pairs before widening on AVX2

[Arithmetic and reproduction](maya-iq1-single.md) · [Validation cases](data/maya-iq1-single.csv)

For an IQ1_S expert serving one row, the candidate applies each scale while multiplying byte pairs. The eight partial sums fit in signed 16-bit lanes. This cuts the block's widening multiply-adds from eight to one but adds two memory operands in the GCC loop. All 79,832 single-token outputs and 3,980 fallback outputs matched in the portable and [native x86 tests](https://github.com/labteral/gfx906-stack/actions/runs/52437405231). This changes neither the requested experts nor the weight traffic. Leave the switch off until the Xeon tests establish a benefit.

A [Broadwell scheduling model](maya-iq1-mca.md) shows why the lower instruction count may not translate into shorter execution. The original scaling change leaves the busiest shuffle port close to 44 cycles per block. A [separate SIMD conversion check](maya-iq1-bench.md) now isolates one additional change while holding scaling fixed. These compiler results contain no CPU timings.

#### Experiment 140 · Reorder dense Q6_K blocks during upload

[Reproduction, limits and rollback](maya-q6.md) · [Tensor inventory](data/maya-q6-inventory.csv) · [Compiler output](data/maya-q6-isa.csv)

Each 32-weight group receives its own low and high bit planes inside a 210-byte block. Conversion takes place in the host staging buffer. On generated data 1,486,848 prompt values and 2,167,440 pre-shuffle lane sums matched. The first six-column version spilled eight registers in the eight-lane kernel. Processing each accumulator's sequence separately took this back to zero. The [full build check](../tools/maya_hip_build.py) also exercises patch composition for experiments 135–140. Timing, energy and task correctness need a fresh hardware comparison.

![Q6_K kernel resource changes](img/maya-q6.svg)

#### Experiment 141 · Group three host reads per lane

[Full HIP cross-build, patch and rollback](maya-fetch-hip.md) · [Ten compiler configurations](data/maya-fetch-hip.csv)

Compiling the complete model for gfx906 gives the three-read loop 22 vector registers and no spills. It covers 96.00% of IQ1_S and 96.97% of IQ2_XXS vectors in complete groups with 60 blocks. The tail handles the remainder. The disabled device object matched the control byte for byte. The number of bytes sent over PCIe is unchanged and hardware timing is pending.

![Compiler resources and coverage by group size](img/maya-fetch-hip.svg)

#### Experiment 143 · Match expert capacity to short windows

[Compiler results and rollback](maya-ne143.md) · [All 45 kernels](data/maya-ne143.csv) · [Logged widths](data/maya-xq134.csv)

A two-position window now has an optional two-entry kernel. The paired IQ1_S down projection rises from 47 to 62 vector registers while gate/up falls from 74 to 72. The two paths are independently selectable. The CPU simulation matched over ten million pre-reduction values. The effect on live performance and quality remains unknown.

![Short-window HIP resource comparison](img/maya-ne143.svg)

#### Experiment 145 · Share expert indices within each wave

[Checks and rollback](maya-lane145.md) · [All six compiler records](data/maya-lane145.csv)

The persistent IQ1_S gate/up kernel keeps one barrier for its shared weight table. Each wave then broadcasts the input IDs through registers. The four-entry kernel uses 98 scalar registers, up from 82. The disabled build is byte-identical to the control. With the switch enabled only one of 1,445 kernels changes on the public rank 131 tree. Whether the repeated reads of the IDs offset the saved synchronization remains unmeasured.

![Shared reads, waits and register counts by capacity](img/maya-lane145.svg)

#### Experiment 149 · Specialize the final sum for six selected experts

[Kernel comparison, tests and rollback](maya-six149.md)

The six-pick kernel kept the same order of operations in 692,224 CPU comparisons including fallback cases. It has 186 static instructions on gfx906, down from 665 in the generic kernel. Scalar load sites increased from 11 to 15. The [older stage sample](img/maya-stages.svg) put the entire finish interval below 1% in both full sessions. This is a secondary experiment with no measured throughput or energy gain.

#### Experiment 150 · Measure where a serial verification window stalls

[Sampling, interpretation and rollback](maya-sample150.md)

The older [stage breakdown](img/maya-stages.svg) predates the rank131 policy. This optional diagnostic samples three of 40 layers every eighth eligible forward. It separates fetch, routed gate/up, down, exposed CPU wait, combination and postprocessing. It also records scheduled bytes and remaining CPU picks. Compare like widths and paths before changing expert placement. The CPU fixture exercised 640 eligible forwards with synthetic events. New Radeon measurements are pending.

#### Experiment 151 · Link and inspect the complete Linux CLI

[Build recipe and limits](maya-linux.md) · [SHA-256 digests](data/maya-linux.csv)

The control, the wave index experiment and the stage observer each link with 33 gfx906 images and 4,172 kernel descriptors. One wave kernel changed. The observer leaves device images unchanged. The check does not execute the CLI or validate native runtime dependencies.

#### Experiment 152 · Skip unused intermediate rows

[Checks and rollback](maya-live152.md) · [Modeled rows and groups](data/maya-slots.csv)

The grouped Q8_K conversion launches six rows per position and skips assignments left on the CPU. Padding accounts for a quarter of the original blocks. In a model of 1,684 held windows, the GPU needed 1,059,088 of 1,959,680 allocated rows. This count covers one conversion step and mixes prompt and decode. The paired CPU comparison matched all active values and scales. Hardware timing is pending.

![Activation rows and active expert groups by window width](img/maya-slots.svg)

#### Experiment 153 · Reuse blocks for active IQ2_XXS groups

[Launch and arithmetic checks](maya-groups153.md) · [Compiler records](data/maya-groups153.csv)

The original down projection on 12 of 40 layers can launch 36 groups at width six. The rank131 model used 13.62 on average. Empty groups already return early. A fixed-shape persistent grid removes one static wait site but needs 6–8 more vector registers and 14 more scalar registers. The 1,333,760 sampled CPU values matched before reduction. Keep this experiment secondary until hardware timing is available.

#### Experiment 155 · Check the operating conditions of each run

[Startup evidence and timing limits](maya-startup155.md) · [Local checker](../tools/maya_startup155.py)

The three archived rank131 processes reported the same pin coverage, planner classes, reader count and CPU/GPU check values. The valid A1 process also reported one host timeout. Subsequent stream completion timing was incomplete. A1's end-to-end timing and task checks remain usable. One B1 run failed the final file check despite matching the successful B1 startup. Keep both tests independent.

#### Experiments 156–157 · Compare draft confidence with acceptance and round cost

[Raw round timer and protocol](maya-width156.md) · [First-token chart](img/maya-calibration157.svg) · [All 50 cells](data/maya-calibration157.csv)

The first DSpark proposal fell 6.38 percentage points below mean confidence on A1 and 6.90 points below on B1. At the fifth position, 518 of 557 reached proposals held on A1 and 548 of 579 on B1. Reaching that position requires four earlier matches. A blanket cap would also remove successful long windows. Measure the actual cost of each window size and source before changing the draft policy.

#### Experiment 158 · Separate output and query weights

[Coverage and device procedure](maya-scope158.md) · [Linked Linux build](data/maya-scope158.csv) · [Static kernel counts](data/maya-q6-isa.csv)

Each pilot changes the layout of 40 matrices, 1,376,256,000 bytes in total. The likely two-column output kernel uses 12 global loads instead of 16 and one fewer vector register. The corresponding query kernel uses 42 loads instead of 58 but needs six more vector registers. Both routes compile into the same executable. Live dispatch, speed, energy and correctness still require separate A1 and B1 trials.

#### Experiment 162 · Read complete output rows

[Layout, checks and rollback](maya-row162.md) · [Address chart](img/maya-row162.svg) · [Compiler table](data/maya-row162.csv)

The second output projection has 6,720 bytes per row. Grouping fields across a whole row reduces modeled visits to 64-byte regions from 420 to 224 per pair of rows. Both layouts read the same 13,440 distinct bytes. This counts addresses before caching. The selected one-row kernels have one fewer static VM wait instruction than the block layout at each tested width. No throughput or energy result is available yet.

#### Experiment 165 · Align query reads within each row

[Layout, checks and rollback](maya-row165.md) · [Address chart](img/maya-row165.svg) · [Compiler table](data/maya-row165.csv)

The second query projection has 1,050 bytes per row. Splitting the scale bytes around two aligned code planes preserves all 32 starting offsets without padding. Modeled visits to 64-byte regions fall from 2,260 to 1,670 per 64 rows. Four of the five short kernels use fewer vector registers than block packing. The four-column kernel uses two more and adds a wait. Hardware validation is pending.

#### Should a streamed expert always stay in VRAM?

The rank 131 replay starts with 767 empty dynamic slots and 6,255 evaluation rows. All variants keep the same learned coefficients and charge every planned transfer. A bypass sends a streamed expert to staging when its score plus the margin falls below the eviction candidate's score. The incumbent then remains available for the next comparison. Free slots are always filled. The frequency weight multiplies the number of appearances in the previous 32 windows, in the same fixed-point units as the learned score.

| Frequency weight | Bypass margin | Landings | Host MB/row | PCIe MB/row |
|---:|---:|---:|---:|---:|
| 512 (rank 131) | off | 168,422 | 672.717 | 201.265 |
| 512 | +1024 | 103,684 | 676.468 | 202.387 |
| 512 | +512 | 88,060 | 679.679 | 203.324 |
| 512 | 0 | 72,213 | 683.670 | 204.459 |
| 512 | −512 | 57,623 | 688.492 | 205.981 |
| 0 | off | 170,261 | 679.561 | 203.234 |
| 128 | off | 168,373 | 672.867 | 201.177 |
| 256 | off | 167,944 | 671.330 | 200.739 |
| 1024 | off | 169,643 | 677.321 | 202.614 |

All four bypass policies increased traffic. Halving the frequency weight reduced pulls in 30 of 40 layers, saving 0.26% of estimated PCIe bytes overall. Selecting the best weight on this trace makes that saving exploratory. Keep rank 131 unchanged pending independent validation. These are modeled bytes, with no measured change to speed, energy or quality. The cost-aware drafting trial (132 A1) lost connectivity during a maintenance shutdown and remains excluded pending recovery of the complete logs.

[Layer totals](data/maya-admission.csv) · [Replay and checks](../tools/maya_admission.py). Run `python3 tools/maya_admission.py` to validate the public totals against the rank 131 control. Passing the private route71.bin path regenerates them with NumPy.

#### How much more reuse could fit?

[Next-use simulation](../tools/maya_cache_oracle.py) on the same 14,897 rows · [Aggregate counts](data/maya-cache-oracle.csv). These are offline estimates. Future requests are unavailable during live inference.

| Placement model | Dynamic slots | Logical host MB/row | Planner pulls MB/row |
|---|---:|---:|---:|
| 32-window frequency | 767 | 666.08 | 199.91 |
| Next use, admit from planned transfers only | 767 | 558.95 | 168.07 |
| Next use, free admission after use | 767 | 491.45 | 147.84 |
| Free admission with twice the capacity, hypothetical | 1,534 | 307.24 | 92.27 |

Each layer keeps its initial static expert. The transfer variant protects current hits, orders misses by next use and retains the earliest future uses among eligible entries. It saves 15.9% of modeled pull bytes relative to the 32-window policy. This is a heuristic with future information. The relaxed model can also keep CPU picks without paying to move them and can evict hits after use. It minimizes host misses under these assumptions. The planner column excludes those extra moves and gives no bound on actual PCIe time.

Twice the dynamic capacity would need at least 5.30 GB of extra expert storage at the current formats. The A1 cache run reported 644 MiB free with a 600 MiB reserve. Keep the reserve and investigate overlapping transfers with computation at the current capacity. The 25.6% reduction in row time needed for 30 tok/s cannot be inferred from byte savings.

Run `python3 tools/maya_cache_oracle.py` to check the published arithmetic and compare the relaxed algorithm with exhaustive placement over 2,592 small cases. Supplying the private trace as an argument recomputes the counts. The public aggregates alone cannot reproduce routing decisions.

**Short generations, experiments 88, 91 and 96.** Six programming and six planning prompts, 192 generated tokens each, no tools. The first two runs used six passes, rotating three cumulative confidence thresholds per prompt and reversing the sequence in the second half. Each threshold has 24 requests per run. Run 96 used one pass with two hardware threads per core where available, reserving two logical CPUs. Its 28-thread pool was slower. These aggregate rates use total generated tokens divided by engine generation time including the first token. The live harness below uses a different estimator. The [raw counters](data/maya-draft.csv) reproduce with [maya_sweeps.py](../tools/maya_sweeps.py).

| Run | Readers | CPU threads | DSpark cut | Code tok/s | Plans tok/s | Combined tok/s | Drafts kept |
|---|---:|---:|---:|---:|---:|---:|---:|
| 88 | 2 | 15 | 0.50 | 22.786 | 23.036 | 22.910 | 79.4% |
| 88 | 2 | 15 | 0.65 | 22.341 | 22.717 | 22.527 | 86.1% |
| 88 | 2 | 15 | 0.80 | 21.589 | 21.454 | 21.521 | 94.4% |
| 91 | 1 | 15 | 0.50 | 23.233 | 22.814 | 23.022 | 78.7% |
| 91 | 1 | 15 | 0.40 | 23.198 | 23.495 | 23.345 | 77.3% |
| 91 | 1 | 15 | 0.30 | 22.976 | 22.857 | 22.916 | 73.2% |
| 96 | 1 | 28 | 0.50 | 21.246 | 21.872 | 21.554 | 80.2% |

The higher cut kept more drafts but slowed generation. The 0.40 cut improved planning in both halves of 91 and did not improve coding. Changing the cut changed outputs, so the live tests below check the actual artifacts.

# Live tools and resumed generation

**How to read the results.** A1 and B1 identify tasks. Run numbers identify experiments. For example, 105 uses fixed planning costs and 123 adds a cache of frequently used experts. A repeat reruns the same task.

| Task | What the agent does | Turns |
|---|---|---:|
| A1 · General agent | Extract deadlines, fix a revenue script, update settings and write a Spanish report | 4 |
| B1 · Coding | Fix a bug, rename code, add a CSV exporter, run tests and summarize changes | 5 |

**2026-12-28.** Only **11 of 28** timed general agent sessions and **4 of 9** coding sessions cleared 20 tok/s with all task checks and live validation. The general agent must turn December meeting notes into January deadlines, produce a revenue table, update client settings and write a Spanish report. Coding requires repository edits, passing tests and answers on all five turns. The next target is 30 tok/s per task. The stretch goal is 50.

![Task completion and verified session speeds](img/maya-live.svg)

### Which configurations passed?

All configurations use one reader. The table groups equivalent settings. The counts cover timed sessions in this series. The interrupted retry in run 90 is listed separately below. A pass at 20 requires both a correct task and a session decode rate of at least 20 tok/s. Sessions requiring offline review are reported separately. These small samples on one fixture do not establish that a setting caused an error or preserved baseline quality.

| Task | Settings | Timed | Verified passes | Passes at ≥20 | Run IDs |
|---|---|---:|---:|---:|---|
| General agent | One reader | 2 | 0 | 0 | 90 |
| General agent | One reader, draft threshold 0.4 | 2 | 1 | 0 | 93 |
| General agent | FP32 attention output, answer reserve | 5 | 2 | 2 | 95, 98 base, 98 again, 100 base |
| General agent | FP32 output and answer reserve, draft threshold 0.4 | 2 | 0 | 0 | 97 |
| General agent | FP32 output and answer reserve, queued quantization | 1 | 0 | 0 | 98 solo |
| General agent | FP32 output and answer reserve, huge pages | 1 | 0 | 0 | 100 solo |
| General agent | FP32 output and answer reserve, fixed planner | 2 | 2 | 2 | 105 solo, 105 repeat |
| General agent | Fixed planner and 12 GB of static AVX2 copies | 1 | 1 | 1 | 108 solo |
| General agent | Fixed planner and balanced CPU row blocks | 1 | 0 | 0 | 109 solo |
| General agent | Fixed planner, overlap requested but inactive | 1 | 1 | 1 | 110 solo |
| General agent | Fixed planner and fused KV on second stream | 1 | 0 | 0 | 112 solo |
| General agent | Fixed planner and stock two-stream attention | 1 | 0 | 0 | 113 solo |
| General agent | Fixed planner with GPU expert time in transfer estimate | 1 | 0 | 0 | 115 solo |
| General agent | Fixed planner with pinned HIP fetch | 1 | 1 | 1 | 116 solo |
| General agent | Fixed planner with DS4_LT disabled | 1 | 1 | 1 | 117 solo |
| General agent | Fixed planner with HIP expert graphs | 1 | 0 | 0 | 118 solo |
| General agent | Fixed planner with recent frequency cache | 2 | 2 | 2 | 123 solo, 123 repeat |
| General agent | Recent frequency cache with window fetch on a second HIP stream and one loader | 1 | 0 | 0 | 130 solo |
| General agent | Frequency cache with fixed-point predictive ranking | 1 | 1 | 1 | 131 solo |
| Coding | One reader | 1 | 0 | 0 | 90 |
| Coding | One reader, FP32 attention output | 1 | 0 | 0 | 92 |
| Coding | FP32 attention output, answer reserve | 2 | 1 | 1 | 94 (offline review), 95 |
| Coding | FP32 output and answer reserve, suffix extension | 1 | 0 | 0 | 103 solo (offline review) |
| Coding | FP32 output and answer reserve, fixed planner | 1 | 1 | 1 | 105 solo |
| Coding | Fixed planner with recent frequency cache | 1 | 1 | 1 | 123 solo |
| Coding | Frequency cache with fixed-point predictive ranking | 2 | 1 | 1 | 131 solo, 131 repeat |

**Reading the failures.** In 12 agent sessions the deadlines were in January 2026 despite a December 2026 meeting. In 7 sessions at least one turn exhausted its step allowance. Both happened in 3 sessions. The labels “solo”, “repeat”, “base” and “again” identify attempts within an experiment. They do not refer to user concurrency. All runs used one user.

### Why did the year change?

The live client sets the fixture seed to 1. This chooses the files and tasks. It sends neither a generation seed nor a temperature. Its source comment assumes greedy decoding, but the server logged model defaults of temperature 0.6, top-p 0.95 and top-k 20. The server merges request parameters over its defaults. The separate greedy replay above explicitly sends temperature zero.

In the [five matched-settings sessions](data/maya-date-choice.csv), the opening messages were identical. Three reached the second request with the same message history after ignoring tool-call IDs. All three read the same December notes. The second request had 11,694 input tokens and reused 11,087. The two run 95 attempts wrote **different years** for all four January deadlines. The first wrote 2026 after 420 generated tokens, the second 2027 after 971. Run 98 base wrote 2027 after 564. No request on that turn reached the reasoning cutoff or needed a continuation. The wrong year was already in the file write.

This rules out an early reasoning cutoff as the direct cause in those attempts. It does not isolate sampling from numerical changes. With fixed inputs, changing expert placement can change predictions, while the paired transfer and CPU scheduling probes at fixed placement preserved the measured fingerprints. A missing final answer after six requests is a separate failure of the agent to finish within the step allowance.

### Frozen date replay

**Experiment 104 · 27 Dec.** Can the year flip without mapped decode reads? Yes. With the first staged control, greedy decoding proposed January 2027 on the first request and January 2026 on the last. The notes were identical. Cache reuse and the adaptive CPU/GPU split could change between calls. This rules out mapping as a necessary condition for the error. It does not identify a single cause.

![Proposed January year by transfer setting and sampling seed](img/maya-date-replay.svg)

We replayed A1 request 2 with the same December notes, message history and tool definitions. Each cell represents one proposed file write. We checked the four owner, reviewer and January day combinations and recorded the year. “Omitted” means the days and month appear without an explicit year. Only an explicit 2027 counts in this diagnostic. No tool ran. These are **30 diagnostic requests** outside the live-session counts.

Three fresh processes used run 100 base settings with round logging enabled and suffix extension off, changing only `MAYA_DS4_PIN_BY_NEED` (0, 1, 0). Both paths pin prompt weights. The middle process also registered 106.8 GB for direct decode reads. Each process started with a greedy request with no reused prompt tokens, then eight requests at temperature 0.6, top-p 0.95 and top-k 20 in seed order 1214–1221, then another greedy request. Temperature zero bypasses the sampler, so the seed in those two client requests has no effect. Every request after the first reused 11,693 of 11,694 tokens. The matched live cases reused only 11,087. All requests used medium reasoning and a 4,096-token limit.

At matching sampled seeds, the two staged controls differed on the year label for **3/8** requests and on the full list of proposed tool functions and arguments for **8/8**. Mapped reads differed on the year label from the first and second controls for 6/8 and 6/8 respectively. Eight seeds on one input cannot establish task reliability.

| Sampled requests only | Explicit 2027 | Generated tokens | Decode tok/s | Median TTFT ms | Sum of request times s |
|---|---:|---:|---:|---:|---:|
| Staged first | 3/8 | 2847 | 19.96 | 149.7 | 143.5 |
| Mapped | 5/8 | 3875 | 19.99 | 144.4 | 194.7 |
| Staged repeat | 2/8 | 3983 | 17.54 | 148.7 | 227.8 |

| Sampled requests only | Verified rows | Rows/token | Raw ms/row | CPU experts/row | Streamed/row | CPU ms/row | Head wait ms/row |
|---|---:|---:|---:|---:|---:|---:|---:|
| Staged first | 3227 | 1.133 | 44.08 | 93.43 | 21.33 | 28.19 | 40.36 |
| Mapped | 4502 | 1.162 | 42.98 | 79.61 | 34.95 | 25.05 | 38.82 |
| Staged repeat | 4653 | 1.168 | 48.70 | 120.55 | 8.33 | 33.47 | 44.56 |

The mapped process spent less time per verified row than the first control but verified more rows per token. This left the two decode rates within 0.04 tok/s. The repeated staged control fell from 19.96 to 17.54 tok/s. It averaged 120.55 CPU experts per row against 93.43 in the first control, and streamed 8.33 against 21.33. On the final sampled request it streamed none. The shift between controls dwarfs the mapped advantage over the faster control. No speed gain at equal quality can be claimed here.

The engine retimes its CPU lane during decoding. Changes in placement can affect predictions, and changes in generated text can also alter routing. A follow-up should hold placement fixed across processes and match prefix reuse before attributing the difference to the transfer path.

Run `python3 tools/maya_dates.py` and add `--placement` for the second table. The [request data](data/maya-date-replay.csv) group identical tool functions and arguments by an anonymous ID. Decode follows the session convention below. Raw ms/row divides engine decode milliseconds by verified rows before the first-token adjustment. CPU and head wait overlap. Counter averages use verified rows as weights. Only the aggregate analysis is reproducible from this file. The original conversation and proposed file contents are excluded.

### Fixed planner test

**Experiment 105 · Protocol.** The two controls in the date replay streamed 21.33 and 8.33 experts per verified row. To remove startup timing and subsequent retiming from the cost estimates, the [experimental patch](../tools/maya-plan105.patch) supplies fixed costs for the two measured XS formats. It keeps expert selection by the model, normal slot limits and multi-row verification. `DS4_STREAM_FORCE` would disable streaming during those verification windows. The number of experts actually sent to the GPU can still change with the input.

| Expert format (gate/up/down) | CPU per expert | CPU per call | Stream per expert | Stream per request | GPU per expert |
|---|---:|---:|---:|---:|---:|
| IQ1_S / IQ1_S / IQ1_S | 0.265 | 0.133 | 0.606 | 0.028 | 0.019 |
| IQ1_S / IQ1_S / IQ2_XXS | 0.305 | 0.132 | 0.652 | 0.027 | 0.018 |

Costs in milliseconds. CPU costs per expert come from the first in-decode updates in 100 base. The other costs come from its startup log. These are inputs to the scheduler, not new speed measurements.

The patch applies independently to [Maya 51748ca](https://github.com/mw00/project-maya/commit/51748ca0ee993e970e7dd15f06bbac624531e102). Application checked on that revision. The isolated HIP build (`15df05082d19`) uses the experimental branch described above with the earlier window override disabled. Use 100 base settings, suffix extension off, round logging on and `DS4_LANE_CAL=none`. For the fixed arm set `DS4_TEST_PLAN105=1 DS4_STREAM_TOKEN_AB=0`. Require two `fixed planner 105` markers, 40 streaming layers, both lane checks and no in-decode retiming or lane trials. To restore adaptive scheduling unset both switches and restart. No changes to the service executable or driver are needed.

**105 solo · A1 passed.** Both planner markers appeared, with 40 streaming layers and zero in-decode recalibrations. Decode was **20.118 tok/s** over 7,883 tokens, 2.32 seconds inside the 20 tok/s budget. Turn rates were 21.13, 20.67, **18.81** and 21.60. Median first-token wait was 7.01 s, cumulative waits 228.18 s and task time 621.9 s (12.68 tokens per wall second). Startup took a further 417 s with high I/O pressure during weight loading. This pass alone cannot establish a speedup.

All four final answers and 16 calls were checked. The agent selected the two earliest January 2027 deadlines. The saved script produced all 20 amounts and a warning on stderr naming line 200 and order 10999. The saved YAML and Spanish status agreed on all four changes. The report also identified the correct total and largest group. Manual inspection confirmed the configuration summary, which used literal YAML keys instead of the wording recognized by the text checker.

**105 repeat · A1 passed again.** A new process completed the same four turns at **20.169 tok/s** with 3.31 seconds to spare. The visible responses, ordered tool names and arguments, input and output lengths and stop reasons matched for all 18 requests. All four saved files matched byte for byte. Verified rows differed (9,133 vs 9,129). This comparison does not imply identical logits or generalization to new tasks. Both sessions used the same fixture and default sampling.

| Fixed planner | Turn 1 | Turn 2 | Turn 3 | Turn 4 | Session tok/s | Median TTFT | Task time | Startup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A1 solo | 21.13 | 20.67 | 18.81 | 21.60 | 20.118 | 7.01 s | 621.9 s | 417 s |
| A1 repeat | 21.12 | 20.71 | 18.90 | 21.60 | 20.169 | 7.01 s | 620.6 s | 462 s |

**105 solo · B1 passed.** The same planning costs held throughout decode. The quota fix and exact rename passed, the references were updated, the CSV exporter was written and all 15 tests passed. All five turns had final answers. Of 21 requests, 20 met the 32-token threshold. They generated 10,001 tokens at 21.471 tok/s. Turns 1 and 5 fell below 20. The task finished in 680.0 s versus 928.8 s for 95 repeat, with fewer measured tokens (10,001 versus 13,629) and fewer tool calls (22 versus 27). Different paths prevent attributing the wall time reduction to planning alone.

For this coding run, `DS4_COPY_DIRECT=1` read 106.482 GB of expert weights directly at startup with no buffered fallback. Readiness took 236 s. Unset the variable to restore default I/O. Disk pressure varied across launches and there was no paired startup control.

**105 repeat · B1 excluded for host contention.** The server was ready in 293 s. The driver logged five final answers, an exact rename, the bug fix and 15 passing tests. The host check returned VOID with 16 samples, a mean of 1.4 cores and a maximum of 3.5 above the 3.0 limit. The wrapper exited with code 76 before final validation. The 863.1 s task and 35.26 Wh GPU reading are diagnostic only. This attempt contributes no session rate, pass, energy comparison or change to the timed denominator. A clean repeat is still needed.

### AVX2 expert copies

The [later offline comparison](maya-copies231.md) ranks CPU copies by use after the GPU split with a different proposed layout. The measurements below used the original fast copies.

**106 · A1 excluded for host contention.** Starting from 105 A1, set `DS4_FAST_GB=12` to prepare 1,453 IQ1_S experts in 2.6 s. The AVX2 representation shares the original weights' quantization. It occupies extra host RAM. Adaptive replacement was on by default. The [16 decode records](data/maya-copies-106-excluded.csv), excluding warm-up, show **22,329 additional copies**. About 21.5% of CPU expert selections used this format, weighting the rounded shares by verified rows times CPU experts per row.

The host check returned VOID (10 samples, peak 3.8 cores above 3.0). The run is excluded from all timed comparisons. All four turns stopped normally and the saved action list and client configuration matched 105 repeat byte for byte. The script and report differed. Independent checks found the expected dates, revenue table, line warning and total. To isolate replacement work, keep the same allocation and set `DS4_FAST_ADAPT=0`. To revert to 105, set `DS4_FAST_GB=0` and unset `DS4_FAST_ADAPT`.

**107 · Startup check only.** An incorrect memory expectation in the validator stopped the process before A1. The log showed the original 106.8 GB pinned. The corrected validator checked the saved warm-up before a fresh launch.

**108 · A1 passed with static copies.** Set `DS4_FAST_GB=12 DS4_FAST_ADAPT=0` on 105 A1. Preparation took 1.8 s for 1,453 experts. No additional copies were made during decode. All 18 requests matched 105 repeat in lengths, visible responses, tool names and arguments, and stop reasons. All four saved files matched byte for byte. Manual review confirmed the report described all four configuration changes using the YAML keys. Startup took 307 s and the task took 620.35 s. Median TTFT was 6.99 s.

| A1 | Turn 1 | Turn 2 | Turn 3 | Turn 4 | Session tok/s | CPU ms/row | GPU Wh, requests 3–18 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 105 repeat | 21.12 | 20.71 | 18.90 | 21.60 | 20.169 | 26.71 | 20.726 |
| 108 static copies | 21.26 | 20.76 | 18.89 | 21.70 | 20.209 | 26.22 | 20.756 |

The difference of 0.040 tok/s is smaller than the 0.051 tok/s spread between the two 105 controls. There is no demonstrated gain in speed or energy efficiency to justify the extra RAM. The third turn still needs about 9.34 s less decode time to reach 20 tok/s. Keep fast copies disabled for the baseline.

### Balanced CPU row blocks

**109 · A1 failed on turn 3.** Use 105 A1 with `MAYA_DS4_LANE_WAVE=1`, no fast copies and no job-count override. Maya chooses row blocks for calls with one or two experts to reduce idle time across the 15 CPU workers. Larger calls keep 64 rows per block. The upstream CPU unit test passed and the engine process had the flag set. Unset it to revert.

The engine started in 265 s. The session generated 8,650 measured tokens at 20.271 tok/s with median TTFT 6.99 s over 667.7 s of task time. The saved action list, revenue script and client configuration matched 105 repeat byte for byte. Turn 3 used all six requests, ending in a shell call without a final answer. The fourth turn reported the changes, but cannot satisfy the third turn. One failure does not establish that block sizing caused the missing answer.

**Same first 11 requests.** Visible messages, tool names and arguments, lengths and stop reasons matched in the runs below. Request 12 differed in generation length. This comparison stops before that difference and makes no claim of identical hidden tokens. Run `python3 tools/maya_prefix.py` to check lengths and compute the table. CPU time is weighted by verified rows. The last column covers the nine complete requests with common sensor coverage and excludes gaps between calls.

| A1 | Tokens | Verified rows | CPU ms/row | Decode s | tok/s | GPU Wh, requests 3–11 |
|---|---:|---:|---:|---:|---:|---:|
| 105 solo | 3578 | 4118 | 27.49 | 177.75 | 20.130 | — |
| 105 repeat | 3578 | 4118 | 27.38 | 177.22 | 20.190 | 9.318 |
| 108 solo | 3578 | 4118 | 26.90 | 176.81 | 20.236 | 9.270 |
| 109 solo | 3578 | 4118 | 27.54 | 177.51 | 20.156 | 9.411 |
| 116 solo | 3578 | 4118 | 26.74 | 174.98 | 20.448 | 9.423 |

The balanced run falls between the two 105 controls in decode time. It shows no clear benefit on this workload. Keep the 105 baseline.

### Attention stream synchronization

**110 · A1 passed with overlap inactive.** The engine process received `MAYA_DS4_ATTN_OL=1`. The original config uses `--threads on`, which sets `wp.par` even with one GPU. Maya requires `!wp.par` for this path. This corrects the initial description of 110 as a two-stream test. The result is a further baseline run.

All 18 requests matched 105 repeat in lengths, stop reasons, visible text and tool calls. The four saved files matched byte for byte, including all four configuration changes in the report. At 20.215 tok/s the difference from 105 repeat was smaller than the spread of the 105 controls. The reported head wait of 38.63 ms per verified row includes queued device work. It cannot be counted as idle time or added to CPU time. Unset the flag to restore 105.

| A1 | Turn 1 | Turn 2 | Turn 3 | Turn 4 | Session tok/s | Median TTFT | Task | Startup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 105 repeat | 21.12 | 20.71 | 18.90 | 21.60 | 20.169 | 7.01 s | 620.6 s | 462 s |
| 110 overlap inactive | 21.20 | 20.73 | 18.89 | 21.79 | 20.215 | 6.98 s | 620.1 s | 194 s |

**111 · Experimental HIP patch.** Apply [fixed planning](../tools/maya-plan105.patch) and [KV scheduling](../tools/maya-kv111.patch) in that order. Both applied together to the source file from Maya 51748ca. The isolated test build uses the same experimental tree as 105 and has executable SHA-256 prefix `1069468dad5f`. The first launch inherited `--threads on` from 110. Its warm-up lacked the required kernel marker and the harness stopped before A1. No session rate was recorded. To use the patch with this configuration, set `--threads off` at `--tp 1` and enable both `MAYA_DS4_ATTN_OL=1` and `DS4_TEST_KV111=1`. Leave `DS4_KV_ONE=1` and `DS4_FIN_FOLD=1` at their HIP defaults.

For an eligible single-conversation window, rotate the query on its producer stream. The second stream can now read the attention inputs without waiting for the query projection. It uses the existing fused KV kernel with the speculative backup buffer, falling back to separate launches for unsupported shapes. The indexer still waits for the normalized query input. Sparse attention still waits for the second stream. Check the log for `kv111: fused KV on second stream, q on first` to confirm that the fused path ran. The marker alone cannot establish concurrent kernel execution. Unset `DS4_TEST_KV111` to restore the prior path, or use the unchanged 105 binary. To restore 105, also unset `MAYA_DS4_ATTN_OL` and return to `--threads on`.

**112 · Fused KV ran, A1 failed.** The isolated configuration changed only `--threads on` to `--threads off` in the launch JSON. The CPU expert pool retained 15 threads. Both environment flags were confirmed in the engine process and the fused KV marker appeared once. The host check covered ten samples, peak 1.7 cores. After 184 s startup, 19 requests and 17 tool calls took 554.6 s, with median TTFT 5.08 s. The four turn rates were 21.54, 20.86, 19.77 and 21.14 tok/s.

The saved action list assigned all four deadlines to January 2026. The Spanish report used January 2027 correctly, leaving the two artifacts inconsistent. The revenue table, line warning, total and client configuration passed. The 20.391 tok/s session is excluded from successes. Requests diverged from 105 repeat at request 2. A shorter path (7,175 versus 7,883 generated tokens) and the threading change prevent attributing the wall time to the patch.

**113 · Two-stream control, A1 failed.** The same binary and identical launch JSON as 112 used `DS4_TEST_KV111=0`. The two-stream option stayed enabled. The fused KV marker was absent. The driver completed all four turns in 607.9 s after 290 s startup, with 5.09 s median TTFT and 20.419 tok/s. The four turn rates were 21.43, 20.88, 19.50 and 21.37 tok/s. The saved action list, revenue script and client configuration matched 112 byte for byte. Both runs wrote January 2026 in the action list and January 2027 in the final report. The error occurs with the patch disabled too. Neither run qualifies.

**Matched attention comparison.** The first 12 requests had matching visible text, tool names and arguments, lengths and stop reasons. Request 13 differed in length. Run `python3 tools/maya_prefix.py --attention` for the table. Energy includes first-token waits over requests 1–12, excluding tool gaps.

| A1 | Tokens | Verified rows | CPU ms/row | Decode s | tok/s | GPU Wh, requests 1–12 |
|---|---:|---:|---:|---:|---:|---:|
| 112 solo | 2995 | 3508 | 27.48 | 147.39 | 20.321 | 11.199 |
| 113 solo | 2995 | 3508 | 26.63 | 147.24 | 20.340 | 10.947 |

The patch took 0.15 s longer in this comparison. Both complete sessions averaged 41.93 ms per verified row, far above the roughly 34.2 ms required for 25 tok/s at their observed draft efficiency. One pair gives no evidence of a worthwhile speedup. Keep 105 as the baseline.

### Sampled HIP stage timing

**114 · Diagnostic protocol.** Apply [fixed planning](../tools/maya-plan105.patch) and the [sampling patch](../tools/maya-sample114.patch) in order on Maya 51748ca. Application checked on that revision. The isolated test build uses the experimental source from 105, with binary SHA-256 prefix `e23872062e5d`. Start from 105 with `DS4_TEST_SAMPLE114=1`, one GPU and the standard profiler and layout probe off. Unset the variable to disable sampling. The production binary is unchanged.

Select one trunk layer every third decode window, rotating through the layers. Record HIP events in stream order and read them after the existing window synchronization. For multi-row GGUF verification, split the expert call before its final combine and time the existing single-block sequence wait separately. Both HIP waits use one polling thread and a system fence. The transfer interval includes waiting for the host to publish the transfer, and the final wait measures only the remaining delay once GPU expert work finishes. The host's CPU work overlaps both. The stream completion time reported elsewhere includes outstanding kernels.

The event records can affect scheduling, especially for short stages. Treat the results as diagnostic samples. Exclude these runs from uninstrumented session records and success counts. Only numeric stage durations and counters are required for reproduction.

**A1.** All four turns passed. The 18 requests matched the 105 repeat in lengths, visible responses, tool calls and arguments. All four saved files matched byte for byte. Of 906 samples, 54 covered prefill and are excluded. The transfer interval dominates across verification widths. Removing it would expose some of the CPU work now hidden by it.

**B1.** All five turns completed with the exact rename, bug fix, exporter and 15 passing tests. The [B1 data](data/maya-stages-114-b1-solo.csv) exclude 23 prefill samples. In two requests with a continuation, the client reported the prompt length minus one as reused. First-span engine counts differed. We checked both spans against the engine log and assigned samples by engine phase. The transfer share was within 0.5 percentage points of A1 after rounding.

![Sampled HIP decode intervals](img/maya-stages.svg)

Run `python3 tools/maya_stages.py` on the [A1 samples](data/maya-stages-114-a1-solo.csv). Percentages divide summed stage durations by summed layer time within each group. Width counts rows evaluated together. Each session covers all 40 layers. The final column is the median exposed CPU wait in microseconds.

| Session | Width | Samples | Entry + attention | Router + shared | Transfer | GPU experts | CPU wait | Finish | Wait µs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A1 solo | All | 852 | 25.1% | 6.1% | 55.5% | 9.7% | 2.8% | 0.8% | 8.6 |
| A1 solo | 1 | 49 | 33.6% | 9.5% | 42.3% | 5.4% | 5.2% | 4.0% | 8.3 |
| A1 solo | 2+ | 803 | 24.9% | 6.1% | 55.8% | 9.8% | 2.7% | 0.7% | 8.6 |
| B1 solo | All | 1368 | 25.3% | 6.2% | 55.0% | 10.1% | 2.6% | 0.8% | 8.5 |
| B1 solo | 1 | 68 | 34.1% | 9.5% | 41.3% | 5.5% | 5.5% | 4.0% | 8.3 |
| B1 solo | 2+ | 1300 | 25.1% | 6.1% | 55.3% | 10.2% | 2.5% | 0.7% | 8.5 |

### Expert scheduling and HIP fetch trials

Apply [105](../tools/maya-plan105.patch) to Maya 51748ca and then **one** of the patches below. Both passed application checks independently. Start with the same XS configuration as 105. Leave sampling disabled. Unset the trial variable to disable each change or use the 105 executable for the reference. These are experimental options. Neither changes the installed driver.

* **[115](../tools/maya-tail115.patch)** with `DS4_TEST_TAIL115=1` estimates GPU completion after transfer. For windows wider than one row it adds 0.09 ms per row to the GPU side of the estimate and counts the marginal GPU cost there once. CPU computation can overlap this work. The coefficient comes from sampled A1 GPU expert intervals at widths 2–6. Routing a different subset of experts to the CPU can change rounding and generated text.
* **[116](../tools/maya-pinned116.patch)** with `DS4_TEST_PINNED116=1` tests the HIP fetch kernel with the original 105 routing. For an in-place pull from pinned RAM the host publishes all three matrix pointers before releasing the sequence number. The GPU can copy the matrices without polling for three additional ready flags. Staged reads retain their checks. The initial sequence handshake, completion fence, final counter and host worker lifetime are unchanged. Require all three pointers, one memory partition, no expert store and a copy into VRAM.

For each trial verify both format markers in the engine log, tool calls and artifacts, then compare generation, time to first token, elapsed task time and GPU energy. A passing build alone supplies no performance evidence.

**115 A1 result · rejected.** Binary `6e6b334bfc22` selected both format classes. The year was wrong despite a correct table. The 16 requests produced 6,070 tokens at 20.868 tok/s with median TTFT 6.75 s and task time 472.7 s. Turn 3 ran at 19.43 tok/s. The shorter output and changed calls prevent a direct savings claim against 105.

**116 A1 result · one pass.** Binary `f23bc29f6ec7` enabled the pinned path for both formats. All four turns passed with 16 tool calls. The actions, script and configuration matched 105 byte for byte. The status report differed in wording and included the correct totals and settings. The first 11 requests reached 20.448 tok/s against 20.130 and 20.190 for 105. GPU energy on requests 3–11 was 9.423 Wh against 9.318 Wh for the repeat. Later requests diverged in length. The full session generated 8,406 tokens at 20.511 tok/s with median TTFT 6.94 s and took 636.2 s. Turn 3 reached 19.28 tok/s. Keep this option experimental pending replication.

### Avoiding unsupported hipBLASLt lookups

The [later CPU replay](maya-buffers.md#maya-xs-prompt-storage) identifies a second 8 MiB scale allocation behind the 64 MiB diagnostic. It tests a smaller buffer for Maya-XS. The historical sessions below used the original allocator.

**Memory audit · correction.** [Log counts](data/maya-memory.csv) cover the timed sessions since 105. The 117 run passed its task but logged 96 failed 64 MiB scratch allocations, followed by 63 gate/up and 33 down out-of-memory reports. The same issue occurred on the portable package. The light-set routine returns false on allocation failure and the caller can continue through tiled computation. Repeated attempts can affect latency and rounding. Removing the missing-library messages did not produce an error-free configuration. Treat affected rates as diagnostics only.

**117 A1 · task passed with allocation errors.** Run the unchanged 105 executable with `DS4_LT=0`. The image lacks [hipBLASLt data for gfx906](report-stack.md). The default produced two library errors and three failed module loads on 115 and 116. This setting skips the direct hipBLASLt path in Maya and removed all five messages. The linked library is still required. Unset the variable to restore automatic selection.

The agent passed four turns at 20.748 tok/s with 21 tool calls. The script emitted the warning for line 200 and produced the correct table. Median TTFT was 5.09 s, turn 3 ran at 19.19 tok/s and the task took 628.0 s after startup. Two decode snapshots showed 16,326 MiB used. No memory savings were demonstrated. Output lengths changed, so the rate difference cannot be attributed to the setting.

### HIP graphs for GPU expert computation

**118 · protocol.** Apply [105](../tools/maya-plan105.patch) then [118](../tools/maya-graph118.patch) to Maya 51748ca. Use the 105 configuration with `DS4_TEST_GRAPH118=1`. The test binary built from the experimental tree has SHA-256 prefix `4c068081483c`. Unset the variable to disable capture.

On a single HIP GPU, prime the scratch buffers for each trunk layer at widths 2–6. Capture only the four GGUF compute kernels in speculative verification. Check input pointers and dimensions at replay. Leave expert transfers, sequence waits and combining the current CPU result outside the graph. The original full-window graph path stays disabled. Require four captured nodes, both format markers and the 100-launch marker before interpreting a timed session.

**118 A1 result · rejected.** Both format markers and the 100-launch marker appeared. Decode reached 21.226 tok/s across 4,938 tokens. All four turn rates exceeded 20 tok/s, but the year was wrong and the second turn ended on a tool call. The tool produced a correct table without a final answer to the user. Median TTFT was 5.41 s and task time 451.0 s. The shorter output prevents a like-for-like comparison and this run does not establish that graph replay caused the failures.

### Portable Maya 1.2.35 build 1

[Experimental download and checksums](https://github.com/labteral/gfx906-stack/releases/tag/maya-v1.2.35-gfx906.1). Built from [public sources](../engines/maya/README.md) with the 105 patch only. Archive SHA-256 `9ea85636260bb5d303a110d5dc49092a2eabddf8356b8b31653a6518cf745c6b`, executable `fce4497590f995205c528b9dcab2d28077f4ef6f29d05ac84b553f31750fbfbd`. The extracted binary started in ROCm 10.1 and passed both expert lane checks. This is a separate build from the experimental series above. Its results are excluded from those session counts.

**121 · live tools.** Use the 105 settings plus `DS4_LT=0`. The first smoke test stopped after warmup because the public source lacks the lab build's extra decode counters. The corrected harness checks each standard engine prompt and generation record against the client including continuations. No per-layer times are inferred. Run `python3 tools/maya_public.py` on [the numeric records](data/maya-public/). Session decode uses requests of at least 32 generated tokens. Turn rates include all requests. TTFT is the median, time excludes startup and GPU energy covers first request to last response including gaps.

**OOM** counts out-of-memory reports. The corresponding light-set scratch failures are the same events and are counted once. Task checks assess artifacts and answers independently. Any nonzero OOM count disqualifies a run from performance validation.

![Portable package checks and generation by turn](img/maya-public.svg)

| Task | Checks | OOM | tok/s | Turn tok/s | TTFT s | Task s | Tools | GPU Wh |
|---|---|---:|---:|---|---:|---:|---:|---:|
| 121 A1 solo | Wrong year, no turn 2 answer | 96 | 20.489 | 21.02, 19.85, 19.33, 21.45 | 4.69 | 604.5 | 22 | 24.49 |
| 121 B1 solo | 16 tests, five answers, one length limit | 1103 | 21.394 | 18.68, 25.88, 22.84, 20.68, 18.65 | 3.59 | 901.3 | 24 | 35.91 |
| 121 A1 repeat | Wrong year, no turn 2 answer | 96 | 20.202 | 21.05, 19.98, 19.17, 20.76 | 4.90 | 567.7 | 20 | 23.41 |
| 122 A1 solo | Wrong year | 96 | 20.533 | 20.98, 21.00, 19.18, 22.22 | 5.06 | 561.7 | 20 | 22.87 |
| 122 B1 solo | 16 tests, five answers | 1101 | 21.128 | 19.67, 23.70, 22.35, 20.65, 19.03 | 4.38 | 840.4 | 24 | 33.18 |
| 124 B1 solo | 15 tests, five answers | 0 | 20.878 | 19.64, 23.60, 22.71, 20.33, 18.36 | 2.70 | 828.5 | 23 | 35.33 |
| 124 A1 solo | Wrong year | 0 | 20.613 | 19.89, 20.78, 20.32, 21.31 | 3.49 | 782.5 | 20 | 33.36 |

In both 121 A1 trials the script produced the correct table and warned about the invalid row. Turn 2 ended on a tool call both times. Both action lists used the wrong year. This build has not met the quality target.

121 B1 completed the exact rename, bug fix and exporter. All 16 tests passed and the agent answered all five turns. Request 17 reached 4,096 tokens in turn 4 and the agent continued. The client reported 20.941 tok/s. The table uses 21.394 tok/s from 13,723 generated tokens in 20 qualifying requests, accounting for both continued generations and excluding inserted tokens. The first request had only 30 tokens.

**122 · fused HC mix and split.** Use the same extracted package and 121 settings with `DS4_HC_MIX_SPLIT=1 DS4_HC_STREAM=0 DS4_HC_BATCH=1`. Verify the engine explicitly reports the fused operation on the layer stream. For supported widths this combines two launches and reuses weights across rows. The kernel uses 32-lane shuffles within wave64. Remove all three overrides to restore 121.

A1 completed all four answers and produced the table with the correct total. It still placed the January deadlines in the previous year. The script warned about the invalid row and the saved configuration passed the independent value check. Output length changed. The shorter task time does not establish a speedup.

122 B1 completed five answers with the exact rename, bug fix, exporter and 16 passing tests. The allocation errors persisted. Neither fused trial qualifies for performance validation.

**124 · bypass the light-set allocation.** Use 121 with `MAYA_DS4_NO_LIGHT=1` and no HC overrides. Small expert groups go directly to tiled computation. Unset the variable to restore automatic selection. B1 completed the exact rename, bug fix, exporter, all five final answers and 15 passing tests. No scratch failures, out-of-memory reports or failed module loads appeared. Two continued requests had different client and engine reuse counts. Both spans were checked against the engine records. One clean run cannot establish a speedup.

124 A1 completed all four answers with the expected table, warning, total and configuration. It still chose the wrong year. The full log had no light-set scratch failures, out-of-memory reports or failed module loads. This bypass addresses allocation failures on the tested system and does not resolve agent reliability.

### Recent expert frequency on the live engine

**123 · trial protocol.** Apply [105](../tools/maya-plan105.patch) and [the frequency patch](../tools/maya-cache123.patch) in order on Maya 51748ca. Start from the 105 lab settings. Set `DS4_TEST_CACHE123=1 DS4_RECENT_FIT=1 DS4_RECENT=384 DS4_LAND=1 DS4_RECENT_PRESEED=0`. Remove these overrides together to restore the baseline layout.

Each layer keeps a 32-bit history per expert. A set bit means the expert was selected at least once in that verification window. Frequency breaks ties between equally frequent picks in the current window. An incoming transfer can replace the least frequent eligible resident, with recency and expert index breaking ties. Current picks, pending copies and pending landings are protected. Background fills are disabled. The live engine retains its ordinary swap and prompt-borrowing behavior, which the trace simulation omits.

The requested size is capped by the existing VRAM pool. Check the number of static slots, RAM copies and pinned bytes before comparing performance. On first admission per layer compare all three matrices against the model file. These checks are included in the running process and can add overhead. Do not accept a session with a mismatch or incomplete layer coverage.

**123 A1 solo · All four answers passed.** The lab binary (`937c6f958f6d`) retained 133 static and 767 reusable slots in the same 6.90 GB expert pool. Pinned RAM rose from 106.8 to 112.2 GB. All 40 first landings matched. The log shows two library and three module lookup messages, zero scratch allocation failures. The tool returned the correct totals and flagged row 10999 on line 200 under `STDERR:`. Manual review confirmed the updated configuration in the Spanish status note.

Decode reached **22.089 tok/s** with 22.18, 23.02, 21.20 and 22.81 across the four turns. All 19 requests cleared 20. Median TTFT was 5.48 s. The task took 759.9 s after startup (154 s) versus 620.6 s for 105 repeat. Output grew from 7,883 to 11,152 tokens. Time per verification row fell from 42.81 to 38.55 ms across different generation paths. See the repeat below.

GPU energy from first request through last response was 31.14 Wh including gaps, with 148.6 W after first tokens. The 105 A1 sensor trace missed two requests, so it cannot establish a full-task energy saving. [Samples](data/maya-power-123-a1-solo.csv) · [Request windows](data/maya-power-123-a1-solo-requests.csv)

**123 B1 solo · All five replies and 16 tests passed.** The same binary matched all 40 first landings and recorded zero scratch allocation failures. Decode reached **22.474 tok/s** with 20.58, 27.89, 24.81, 21.54 and 20.40 by turn. Three of 23 qualifying requests fell below 20. Median TTFT was 4.45 s. The first turn alone accumulated 180.1 s waiting for first tokens.

Effective time per verified row fell from 40.35 ms (105 solo) to 37.79 ms. The run generated 14,504 measured tokens against 10,001 for 105. Task time increased from 680.0 to 953.8 s excluding startup (193 s for 123). GPU energy including gaps rose from 26.99 to 39.03 Wh. After first tokens the GPU averaged 149.2 W and 0.1516 tok/J versus 140.2 W and 0.1545 tok/J. This run establishes a decode record without demonstrating better energy efficiency. [Samples](data/maya-power-123-b1-solo.csv) · [Request windows](data/maya-power-123-b1-solo-requests.csv)

**123 A1 repeat · All four answers passed again.** The 17 requests cleared 20 tok/s, with turn rates of 22.24, 22.05, 21.51 and 23.69. Effective cost was 38.46 ms per verified row. All 40 first landings matched and scratch allocation failures remained at zero. The Spanish note correctly reported the updated settings including batch size 25. The two A1 runs used the same fixture and followed different tool paths.

The repeat reached 22.330 tok/s. Median TTFT was 6.19 s and the task took 701.8 s after 205 s startup. GPU energy including gaps was 28.09 Wh, with 148.0 W after first tokens. [Samples](data/maya-power-123-a1-repeat.csv) · [Request windows](data/maya-power-123-a1-repeat-requests.csv)

**123 B1 repeat · Startup timeout.** The server was still loading at 540 seconds. The readiness check exhausted its 110 attempts and exited with code 77 before the first task request. The VM reported nearly 98% full I/O pressure over a ten-second window during loading. This observation does not identify the cause. The host CPU telemetry had a 152-second gap during startup. No task rate, TTFT, energy or quality score enters the timed series. Trial 125 uses a new log directory with the same binary, flags and readiness limit.

**B1 startup under I/O pressure.** The 125 retry also timed out before the first task request. The VM reported 97.8% full I/O pressure over 60 seconds during loading. Trial 126 set `MAYA_DS4_LOAD_THREADS=2 MAYA_DS4_LOAD_INTERLEAVE=0` for the process only. The server became ready in 410 seconds. Both settings were verified inside the container. Unset both to restore defaults. The single streaming reader used during decode is independent of the loader pool.

| B1 attempt | Loader threads | Interleave files | Readiness |
|---|---:|---|---|
| 123 solo | 12 | Yes | 193 s |
| 123 repeat | 12 | Yes | Still loading at 540 s, timed out |
| 125 repeat | 12 | Yes | Still loading at 560 s, timed out |
| 126 repeat | 2 | No | 410 s |

The runs used the same binary and 110 readiness attempts. Storage load and page cache state were uncontrolled. The two settings changed together. These observations support testing file order under contention and do not establish a general startup speedup.

**126 B1 repeat · Partial session.** The 1,300 s driver deadline includes startup. Readiness consumed 410 s, leaving about 890 s for a task that had taken 953.8 s in 123 solo. The driver checks time between requests. It recorded 18 requests over 913.0 s and stopped during turn four without reaching turn five. All 40 first landings matched. The host check passed, but the completeness check rejected the partial session (exit 76). It contributes no verified rate or energy comparison. The only complete B1 session with this cache remains 123 solo.

### Overlapping expert reads with the shared expert

**128 · Experimental.** Apply [window fetch](../tools/maya-fetch128.patch) after 105 and 123, with the same cache flags as 123. Set `DS4_TEST_FETCH128=1` to queue mapped expert reads on the second HIP stream after route publication. The shared feed-forward work stays on the main stream. It must wait for the fetch event before grouping the expert plan. Single-token and attention-overlap paths retain their original ordering. Unset the flag to revert. The test binary starts with SHA-256 `7ba4761e44a0`. Use the two loader settings from 126. A log marker confirms submission to the other stream, which alone cannot demonstrate concurrent execution or a speed gain.

**128 A1 solo · Startup timeout.** The server was still loading at 500 s. The readiness check returned 77 before a task request. No decode or quality result. Trial 130 uses the same binary with one loader, interleaving disabled and 125 readiness attempts. The overall 1,300 s driver deadline remains unchanged.

**130 A1 solo · Wrong deadline year.** Startup took 252 s. The second-stream marker appeared and all 40 first landings matched. The revenue table and invalid-line warning passed. The action list used January 2026 instead of 2027. The YAML contained a list outside the simple validator's grammar. Manual inspection confirmed the required numeric limits but did not establish support for additional keys. This session fails quality regardless of the YAML review.

All 17 qualifying requests exceeded 20 tok/s. The engine reported 22.863 tok/s across 12,040 measured tokens. Effective time per verified row was 37.57 ms versus 38.46–38.55 ms in the two 123 sessions. Different outputs and loader settings limit attribution. Median TTFT was 5.74 s, task time 779.3 s and GPU energy 32.43 Wh including tool gaps. [Samples](data/maya-power-130-a1-solo.csv) · [Request windows](data/maya-power-130-a1-solo-requests.csv)

**130 B1 solo · Incomplete.** Startup took 139 s. The driver marked the run partial after 20 requests and 1,242.5 s of task time. Turn four ended on a tool call and turn five never started. The outer timeout returned 124. All 40 first landings matched, the second-stream marker appeared and no out-of-memory message was recorded. No session rate or task energy is credited. Keep the second-stream patch disabled by default.

### PCIe and VRAM checks

Run `python3 host/gfx906-aperture.py` from the repository root on the host and again in the guest. The [read-only probe](../host/gfx906-aperture.py) decodes the [Linux PCI resource size mask](https://docs.kernel.org/admin-guide/abi-testing.html) in MiB. On this Radeon VII during A1 trial 115 both links reported 8 GT/s ×16, their advertised maximum.

| View | Driver | BAR0 | Advertised BAR0 sizes in MiB |
|---|---|---:|---|
| Physical host | vfio-pci | 256 MiB | 256, 512, 1024, 2048, 4096, 8192, 16384 |
| Guest | amdgpu | 256 MiB | 256 |

The guest reported 16,368 MiB of VRAM, 16,309.9 MiB in use and a 256 MiB CPU-visible window. Graphics RAS reported zero corrected and zero uncorrected errors at that instant. Increasing the aperture could change CPU access to VRAM. It does not add GPU memory or widen the link. The sampled fetch kernel reads pinned host RAM in the opposite direction. No resize was attempted. A larger aperture requires separate host resource and guest compatibility checks with the device offline.

### GPU energy

Read the Radeon VII PPT sensor (`hwmon/power1_input`, microwatts) about five times per second. Match timestamps to client request start, first streamed token and response end. Integrate with trapezoids and linear interpolation at boundaries. Discard incomplete requests. Reject sampling gaps longer than 0.5 s. These GPU estimates exclude host CPU and RAM, power supply losses and other server components. The 250 W board rating is not a measured average.

**A1 repeat, partial coverage.** Sampling started 68.74 s into the task, during request 2. Only requests **3–18** are covered in full. They used 23.08 kJ up to first token (152.7 W mean) and 51.53 kJ afterwards (140.3 W mean, 7,532 subsequent tokens, **0.1462 tok/J**). Their combined 20.73 Wh excludes tool gaps, startup and the first two requests. No full-task estimate or energy saving can be inferred.

[Sensor samples](data/maya-power-105-a1-repeat.csv) · [Request windows](data/maya-power-105-a1-repeat-requests.csv). Times are seconds relative to task start. Run `python3 tools/maya_power.py docs/data/maya-power-105-a1-repeat.csv`. The efficiency numerator subtracts one first token per request. This is a client-time energy metric, distinct from engine decode timing.

**B1 solo, complete coverage.** [Sensor samples](data/maya-power-105-b1-solo.csv) cover the 679.990 s task including tool gaps (27.00 Wh), excluding startup. The [21 requests](data/maya-power-105-b1-solo-requests.csv) used 26.91 Wh, including 32.07 kJ to first token (157.0 W) and 64.79 kJ subsequently (140.2 W, 10,010 tokens, 0.1545 tok/J). Energy includes short requests that the decode benchmark excludes.

**A1 108, complete coverage.** The [sensor samples](data/maya-power-108-a1-solo.csv) cover the full task (24.96 Wh excluding startup). The [18 requests](data/maya-power-108-a1-solo-requests.csv) used 24.89 Wh, averaging 155.0 W to first token and 141.7 W afterwards (0.1451 tok/J). For the comparison above sum both intervals for requests 3–18 only, excluding tool gaps.

**A1 109, failed task.** The [sensor samples](data/maya-power-109-a1-solo.csv) cover 26.98 Wh including tool gaps. The [20 requests](data/maya-power-109-a1-solo-requests.csv) used 26.91 Wh. Average draw was 158.0 W to first token and 141.5 W afterwards. Red bars indicate turns from a failed session, even when power coverage is complete.

**A1 110, complete coverage.** [Sensor samples](data/maya-power-110-a1-solo.csv) cover 25.02 Wh for the task. The [18 requests](data/maya-power-110-a1-solo-requests.csv) used 24.95 Wh with mean GPU power of 157.6 W to first token and 140.8 W afterwards. Requests 3–18 used 20.839 Wh compared with 20.726 Wh for 105 repeat.

**A1 112, failed task.** [Sensor samples](data/maya-power-112-a1-solo.csv) cover 22.46 Wh including tool gaps. The [19 requests](data/maya-power-112-a1-solo-requests.csv) used 22.38 Wh with mean GPU power of 157.1 W to first token and 142.7 W afterwards.

**A1 118, failed task.** [Sensor samples](data/maya-power-118-a1-solo.csv) cover 18.24 Wh including tool gaps. The [21 requests](data/maya-power-118-a1-solo-requests.csv) used 18.16 Wh and averaged 141.4 W after first token.

**A1 117, task passed with allocation errors.** [Sensor samples](data/maya-power-117-a1-solo.csv) cover 25.48 Wh including tool gaps. The [19 requests](data/maya-power-117-a1-solo-requests.csv) used 25.41 Wh and averaged 141.5 W after first token.

**A1 116, passed.** [Sensor samples](data/maya-power-116-a1-solo.csv) cover 25.98 Wh including tool gaps. The [18 requests](data/maya-power-116-a1-solo-requests.csv) used 25.91 Wh and averaged 142.8 W after first token.

**A1 115, failed task.** [Sensor samples](data/maya-power-115-a1-solo.csv) cover 18.54 Wh including tool gaps. The [16 requests](data/maya-power-115-a1-solo-requests.csv) used 18.48 Wh and averaged 138.3 W after first token.

**A1 113, failed task.** [Sensor samples](data/maya-power-113-a1-solo.csv) cover 24.37 Wh including tool gaps. The [19 requests](data/maya-power-113-a1-solo-requests.csv) used 24.28 Wh with mean GPU power of 153.2 W to first token and 142.6 W afterwards.

![GPU joules per token, mean power and request energy by complete turn](img/maya-energy.svg)

The chart omits A1 105 repeat turn 1 because coverage is incomplete. For turns 2, 3 and 4 the GPU used 6.683, 7.517 and 6.394 J per token after the first token of each request. Turn 3 is both the slowest and the most energy intensive per token in that session.

### Session log

The [request counters](data/maya-resume.csv) cover 724 requests in 37 sessions. Run `python3 tools/maya_resume.py` from the repository root to regenerate the numbers. The [outcomes](data/maya-outcomes.tsv) come from independent checks of tool results and saved artifacts. The chart and table include failed tasks. No prompts, generated text or private conversations are needed for the calculation.

| Run / task / attempt | Task checks | Measured tokens | Decode tok/s | Median | ≥20 | TTFT median s | Wall s | Calls | Limit hits |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 90 B1 solo | 15 tests, missing turn 4 answer | 16872 | 20.930 | 20.25 | 11/22 | 3.02 | 1112.3 | 25 | 2 |
| 90 A1 solo | Wrong year, missing table | 8048 | 20.547 | 21.87 | 16/19 | 5.93 | 608.7 | 19 | 0 |
| 90 A1 repeat | Wrong year, missing table | 10115 | 19.893 | 20.73 | 12/20 | 4.83 | 749.7 | 18 | 0 |
| 92 B1 solo | 10 tests, no exporter | 12587 | 20.389 | 20.49 | 11/20 | 5.21 | 921.1 | 23 | 1 |
| 93 A1 solo | All four turns correct | 6688 | 19.453 | 20.09 | 10/19 | 5.10 | 567.8 | 17 | 0 |
| 93 A1 repeat | Wrong year | 8184 | 20.105 | 21.28 | 14/18 | 6.51 | 635.7 | 17 | 0 |
| 94 B1 solo | 15 tests, offline recount | 14470 | 22.361 | 21.27 | 20/26 | 6.13 | 1006.3 | 29 | 1 |
| 95 B1 repeat | 15 tests, all five turns | 13629 | 21.605 | 20.98 | 14/23 | 3.10 | 928.8 | 27 | 1 |
| 95 A1 solo | Wrong year | 9678 | 20.509 | 21.38 | 16/17 | 4.90 | 709.7 | 15 | 0 |
| 95 A1 repeat | Missing table | 7711 | 20.511 | 20.80 | 16/21 | 5.51 | 611.0 | 20 | 0 |
| 97 A1 solo | Wrong year | 10110 | 20.194 | 20.48 | 12/17 | 4.30 | 746.6 | 18 | 0 |
| 97 A1 repeat | Wrong year | 5083 | 20.392 | 21.20 | 11/14 | 8.27 | 445.2 | 13 | 0 |
| 98 A1 base | All four turns correct | 8911 | 20.015 | 20.84 | 13/18 | 4.80 | 657.2 | 19 | 0 |
| 98 A1 solo | Wrong year | 7953 | 20.988 | 21.29 | 18/22 | 3.72 | 604.8 | 20 | 0 |
| 98 A1 again | No final answers on turns 2, 3 | 11867 | 20.669 | 21.03 | 14/19 | 5.20 | 835.9 | 21 | 0 |
| 100 A1 solo | No final answer on turn 3 | 9434 | 20.695 | 20.97 | 17/20 | 5.18 | 685.7 | 19 | 0 |
| 100 A1 base | All four turns correct | 11563 | 21.120 | 21.93 | 13/17 | 4.34 | 774.6 | 19 | 0 |
| 103 B1 solo | 16 tests, offline review | 13715 | 21.119 | 20.87 | 16/25 | 2.72 | 978.9 | 27 | 0 |
| 105 A1 solo | All four turns correct | 7883 | 20.118 | 21.61 | 13/18 | 7.01 | 621.9 | 16 | 0 |
| 105 A1 repeat | All four turns correct | 7883 | 20.169 | 21.55 | 12/18 | 7.01 | 620.6 | 16 | 0 |
| 105 B1 solo | 15 tests, all five turns | 10001 | 21.471 | 20.81 | 12/20 | 2.17 | 680.0 | 22 | 0 |
| 108 A1 solo | All four turns correct | 7883 | 20.209 | 21.81 | 13/18 | 6.99 | 620.3 | 16 | 0 |
| 109 A1 solo | No final answer on turn 3 | 8650 | 20.271 | 22.24 | 14/20 | 6.99 | 667.7 | 20 | 0 |
| 110 A1 solo | All four turns correct | 7883 | 20.215 | 21.86 | 14/18 | 6.98 | 620.1 | 16 | 0 |
| 112 A1 solo | Wrong year | 7175 | 20.391 | 21.96 | 15/19 | 5.08 | 554.6 | 17 | 0 |
| 113 A1 solo | Wrong year | 8167 | 20.419 | 21.24 | 13/19 | 5.09 | 607.9 | 17 | 0 |
| 115 A1 solo | Wrong year | 6070 | 20.868 | 21.98 | 13/16 | 6.75 | 472.7 | 14 | 0 |
| 116 A1 solo | All four turns correct | 8406 | 20.511 | 22.25 | 15/18 | 6.94 | 636.2 | 16 | 0 |
| 117 A1 solo | All four turns correct | 8659 | 20.748 | 21.18 | 14/19 | 5.09 | 628.0 | 21 | 0 |
| 118 A1 solo | Wrong year, no turn 2 answer | 4938 | 21.226 | 21.90 | 16/21 | 5.41 | 451.0 | 21 | 0 |
| 123 A1 solo | All four turns correct | 11152 | 22.089 | 23.38 | 19/19 | 5.48 | 759.9 | 18 | 0 |
| 123 B1 solo | 16 tests, all five turns | 14504 | 22.474 | 22.74 | 20/23 | 4.45 | 953.8 | 25 | 0 |
| 123 A1 repeat | All four turns correct | 9845 | 22.330 | 23.56 | 17/17 | 6.19 | 701.8 | 16 | 0 |
| 130 A1 solo | Wrong year, config review | 12040 | 22.863 | 23.51 | 17/17 | 5.74 | 779.3 | 16 | 0 |
| 131 A1 solo | All four turns correct | 10283 | 22.610 | 23.15 | 17/17 | 6.27 | 702.4 | 20 | 0 |
| 131 B1 solo | 16 tests, all five turns | 12191 | 23.923 | 24.55 | 17/18 | 3.82 | 794.2 | 22 | 0 |
| 131 B1 repeat | 15 tests, inexact rename | 17059 | 25.814 | 23.07 | 21/23 | 1.80 | 945.3 | 27 | 1 |

**Workloads.** The four-turn A1 agent uses synthetic notes, order data, an API documentation fixture and a history rebuild. B1 has five coding turns including a bug fix, a rename, a CSV exporter and tests. Both use sandbox tools, medium reasoning, one user, a fresh process, an excluded warmup and up to 4,096 tokens per request. Wall time includes input processing, tools and harness overhead. Cold starts of about 138 s are separate. TTFT and tool counts include short requests too. The two 95 agent sessions delivered 13.17 output tokens per wall second combined. Coding runs 94 and 95 delivered 14.55 combined. Later inputs depend on tool choices, so session differences alone cannot establish a kernel speedup.

**Settings.** Start from the mapped XS session above (HIP executable SHA-256 prefix `344ce1c17a58`, 15 CPU threads, 32 draft slots per block, register copied experts by need, no fast copies or learned draft cost). Run 90 sets `DS4_STREAM_THREADS=1` instead of two. Run 92 adds `DS4_ATTN_F16_OUT=0` for FP32 output before the FP16 conversion in the cached attention projection. Run 93 uses 90 plus `MAYA_DS4_DSPARK_CUM=0.4`. Runs 94 and 95 use 92 plus `MAYA_GLM_ANSWER_RESERVE=1`. This server option changes reasoning behavior by reserving room for an answer or tools within the same cap. Run 97 adds the 0.4 confidence cut to 95.

**Coding.** In 90 all 15 tests passed but turn four lacked a final answer. A separate retry failed during cached FP16 attention with status 6 after two completed requests. It has no valid session rate. Run 92 avoided that failure but produced only ten passing tests and no exporter. In 94 and 95 the agent fixed the bug, preserved the exact rename, created the exporter and five additional tests, passed all 15 tests and wrote summaries of 133 and 115 words. Both reached the cap on request 18 with two valid writes and subsequently finished the task. This is limited evidence for reliability. There was also a gap in host telemetry in 94, with 19 quiet samples recorded.

**Agent.** Both 90 sessions used January 2026 instead of January 2027 and left the second turn unanswered. The first 93 session had the correct dates, priorities, all 20 revenue amounts, a warning on stderr for line 200, correct client settings and a Spanish report with the right total. The warning identified the line without the optional order ID. The second 93 session used the wrong year. In 95 one session failed on dates and the other finished the second turn with a tool call without returning the table. Both 97 sessions returned the table and changed the configuration correctly but used the wrong year.

**Experiment 98.** The control repeats 95 with the default CPU quantization schedule explicitly selected (`MAYA_DS4_LANE_XQ=0`). The alternative (`=1`) puts quantization work on the worker queue. The base run used January 2027, assigned the right priorities, returned all 20 amounts, warned on stderr for row 200 and order 10999, updated the client configuration and reported the correct total in Spanish. All four turns finished without a limit hit. The margin over 20 was 0.33 seconds across 8,911 measured tokens. Five of 18 requests fell below 20. The original client extrapolated 19.959 tok/s from first spans. Accounting for the continuation gives 20.015, or 13.56 measured tokens per wall second including tools. The resumed request had 17,723 initially reused tokens versus 17,781 reported by the client.

The first queued run (98 solo) reached 20.99 tok/s. It assigned all four deadlines to January 2026 in the report. The revenue table, warning and client settings passed. Its CPU lane took 25.51 ms per verified row versus 24.96 in the control. Different generated sequences and draft acceptance preclude attributing the session rate to the queue.

The second control (98 again) used the right dates and produced the table through a tool. Turns two and three ended with tool calls and no final answers. It therefore failed at 20.67 tok/s. Across the two controls, only one of two sessions met the combined speed and quality requirement.

**Experiment 100.** Starting from the 98 control, set `MAYA_DS4_ARENA_THP=1` for the process only. The guest used `madvise` for transparent huge pages. At readiness, the server cgroup reported 105,396,568,064 bytes of `anon_thp` out of 108,399,755,264 bytes of `anon` (97.2%). Startup took 138 s. The session reached 20.70 tok/s with the correct January 2027 deadlines and revenue table. The third turn changed the configuration but ended without a final answer. This fails the quality requirement.

Control 100 base explicitly set `MAYA_DS4_ARENA_THP=0`. The cgroup reported zero huge-page bytes out of 108,399,833,088 anonymous bytes. Startup again took 138 s. All four replies passed, including the two most urgent actions, the 20 revenue amounts and the Spanish report. The execution warning on stderr identified order 10999 by ID, without the CSV line number. The client estimated 20.988 tok/s. The engine recount of 19 spans across 17 requests gives **21.120 tok/s** with 30.67 seconds to spare over 20. The rebuilt request initially reused 10,873 tokens, versus 21,432 reported by the client. Including tools and prefill, the session delivered 14.93 measured tokens per second. Keep huge pages off for now. A single pair with different outputs does not establish a performance effect.

**Experiment 103, coding.** Run 95 settings with `MAYA_DS4_SFX_EXT=1` and `DS4_ROUND_LOG` enabled. When a draft repeats earlier text, the engine can extend it by up to four tokens before verification. In the [round counts](data/maya-suffix.csv), 440 DSpark rounds verified more tokens than the original proposal contained. Among these, 769 of 1,519 positions beyond the original length were accepted. This counts only positions past the recorded draft length. Shorter extensions can also replace rejected draft tails. Counters exclude warmup and include short requests.

B1 completed all five turns, including a 117-word summary. The six pre-existing files matched run 95 byte for byte and all 16 tests passed. The evaluator originally required exactly 15 tests, but the task asks for at least four new tests on top of ten. The exporter added six. We corrected the local count check to accept 14 or more and checked the exporter and test definitions separately. Keep this result in the offline review category. Only eight host-load samples were available and coverage stopped about ten minutes before the end. Median TTFT was 2.72 s, task time 978.9 s and startup 138 s. Compared with run 95 the engine spent less time per verified row but used more rows per generated token. No speedup is established.

**Accounting.** A soft close at a sentence boundary can split a request into two engine generations. The original validator rejected 94 because it expected one generation per request. An offline recount matched 29 spans to 27 requests. Run 95 checked this during execution and matched 26 to 24 for B1. The original client extrapolated the first span at 21.87 and 21.02 tok/s respectively. Engine logs also showed that one resumed request per B1 session overstated initial prefix reuse by 62 and 63 tokens on the client. The CSV records each engine span independently.

For each request sum generated tokens, excluding inserted close tokens. Subtract one first token per span for its rate numerator, and charge both decode times and any additional prefill to resume. Aggregate requests of at least 32 generated tokens as `sum(tokens) / sum(tokens / rate)`. The first prefill is measured separately. The wall column in the CSV is recorded once per session on its first row. The original failure of 94 remains flagged even though the numerical recount succeeded.

## Decode by turn

![Decode speed and cumulative first-token waits in every turn of the verified sessions](img/maya-turn-rates.svg)

**A1 and B1 each cleared 20 tok/s in every turn for the first time with the [experimental cache](#recent-expert-frequency-on-the-live-engine).** Trial 123 passed twice on A1 and once on B1. The previous fastest A1 pass (100 base) needed another 1.7 seconds of decode savings on turn 1 to reach 20 there. In the previous best B1 run (95 repeat), turn 2 reached 25.66 tok/s but turns 1 and 5 ran at 18.32 and 18.26. Turn 1 also accumulated 157.3 seconds of first-token waits. Faster decode alone leaves those waits in place.

The [same counters](data/maya-resume.csv) and request cutoff apply to each turn and the session. Decode time for a target rate is measured tokens divided by that rate. First-token waits are summed across requests, so they differ from the median per request in the session log.

## Turn completion

![Requests per turn by final stop reason](img/maya-turns.svg)

The frozen harness allows six model requests per A1 turn and ten per B1 turn. A request can contain several tool calls. When the last permitted request calls a tool, the loop ends before the model can summarize its result. This explains both unanswered turns in 98 again and the missing reply in 100 solo. The **Limit hits** column above counts only the 4,096-token cap per request. The [turn counters](data/maya-turns.csv) track the separate step limit and the final stop reason. A normal stop still requires checking the content.

## Time per verified row

![Effective milliseconds per verified row and target budgets](img/maya-budget.svg)

**Next target of 30 sustained tok/s per task.** With the verified 131 solo ratios, the agent needs 28.33 ms per row (24.6% less) and coding needs 28.71 ms (20.3% less). For the longer-term 50 tok/s goal, the budgets fall to 17.00 and 17.23 ms. This requires cutting effective row time by 54.8% and 52.2% respectively. Even the measured CPU lane alone exceeds both budgets. Reaching the target needs faster computation, fewer verified rows per token or a different division of work. The 25 tok/s column tracks the nearest milestone.

Run `python3 tools/maya_row_budget.py` to join the [engine counters](data/maya-decode.csv) with the request table. The same 32-token cutoff applies to complete requests. Rows/token divides verified rows by generated tokens. Kept divides accepted drafts by offered drafts. CPU lane and head wait are engine averages weighted by verified rows. They overlap and cannot be added. Effective ms divides the session's decode time under the above convention by verified rows, including the first-token adjustment and continuation cost. The final three columns give required milliseconds per row at unchanged rows/token, calculated as 1,000 divided by target tok/s and by rows/token. They are projections. The table includes quality failures.

| Run | Rows | Rows/token | Kept | CPU ms | Wait ms | Effective ms | At 25 | At 30 | At 50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 90 B1 solo | 20075 | 1.190 | 78.2% | 24.24 | 36.24 | 40.16 | 33.62 | 28.01 | 16.81 |
| 90 A1 solo | 9217 | 1.145 | 82.4% | 25.40 | 38.18 | 42.50 | 34.93 | 29.11 | 17.46 |
| 90 A1 repeat | 11953 | 1.182 | 78.0% | 24.84 | 38.00 | 42.54 | 33.85 | 28.21 | 16.92 |
| 92 B1 solo | 14748 | 1.172 | 79.3% | 25.62 | 37.52 | 41.86 | 34.14 | 28.45 | 17.07 |
| 93 A1 solo | 7971 | 1.192 | 78.2% | 24.83 | 38.89 | 43.13 | 33.56 | 27.97 | 16.78 |
| 93 A1 repeat | 9868 | 1.206 | 76.7% | 25.06 | 37.14 | 41.25 | 33.17 | 27.64 | 16.59 |
| 94 B1 solo | 16702 | 1.154 | 82.1% | 24.06 | 35.04 | 38.74 | 34.65 | 28.88 | 17.33 |
| 95 B1 repeat | 15638 | 1.147 | 83.0% | 23.87 | 36.74 | 40.34 | 34.86 | 29.05 | 17.43 |
| 95 A1 solo | 11256 | 1.163 | 80.1% | 26.15 | 37.51 | 41.92 | 34.39 | 28.66 | 17.20 |
| 95 A1 repeat | 8998 | 1.167 | 80.0% | 26.10 | 37.38 | 41.78 | 34.28 | 28.57 | 17.14 |
| 97 A1 solo | 12255 | 1.212 | 76.0% | 24.74 | 36.76 | 40.85 | 33.00 | 27.50 | 16.50 |
| 97 A1 repeat | 6042 | 1.189 | 78.4% | 26.08 | 37.14 | 41.26 | 33.65 | 28.04 | 16.83 |
| 98 A1 base | 10462 | 1.174 | 79.2% | 24.96 | 38.27 | 42.56 | 34.07 | 28.39 | 17.03 |
| 98 A1 solo | 9282 | 1.167 | 80.2% | 25.51 | 36.64 | 40.82 | 34.27 | 28.56 | 17.14 |
| 98 A1 again | 14084 | 1.187 | 77.6% | 24.02 | 36.42 | 40.76 | 33.70 | 28.09 | 16.85 |
| 100 A1 solo | 10938 | 1.159 | 80.8% | 24.99 | 37.22 | 41.68 | 34.50 | 28.75 | 17.25 |
| 100 A1 base | 13328 | 1.153 | 81.5% | 24.69 | 36.81 | 41.08 | 34.70 | 28.92 | 17.35 |
| 103 B1 solo | 16994 | 1.239 | 74.7% | 23.13 | 34.62 | 38.21 | 32.28 | 26.90 | 16.14 |
| 105 A1 solo | 9133 | 1.159 | 81.0% | 26.72 | 38.50 | 42.90 | 34.53 | 28.77 | 17.26 |
| 105 A1 repeat | 9129 | 1.158 | 81.1% | 26.71 | 38.66 | 42.81 | 34.54 | 28.78 | 17.27 |
| 105 B1 solo | 11543 | 1.154 | 82.3% | 25.04 | 36.49 | 40.35 | 34.66 | 28.88 | 17.33 |
| 108 A1 solo | 9127 | 1.158 | 81.1% | 26.22 | 38.41 | 42.74 | 34.55 | 28.79 | 17.27 |
| 109 A1 solo | 9937 | 1.149 | 82.1% | 26.99 | 38.57 | 42.94 | 34.82 | 29.02 | 17.41 |
| 110 A1 solo | 9127 | 1.158 | 81.1% | 26.45 | 38.63 | 42.73 | 34.55 | 28.79 | 17.27 |
| 112 A1 solo | 8392 | 1.170 | 79.7% | 26.72 | 36.98 | 41.93 | 34.20 | 28.50 | 17.10 |
| 113 A1 solo | 9538 | 1.168 | 79.8% | 25.73 | 36.96 | 41.93 | 34.25 | 28.54 | 17.13 |
| 115 A1 solo | 6959 | 1.146 | 82.5% | 27.76 | 37.63 | 41.80 | 34.89 | 29.08 | 17.45 |
| 116 A1 solo | 9730 | 1.158 | 81.0% | 25.75 | 37.98 | 42.12 | 34.56 | 28.80 | 17.28 |
| 117 A1 solo | 10007 | 1.156 | 81.4% | 25.01 | 37.61 | 41.70 | 34.61 | 28.84 | 17.31 |
| 118 A1 solo | 5576 | 1.129 | 84.7% | 25.65 | 37.52 | 41.72 | 35.42 | 29.52 | 17.71 |
| 123 A1 solo | 13096 | 1.174 | 79.1% | 21.15 | 34.17 | 38.55 | 34.06 | 28.39 | 17.03 |
| 123 B1 solo | 17076 | 1.177 | 79.2% | 20.20 | 33.73 | 37.79 | 33.98 | 28.31 | 16.99 |
| 123 A1 repeat | 11465 | 1.165 | 80.3% | 20.87 | 34.25 | 38.46 | 34.35 | 28.62 | 17.17 |
| 130 A1 solo | 14016 | 1.164 | 80.3% | 20.87 | 32.97 | 37.57 | 34.36 | 28.63 | 17.18 |
| 131 A1 solo | 12097 | 1.176 | 79.0% | 19.83 | 33.47 | 37.60 | 34.00 | 28.33 | 17.00 |
| 131 B1 solo | 14153 | 1.161 | 81.5% | 19.10 | 32.31 | 36.01 | 34.45 | 28.71 | 17.23 |
| 131 B1 repeat | 19169 | 1.124 | 86.0% | 18.47 | 31.47 | 34.48 | 35.60 | 29.66 | 17.80 |

# Live coding: one successful retry, below 20 tok/s

On 2026-12-25 the second XS attempt completed the first coding session (B1, workload `6ed05523cf8a0199`). This was live tool use, not replay. The bug fix and exact rename passed, 15 tests passed, and the harness recorded no invalid tool calls. One response reached its 4096-token limit. The earlier failed attempt below still counts against reliability. Both runs logged missing gfx906 rocBLASLt files, so those warnings alone do not distinguish failure from success.

[Per-request measurements](data/maya-b1.csv): 26 requests across five user turns, from 10,255 to 43,965 prompt tokens. For the 25 outputs of at least 32 tokens, decode was **19.88 tok/s** (`sum(output) / sum(output / decode_tps)`), median 19.43, with 10/25 at or above 20. Including the short response gives 19.87. These rates include reasoning and tool output, not just visible text.

The session took **958.6 s** including tools and harness overhead, excluding startup and the failed attempt. Of 942 s in model requests, 265 s were waits for the first token (median 2.1 s, maximum 87 s). The 13,722 output tokens therefore amount to 14.3 tok/s end to end. This is one seed, not a sustained pass or a result for the separate general-agent workload.

## Where B1 spends its decode time

For serial wall time, append `--wall 958.6` to the command below. Across **all** requests, 265.20 s elapsed before the first streamed token, 409.07 s from there to the first text or tool delta, and 268.15 s from that delta to request completion. Another 16.18 s fell outside requests. The middle interval includes reasoning and any buffering; if no text or tool delta arrived, the driver used request end. It is not a direct measure of thinking time.

A fivefold wall-time speedup requires finishing in **191.72 s**. Removing the middle interval entirely would give only 1.74×, and instant generation after the first token would give 3.41×, holding the rest fixed. Turn 1 accounts for 165.35 s of first-token waits; turn 4 accounts for 298.22 s of the middle interval. These are separate optimization targets. Changing reasoning effort can change the work and must be evaluated live, not reported as an engine speedup.

Run `python3 tools/maya_budget.py docs/data/maya-b1.csv docs/data/maya-b1-counters.csv` to reproduce the breakdown. The budget delta is the harness decode time minus output / 20, excluding responses shorter than 32 tokens. Positive means too slow. The last column uses engine time divided by all verified rows, including rejected drafts; it is not a kernel timing.

| User turn | Output | Decode tok/s | Budget delta (s) | ms/verified row |
|---|---:|---:|---:|---:|
| 1 | 1354 | 17.04 | +11.76 | 45.05 |
| 2 | 3082 | 24.11 | -26.27 | 38.00 |
| 3 | 411 | 20.98 | -0.96 | 40.32 |
| 4 | 8426 | 19.26 | +16.19 | 43.60 |
| 5 | 419 | 17.21 | +3.39 | 50.18 |
| All | 13692 | 19.88 | +4.11 | 42.69 |

The fast second turn masks three slower turns. Request 8 generated 2609 tokens with 2776 verified rows at 36.32 ms/row. Request 16 needed 5026 rows for 4096 tokens at 46.19 ms/row. It rejected 779 DSpark drafts and 152 lookup drafts. Even eliminating the extra rows at fixed average cost would give only about 21.65 tok/s on that request. This is a hypothetical limit at fixed cost, not a projected speedup: shorter windows can raise cost per row.

Proposed B1 follow-up: compare `DS4_DRAFT_COST=1` with the existing mixed CPU/GPU default on identical recorded requests, with a control on each side. Check verified rows **and** row cost, then repeat live with tests. Do not trade away the lookup gains on request 8 (1397/1483 accepted) or count a replay as live quality evidence.

## First attempt: unresolved failure

On 2026-12-25 the tuned XS configuration with `DS4_DRAFT_VRAM=32` returned `cublasGemmEx (cached attn f16): status 6` on the coding workload. The short benchmark above does **not** establish 20 tok/s for coding or tool use. The error alone does not establish an out-of-memory condition.

In [Maya v1.2.35](https://github.com/mw00/project-maya/blob/48e7fc22b7821641eaef1f323f15aa414a63a418/src/ds4/ds4_model.cu#L26378-L26390), the HIP build calls `hipblasGemmEx` with transposed weights, FP16 inputs **and output**, and FP32 compute. The cache here holds reconstructed attention **weights**, not conversation history. The narrow TN smoke check exercises this type combination, not the unknown failing dimensions.

**Static localization, not a runtime trace.** Of four calls in this revision, `wq_b` requires a WMMA slab; the [HIP device check](https://github.com/mw00/project-maya/blob/48e7fc22b7821641eaef1f323f15aa414a63a418/src/ds4/ds4_kernels.cu#L8163-L8177) accepts only gfx11/gfx12. Both `wo_b` paths require `slab_ar` (one via `xlayer_base`), which requires `nm > 2`. With native gfx906 identification and `nm = 1`, only [the grouped wo_a call](https://github.com/mw00/project-maya/blob/48e7fc22b7821641eaef1f323f15aa414a63a418/src/ds4/ds4_model.cu#L26494-L26530) remains. Its output stride is `OG * o_lora`, not necessarily the matrix height; input stride depends on packing. Confirm the deployed build, reported architecture and group size before treating this as a diagnosis. An earlier asynchronous error could also surface here.

First A/B: replay **both** requests in order on fresh servers, changing only `DS4_ATTN_F16_OUT=0` in B. For cached `wo_a` this selects FP32 output followed by conversion to FP16 while retaining the reconstructed weights. Separately test `DS4_ATTN_W_CACHE=0` against A. Record output correctness, prefix reuse, prompt time, decode and memory; neither switch is a validated fix.

Capture the projection, dimensions, strides, hipBLAS error name and available memory. In the same ROCm environment, reproduce the logged shape with [replay_tn](../rocm/replay_tn.cpp) (`M N K LDA LDB LDC` in that order). This tests dispatch and padding, not the original pointer offsets, stream, workspace or memory pressure.

# Prompts

`MAYA_DS4_EXPERT_MMQ=1`, Maya's int8 expert path, is off by default. It reads 2K / 8K prompts at 118 / 208 tok/s instead of 88 / 145 (medians of nine). Perplexity over 8190 tokens is 9.445 with it and 9.474 without. `DS4_PLACE_UNIFORM=1` adds nothing (117 / 199) and lowers decode. The published RTX 5070 figures, 459 / 1094, remain far away: this card has no tensor cores and half the PCIe bandwidth.

# Against strata-dsv41 on the same file

Mix-128G quantization of the same checkpoint, no drafter, 16K context, Maya's benchmark session (a 2K prompt first, then three questions of 256 tokens, then prompts), three starts each:

| Tokens per second, median (range) | strata-dsv41, patches 0001-0008 | Maya, switches above |
|---|---:|---:|
| Decode | 12.8 (12.5-13.4) | **16.5** (16.2-17.4) |
| Prompt, 2K | 114 (102-126) | 119 (116-120) |
| Prompt, 8K | 210 (183-211) | 200 (192-215) |

Maya is about 29 % faster at decode in this session. `strata-dsv41` reaches 15.0-15.8 on the same questions when no long prompt came before: the prompt leaves its VRAM expert cache fitted to that prompt. Patch 0009, made after this comparison, brings that session to 15.6 tok/s, still below Maya.

# Not verified

- Other DeepSeek quantizations, more than one card, several conversations.
