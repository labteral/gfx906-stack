---
title: "Project Maya on a Radeon VII: DeepSeek-V4.1-Flash-1214 with the DSpark drafter"
date: "2026-12-24"
lang: en
---

# Summary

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

The first three stream experts from RAM over PCIe during draft windows and keep them in VRAM; the fourth turns on Maya's own AVX2 rows for 1-bit experts, which the same default switches off on AMD. Maya's changelog says the path was measured on one NVIDIA card only; no fault on discrete AMD cards is described there. Answers were read and are coherent.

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

On 2026-12-25 XS completed A1, a synthetic four-turn agent workload with real sandbox tools, a fixture for the documentation page, medium reasoning and a simulated history rebuild on turn 4. No private conversations were used. This is a separate workload from B1, not a production app measurement. [Requests](data/maya-a1.csv) and [verification counters](data/maya-a1-counters.csv) cover one seed only.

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

Next isolated test: compare `DS4_DRAFT_COST=1` with the existing mixed CPU/GPU default on identical recorded requests, with a control on each side. Check verified rows **and** row cost, then repeat live with tests. Do not trade away the lookup gains on request 8 (1397/1483 accepted) or count a replay as live quality evidence.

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
