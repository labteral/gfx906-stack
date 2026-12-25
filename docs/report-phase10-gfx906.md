---
title: "Phase 10: 64-token verify windows on gfx906 (patches 0046-0050)"
date: "2026-12-23"
lang: en
---

# Summary

**Model files (correction, 2026-12-25).** These runs used a community fine-tune of Qwen4-35B-A3B in the same architecture, quantization format and file size, not the official file. The effect of the patches (before against after) is measured on equal files and stands.

When an answer copies text from the prompt (editing a file, quoting a document), the drafter guesses long runs correctly and the engine can check many tokens in one pass. Upstream Strata has windows of up to 64 tokens for NVIDIA (pull requests 8211 by Zachary Blasczyk and 8149 by RubenTorney). The gfx906 build was limited to 8 rows, and widening it alone gave 0-6 %, because each extra row read the weights again. Patches 0046-0050 add gfx906 kernels that share those reads.

Radeon VII, Qwen4-35B-A3B GSQ-RCO IQ2_S (all experts in VRAM), stock clocks, greedy, from-scratch build, three interleaved rounds, medians:

| Workload | 0001-0045 | 0001-0050 | Speed-up |
|---|---:|---:|---:|
| 20 whole-file edits, 44K tokens, 16 file types (one round) | 222 | 440 | 1.98x |
| Python edit | 232 | 532 | 2.29x |
| C++ edit | 220 | 482 | 2.18x |
| JSON edit | 191 | 417 | 2.18x |
| Quotation | 238 | 544 | 2.29x |
| 8 new texts, overall | 118.0 | 117.6 | 1.00x |

# UD-IQ4_XS (part of the experts on the CPU)

Same protocol, medians of three interleaved rounds:

| Workload (Qwen4 UD-IQ4_XS) | 0001-0045 | 0001-0050 | Speed-up |
|---|---:|---:|---:|
| 20 whole-file edits (one round) | 200 | 367 | 1.84x |
| Python edit | 199 | 380 | 1.91x |
| C++ edit | 179 | 292 | 1.63x |
| JSON edit | 170 | 255 | 1.50x |
| Quotation | 209 | 408 | 1.96x |
| New essay | 86 | 86 | 1.00x |
| New code | 139 | 137 | 0.99x |

The four copying answers are identical in all six runs. The files were compared with three runs of the previous engine: 18, 17 and 16 of 20 are identical. The previous engine compared with itself gives 17, 16 and 15, because this mode is not deterministic from run to run. The new engine makes the exact requested edit in 17 files, the three previous runs in 16, 14 and 13. (Corrected the same day: an earlier version took two of the comparisons with the new engine for the previous engine against itself.) The files that vary were read: they differ in how a renamed word was written or in an opening code fence, and no kind of error appears only in the new engine. New texts vary between runs in both engines.

# Kernels

Time of a 64-token window: 234.8 -> 101.1 ms. Profiled stages, ms:

| Stage | Before | After |
|---|---:|---:|
| GDN query/key/value projection | 43.3 | 6.3 |
| Hyper-connection read | 57 | 19 |
| Output head | 25.0 | 4.7 |
| Out projections | 22.7 | 4.2 |
| Shared expert | 17.2 | 4.5 |
| Router | 10.0 | 2.0 |

The routed experts are now the largest stage (about 35 ms). An expert tile saved 1-47 % in a microbenchmark but only about 3 % of a window on IQ2_S; it is not in the series.

# Output

- All six prompts of the copy set and all eight new texts are identical to the previous engine in every run.
- 19 of the 20 edited files are identical. The other, a C++ file in which `string` had to be renamed, differs in one place; neither engine made the exact requested edit there.
- The new kernels are not bitwise (another order of float sums, differences of about 1e-6 of the rms). Teacher-forced on an essay, the mean KL is 2.8e-2, against 3.8e-2 for another summation order of the old kernels and 5.5e-2 for changing the KV cache from int8 to Q4_0. On a code edit it is 2.6e-5 with every top-1 token equal.
- Windows of up to 8 rows run the old kernels, and a wide window opens only after 12 (16 rows) or 32 (64 rows) matched tokens, so text that does not copy keeps its exact output.

# Choosing between 32 and 64 rows (patch 0051)

On UD-IQ4_XS the first 64-row window after a server start takes 157-165 ms, later ones about 120-133, and the policy judged the width by that one sample, so short edits stayed on 32 rows. Patch 0051 drops the first sample of each width, takes three more, and then compares accepted tokens per millisecond. Three interleaved rounds, medians in tok/s:

| UD-IQ4_XS | 0001-0050 | 0001-0051 | Change |
|---|---:|---:|---:|
| C++ edit | 288 | 348 | +21 % |
| Python edit | 366 | 409 | +12 % |
| JSON edit | 245 | 319 | +30 % |
| Quotation | 404 | 435 | +8 % |
| 20 whole-file edits (one round) | 365 | 365 | 0 % |

- The four texts are identical in all six runs. 17 of the 20 files are identical, in the range of this mode's own variation (15 to 17).
- Whole files do not gain: they already used 64 rows. IQ2_S is unchanged: every text and all 20 files identical, speeds within 0.6 %.
- One Python run fell to 305 tok/s because of a single 556 ms window; its cause is unknown.
- In a simulation, copies cut about every 40 tokens lose about 3 % with the new rule. Not measured on the card.

`STRATA_LOOKUP_WIDE_RATE=0` restores the old rule. Raw figures: `docs/data/wide-windows-0051-2026-12-24.tsv`.

# Through the server

UD-IQ4_XS with a production configuration (OpenAI API, 256K context, int8 KV, MTP `--spec 4 --spec-min-p 0.5`, pictures on), 2026-12-24, one server start per engine, stock clocks:

| Check | 0001-0037 | 0001-0050 |
|---|---:|---:|
| File edit of 1152 tokens at temperature 0.6, five seeds, tok/s (median) | 203 | 347 |
| Same, edits exactly as requested | 5 of 5 | 5 of 5 |
| New text at temperature 0.6, four prompts, tok/s (median) | 106 | 105 |
| Four simultaneous requests (one slot, queued): all answers valid, total time | yes, 14.3 s | yes, 11.9 s |
| VRAM free with everything loaded | 812 MiB | 582 MiB |

In an earlier test of the new engine alone, a 52 555-token prompt was read at 1562 tok/s and a fact in it answered correctly, and 5 of 5 tool calls were valid.

# Cost and switches

- 224 MiB more VRAM; the number of expert slots does not change on either quantization.
- `STRATA_LOOKUP_HOLD`, `STRATA_GFX906_WIDE_DENSE=0`, `_WIDE_HC=0`, `_WIDE_ROUTER=0`, `_WIDE_BF16=0`; `-DSTRATA_WINDOW_MAX_T=8` builds the previous engine.

# A bug caught before publishing

The first commit split of this series lost the line that returns the chosen tokens, so the from-scratch build answered "!!!!" to everything, while teacher-forced comparisons of the same binary looked normal. Lesson: read server text from the final from-scratch build; logits alone are not enough.

# Not verified

- The expert tiles on UD-IQ4_XS, where the microbenchmark saves more (17-47 %).
- Batched slots (`"parallel"` above 1), Radeon Pro VII, MI50 and MI60.

Raw figures: `docs/data/wide-windows-iq2s-2026-12-23.tsv` and `docs/data/wide-windows-iq4xs-2026-12-23.tsv`.
