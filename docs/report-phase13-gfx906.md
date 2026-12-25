---
title: "Phase 13: new text in one conversation on gfx906 (patches 0064-0066)"
date: "2026-12-25"
lang: en
---

# Summary

**Model files (correction, 2026-12-25).** These runs used a community fine-tune of Qwen4-35B-A3B in the same architecture, quantization format and file size, not the official file. The effect of the patches (before against after) is measured on equal files and stands. Quality figures and accepted drafts can differ with the official file.

Radeon VII, stock clocks, Qwen4-35B-A3B GSQ-RCO IQ2_S (all experts in VRAM), server, one conversation, greedy, answers of 512 tokens, MTP drafts with `--spec-min-p 0.5`, build from scratch, medians of three interleaved rounds (tokens per second). Before and now are the same program with the two switches off and on:

| New text | Before | Now | |
|---|---:|---:|---:|
| Python code | 168 | 192 | +14 % |
| Mathematics | 153 | 182 | +19 % |
| Technical explanation | 152 | 177 | +16 % |
| C++ code | 150 | 170 | +13 % |
| Comparison | 128 | 140 | +9 % |
| Essay | 104 | 120 | +15 % |
| Story | 104 | 118 | +13 % |
| Letter in Spanish | 98 | 108 | +10 % |
| **All eight** | 127.1 | **145.3** | **+14 %** |

Each engine gives the same eight answers in all three rounds. The answers differ between the two engines, because the arithmetic of the new kernels is not the same (see the correction below).

# What changed

A 4-row verify window reads about 3 GB, 3.7 ms at the measured bandwidth, and took 16 ms: most kernels kept too few bytes in flight.

- **0065:** the hyper-connection read, 80 launches per window, is laid out so that weights are requested ahead: 52 -> 30 us. `STRATA_GFX906_NARROW_HC=0` turns it off.
- **0066:** the dense products and the output head keep the activations in registers and load only weights in the loop. `STRATA_GFX906_NARROW_DENSE=0` turns it off.
- **0064, off by default:** `STRATA_GFX906_SHORT_INT8=1` runs prompts of 256 to 1023 tokens on the int8 kernels. The first token of a 572-token prompt comes after 482 instead of 775 ms, but the output moves more than in the controls, so it stays an option.

# Output

Not bitwise. Teacher-forced, mean KL (top-1 agreement of 479 tokens):

| Text | 0065-0066 | Control: another summation order in the old kernels |
|---|---:|---:|
| Essay | 0.029 (458) | 0.038 (449) |
| New code | 0.0014 (476) | 0.0009 (475) |

Patch 0064, KL (top-1 agreement), against the FP16 prompt kernels:

| Prompt | int8 | Control: prompt cut elsewhere |
|---|---:|---:|
| Essay, 400 tokens | 0.045 (142 of 149) | 0.027 (148) |
| Code, 397 tokens | 0.0015 (147 of 148) | 0.0003 (148) |

# Correction (2026-12-25)

The messages of patches 0065 and 0066 say that only the order of the sums changes. **That is wrong.** A review found two more differences:

- The old kernels keep, for every block of 32 activations, the sum of the original values and use it for the minimum term of Q4_K and Q5_K weights. The new ones use the sum of the rounded values. This is another formula, not another order.
- 0065 leaves out the clamp that protects that sum from overflowing in fp16. No overflow has been seen, but it is a defect.

A version with the old formula and the clamp is in the test described under "Not verified". The code or the messages will be corrected according to its result.

# What did not help

- Kernel arguments in VRAM instead of host memory: 149.9 against 149.8 tok/s.
- Drafts of up to 8 rows on new text: 2.60 instead of 2.27 tokens per round, but 34.8 instead of 19.6 ms.
- HIP graph options (queues, segment scheduling): none better than the default.

# Not verified

- **Whether the changed answers are worse, not only different.** The KL above measures distance from the old kernels, not direction. In a first look at UD-IQ4_XS, with these patches and three more that are not published, two Spanish letters had more language errors than two from the old kernels; on IQ2_S both engines make such errors. That is too little to conclude anything. A test on human-written text and a blind reading are queued. Until then, `STRATA_GFX906_NARROW_HC=0 STRATA_GFX906_NARROW_DENSE=0` gives the old kernels.
- UD-IQ4_XS: its output head (Q6_K) is not covered by 0066, and part of its time is on the CPU. Being measured.
- Other cards of the family.

Raw figures: `docs/data/qwen4-iq2s-new-text-2026-12-25.tsv`.
