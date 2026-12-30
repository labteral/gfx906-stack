# Qwen4-35B-A3B · One position routed to an expert

**30 December · Offline experiment 291.** For the Q4_K down projection of UD-IQ4_XS, a full block with one position takes 2,563 wave instructions in the new path and 4,496 in the [reduction control](qwen4-fold278.md). More positions cost 80 extra instructions per block. The new path requests wider weight loads. Device time and energy are open questions.

![Compiled wave instructions and vector loads for one to four positions at the same expert](img/qwen4-slots291.svg)

[HIP patch](../tools/qwen4-slots291.patch) · [Per-block counts](data/qwen4-slots291-work.csv) · [Whole kernel](data/qwen4-slots291.csv) · [Verifier](../tools/qwen4_slots291.py) · [CPU replay](../tools/qwen4_slots291.cpp)

The [next experiment](qwen4-batch298.md) keeps the one-position path and covers groups of two, three and four. It uses this build as its control.

## Which work changes

One verifier window can send one position to one expert and several to another, even in a single conversation. Here a group means all the positions assigned to one expert in the launch. The fast path requires exactly one entry in that group. A final entry left over from a larger group takes the regular path.

The trial applies to the regular 256-thread Q4_K down kernel on gfx906 with all three optional template switches off, a 512-element input, 288 weight bytes per row and a full 64-row block. The eight groups of 32 lanes process two rows apiece in each of four passes. Each lane handles one item. The 2,048-row projection has 32 full blocks per active expert.

- The first 48 threads copy 12 bytes each, covering the 576-byte Q8_1 input. All threads meet at one barrier. The block returns after its four passes. No later group reuses this shared storage.
- The compiler keeps the activation words and their quantized sums across passes. The packed dot instructions for the four waves fall from 192 to 144. The weight dots keep their accumulation order.
- Each lane reads the 16-byte Q4_K header in one instruction, then selects the proper scale and minimum fields. The [278 reduction](qwen4-fold278.md) and its two writers per wave stay in place. The destination index is uniform across the wave.

## Counts for one full block

The [verifier](../tools/qwen4_slots291.py) follows conditional branches and signed jump targets in the two pinned code objects. It sums the instructions issued by all four waves, including partial copy waves, waits, no-ops, both row writes and exit. It assumes valid nonempty groups, one chunk and full rows. Each instruction counts once regardless of active lanes, latency or overlap.

| Positions at this expert | Instructions | Waits | Vector loads | Shared reads | Packed dots |
|---:|---:|---:|---:|---:|---:|
| 1 | 4,496 → 2,563 | 111 → 85 | 211 → 97 | 48 → 12 | 192 → 144 |
| 2 | 5,787 → 5,867 | 225 → 221 | 229 → 229 | 96 → 96 | 384 → 384 |
| 3 | 7,313 → 7,393 | 307 → 303 | 247 → 247 | 144 → 144 | 576 → 576 |
| 4 | 8,727 → 8,807 | 389 → 385 | 265 → 265 | 192 → 192 | 768 → 768 |

**Memory tradeoff.** For one position the control requests two 4-byte weight words, three 2-byte scale fields and a 4-byte factor per lane and output. The trial requests the same two words plus the whole header. The sum of requested weight bytes across lanes rises from 36,864 to 49,152, while the distinct weight footprint remains 64 × 288 = 18,432 bytes. Neighboring lanes request overlapping fields. Only a hardware counter can establish actual memory traffic.

**Code size.** The extra branch increases the whole kernel from 14,852 to 16,276 bytes and from 2,527 to 2,778 instruction sites. Both builds use 61 vector and 68 scalar registers, zero spills and the same launch descriptor. Dynamic shared memory stays at 2,304 bytes. The Linux host, constant tables, launch metadata and 886 other kernels matched after accounting for 139 relative references in 43 kernels. The disabled HIP object matched the control byte for byte.

## How often could this apply?

The [Radeon Pro VII profile](report-qwen4-gfx906.md#where-the-time-goes-internal-profiler) reported mean distinct expert counts at each verifier width. It did not record the full group histogram. The [scenarios](data/qwen4-slots291-groups.csv) take those rounded means as inputs and assume that all eight selections per position reach this kernel once, grouped by expert. The bounds apply to **active Q4_K down blocks only**. They exclude empty launches, other kernels, CPU experts, routing changes and concurrency.

| Window positions | Routed entries | Distinct experts per layer | Possible mean groups with one position | Fewer modeled instructions |
|---:|---:|---:|---:|---:|
| 1 | 8 | 8.0 | 8.0 | 43.0% |
| 2 | 16 | 12.7 | 9.4 | 29.2% |
| 3 | 24 | 17.0 | 10.0–13.5 | 22.0–29.9% |
| 4 | 32 | 20.1 | 8.2–16.1 | 14.1–28.8% |
| 4 | 32 | 20.6 | 9.2–16.8 | 15.7–29.6% |

For example, 20.1 groups with at least two entries each would need 40.2 selections. With only 32 available, at least 8.2 groups on average have one position. The [calculation](../tools/qwen4_slots291.py) varies the mean counts of groups of each size subject to the total groups and entries. It checks every extreme mix with at most two nonzero sizes. The [tests](../tools/qwen4_slots291_test.py) check integer histograms against those bounds. A single-position block saves 1,933 instructions and each other block costs 80. The instruction count breaks even at 80 / 2,013, about 4% single-position groups. These bounds give no estimate of tok/s.

## Reproduce and roll back

Use the [pinned Strata checkout and offline LLVM inputs](qwen4-fold257.md#reproduce-and-reverse). The checker applies 278 first in a temporary directory, verifies both reversals and optionally compiles three complete HIP objects.

```sh
set -e
python3 -B tools/qwen4_slots291_test.py
python3 -B tools/qwen4_slots291.py --strata "$strata" --sanitize
python3 -B tools/qwen4_slots291.py --strata "$strata" --inputs "$inputs" --clang "$clangxx"
```

The CPU replay compares 2,473,984 header and weight selections, 2,310,144 partial values and 72,192 outputs. It checks 563,052 untouched slots, 1,128 copies and 14,232 fallback decisions. AddressSanitizer and UndefinedBehaviorSanitizer passed. Deliberately changing a selector, copy length, group bound, row bound, Q8 block, reduction step or destination failed the corresponding check. These tests emulate the wave and shared-memory phases. They cannot detect real GPU synchronization or floating-point code generation differences.

After migration, first qualify 278 against the original. In a separate build keep `STRATA_TEST_FOLD278=1` in both arms. Apply [291](../tools/qwen4-slots291.patch) after 278, leave 277 and 285 out, and bracket `STRATA_TEST_SLOTS291=1` with two runs at `0`. Verify dispatch, output bits, partial tiles and actual group sizes. Test widths one through four on fixed routes before full tasks. Score exact edits, tests and tool calls first, then compare decode, time to first token, wall time, GPU Wh and joules per correct task. Report simultaneous clients separately. Switch back to the control executable or reverse 291 before 278. The packaged series is unchanged.
