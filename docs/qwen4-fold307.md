# Qwen4-35B-A3B · Fewer waits for IQ2_XXS gate and up projections

**31 December 2026 · Offline experiment 307 · gfx906.** The [compact sign table](qwen4-sign305.md) alone added wait instructions for one and four positions. Changing how lanes sum the partial results brings both cases below the original counts. Together the changes reduce the number of wave instructions by **18.8–23.9%** per full block. Device timing and energy are unknown.

![Wave and wait instructions in the original build, with each change separately and with both changes](img/qwen4-fold307.svg)

[Block counts](data/qwen4-fold307-work.csv) · [Compiled kernels](data/qwen4-fold307.csv) · [Reduction patch](../tools/qwen4-fold307.patch) · [Verifier](../tools/qwen4_fold307.py) · [Combined CPU test](../tools/qwen4_fold307.cpp)

## How the two changes interact

The [historical kernel trace](report-phase2-gfx906.md) identified IQ2_XXS among the gate and up weights of the [GSQ-RCO IQ2_S model](report-phase13-gfx906.md). That trace serialized an earlier graph. The share of task time spent in the current kernel needs a fresh measurement.

The first change packs magnitudes and signs into a smaller shared table. The second applies the [single-writer reduction](qwen4-fold257.md#what-changes) to type 16. The first lane of each 32-lane group needs the sum. A fixed swap and four data parallel primitive (DPP) steps preserve the addition order at those two writers in a wave of 64. The final quantizer still needs a result in every lane and keeps its original shuffles.

A block has four waves. It computes 32 pairs of outputs with 2,048 inputs per row. One expert can receive several positions within one conversation. The table counts instructions along the compiled branches for a full block with nonzero maxima. The CSV also covers all-zero maxima.

| Positions | Original | Sign table | Reduction | Both | Both vs original | Waits, original to both |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 9,287 | 7,791 | 8,759 | 7,263 | −21.8% | 380 to 348 |
| 2 | 11,742 | 9,926 | 10,750 | 8,934 | −23.9% | 905 to 361 |
| 3 | 14,029 | 12,117 | 12,797 | 10,901 | −22.3% | 1,169 to 417 |
| 4 | 16,068 | 14,556 | 14,564 | 13,052 | −18.8% | 1,422 to 942 |

At one position, the reduction alone issues **220** waits, versus **348** with both changes. It also executes **1,496** more instructions. The sign table doubles the number of shared grid read instructions while each read fetches half as many words. The four builds request the same weight bytes. With both changes, the one-position path includes 64 extra no-ops. Compare both builds on hardware because wait durations, bank conflicts and instruction scheduling can change their ranking.

The combined kernel uses 2,560 fixed bytes of shared memory plus 9,216 dynamic bytes. The control uses 3,072 plus 9,216. Both use 82 vector registers per lane, with three barriers and zero spills. The reduction leaves the separate 2,560-input path alone. The table change covers both input widths.

## Checks and rollback

The [synthetic launch test](qwen4-probe309.md) prepares all four variants together. It checks both the 64-item and the alternate 80-item reader on the same weights across builds for each width.

Use the [pinned Strata checkout and offline LLVM toolchain](qwen4-fold257.md#reproduce-and-reverse). The verifier restores series 0067 in a temporary directory, tests the reduction patch alone and after the [table patch](../tools/qwen4-sign305.patch), and checks exact reversal.

```sh
python3 -B tools/qwen4_fold307.py
python3 -B tools/qwen4_fold307.py --strata "$strata"
python3 -B tools/qwen4_fold307.py --strata "$strata" --inputs "$inputs" --clang "$clangxx" --sanitize
```

The CPU replay compares 81,920 FP32 outputs before activation per variant across 128 inputs, four group sizes and both halves of each wave. All matched bit for bit. Using the first position for every entry or the first row for both outputs fails the test. The separate reader and wave tests cover 2,031,616 partial dot products and 1,269,760 live intermediate sums. These tests emulate lane operations on the CPU. Output quantization, end-to-end quality and speed still need device tests.

The full build checks five Linux HIP objects. With both switches off, the patched object matches the original byte for byte. The verifier compares the host code, 11 constant tables and all 886 other kernels in each enabled build. Only the selected type-16 kernel can change, apart from address adjustments to reach the same tables.

For a hardware comparison apply `qwen4-sign305.patch` and then `qwen4-fold307.patch` above 0067. The earlier type-23 patch is a separate trial. Compile `iq_kernels.cu` with the requested pair of definitions. Both default to off.

| Build | `STRATA_TEST_SIGN305` | `STRATA_TEST_FOLD307` |
|---|---:|---:|
| Original | 0 | 0 |
| Sign table | 1 | 0 |
| Reduction | 0 | 1 |
| Both | 1 | 1 |

Confirm mode 8 and actual type-16 dispatch. With one fixed model and prompt set, alternate the original build with each variant. First compare quantized outputs, accepted tokens, final answers, tools and tests. Then record single-session decode, time to first token, task time, GPU Wh and joules per output token. Record concurrent sessions separately. Roll back by selecting the control executable or reversing 307 followed by 305 with `git apply -R` and rebuilding. The published engine series stays unchanged.
