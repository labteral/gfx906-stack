# Qwen4-35B-A3B · Combining transfers and sums in the Q4_K down projection

**Offline experiment 278 · UD-IQ4_XS · Radeon VII · 30 December 2026.** The compiler combines 60 lane transfers with FP32 additions. The whole kernel contains 2,527 instructions and 133 wait sites, down from 2,726 and 216. The counts cover multiple branches. Hardware timing, energy and quality are pending.

![The compiled Q4_K kernel uses 40 indexed and 20 fixed exchanges, 60 DPP additions and 20 DPP moves](img/qwen4-fold278.svg)

[HIP patch](../tools/qwen4-fold278.patch) · [Compiler table and digests](data/qwen4-fold278.csv) · [Binary checks](../tools/qwen4_fold278.py) · [CPU replay](../tools/qwen4_fold278.cpp)

## Which outputs need the sum

Strata's mode 8 processes the regular Q4_K down projection in pairs of rows. The kernel uses a 64-lane wave as two independent 32-lane reductions. Only lanes 0 and 32 write results. Each active position needs one sum for each valid row. This trial uses the [same five steps as the gate and up test](qwen4-fold257.md) in a standalone patch. The paired sums keep their original order at distances 16, 8, 4, 2 and 1. The four-place shift supplies the correct values to the surviving lanes. It is unsuitable for a reduction where every lane needs the result.

The patch selects only the 256-thread kernel with the three optional template switches off. It leaves the smaller subgroup paths, output scale, row bounds, activation copy and two block barriers intact. With a 512-element input, Q4_K gives 32 work items. The regular path handles this case when the optional 16-lane specialization is disabled.

| Whole kernel | Original | Trial |
|---|---:|---:|
| Indexed exchanges | 140 | 40 |
| Fixed exchanges | 0 | 20 |
| DPP additions / moves | 0 / 0 | 60 / 20 |
| Wait sites / no-ops | 216 / 16 | 133 / 20 |
| Vector load sites | 90 | 94 |
| Packed dot products | 200 | 200 |
| Vector / scalar registers | 61 / 68 | 61 / 68 |
| Shared reads / writes | 60 / 1 | 60 / 1 |
| Spills / private bytes | 0 / 0 | 0 / 0 |

**Why the four extra load sites matter.** The compiler emits four destination index reads twice. Each copy belongs to a different mask for the second output row. The verifier checks the row bound, the two complementary masks, the conditional jumps and the address operands. For the 2,048-row model, all 64-row blocks are full. Only one side executes for each pair of sites. With a different shape, a wave spanning a partial pair could execute both sides with different lanes. The extra code and no-ops still need timing.

## Checks

The full Linux HIP object keeps the host code, 11 constant tables and all descriptors. Only one of 887 kernels changes after resolving 139 PC-relative references in 43 other kernels. Disabling the switch reproduces the original object byte for byte. The independent [activation copy test](qwen4-out277.md) uses the same original kernel.

The CPU harness extracts both writers and the reduction helpers from source. It checks every contributing lane at each step, the destination permutation, the two 32-lane halves and the missing second row. It matched 1,269,760 partial sums and 61,440 FP32 outputs bitwise and checked 5,384,448 untouched slots. A wrong shift, an unconditional second write and a reused destination each failed. AddressSanitizer and UndefinedBehaviorSanitizer passed. These checks cover arithmetic and addressing on CPU. GPU execution and end-to-end output remain unverified.

## Sharing output addresses

**Offline follow-up 285.** Four passes write different rows for the same positions. With the [additional patch](../tools/qwen4-dest285.patch), the first one to four lanes of each 64-lane wave read the active destination indices once per chunk, before the row guard. Each computes a 64-bit pointer. Eight lane reads distribute the low and high halves of all four pointers, including placeholders for unused positions. The writer uses only the active pointers. This keeps both halves of a wave on the same destination when one row pair ends early.

![For one to four positions, projected index loads fall from 512 to 2,048 in the control to 128 each in the trial. Each trial adds 1,024 lane reads.](img/qwen4-dest285.svg)

For 2,048 rows there are 32 blocks of four waves each. The [work table](data/qwen4-dest285-work.csv) counts one index load per wave, position and pass in the control, allowing for the complementary masks above. The trial issues one masked load per wave for all positions together. These are calculated instruction counts. Cache traffic, memory latency and the relative cost of the new lane reads are unknown. A position is one entry in an expert group, independent of the number of clients.

| Whole kernel | Reduction only | With address reuse |
|---|---:|---:|
| Instruction sites | 2,527 | 2,398 |
| Vector load sites | 94 | 81 |
| Wait sites | 133 | 109 |
| Lane reads for addresses | 0 | 8 |
| Vector / scalar registers | 61 / 68 | 62 / 70 |
| Barriers / spills | 2 / 0 | 2 / 0 |

The [binary check](../tools/qwen4_dest285.py) verifies the masked load, its wait and the eight broadcasts. Across the [two full Linux builds](data/qwen4-dest285.csv), the host, constant tables and all launch descriptors match. Only the two target register counts change in metadata. The other 886 kernels match after resolving 139 references in 43 kernels. The disabled object matches the reduction control byte for byte.

The [CPU replay](../tools/qwen4_dest285.cpp) checks the addresses and writes after reduction. It covers row counts 1 through 130 and 2,048, displaced groups, both halves of every wave and all four position counts. It matched 3,375,104 pointers and 361,080 outputs and verified 1,376,272 untouched slots under address and undefined behavior sanitizers. The [Linux check](https://github.com/labteral/gfx906-stack/actions/runs/52800546654) reproduced those counts. The tests reject a read past the group, duplicate half-wave reads, a stale index, a damaged high word and a missing second row.

[Experiment 291](qwen4-slots291.md) compares a single-position path directly against 278. It tests full blocks with one activation row and counts the extra branch work for groups of two to four.

[Experiment 298](qwen4-batch298.md) extends 291 to all four group sizes. Its [window scenarios](qwen4-batch298.md#one-window-scenarios) show the separate comparisons with 291 and 278.

## Reproduce and roll back

Use Strata commit `53f58154dc32c889d34be7ccd2a0985fc4fa97c7`. The checker restores the tree through patch 0067, verifies the inverse and optionally uses [the nine cached inputs](../tools/maya_hip_build.py) with Clang and LLD 23.1.8.

```sh
set -e
python3 -B tools/qwen4_fold278.py
python3 -B tools/qwen4_fold278.py --strata "$strata"
python3 -B tools/qwen4_fold278.py --strata "$strata" --sanitize
python3 -B tools/qwen4_fold278.py --strata "$strata" --inputs "$inputs" --clang "$clangxx"
```

After migration, confirm dispatch, compare output bits for one to four positions with fixed routes, and alternate the control with `STRATA_TEST_FOLD278=1`. Keep other switches off. Verify tool use, exact edits and tasks before comparing decode, first-token latency, task time, GPU Wh and joules per correct task. Report one client separately from concurrent throughput. Remove the define and reverse the standalone patch to restore the control. No packaged binary changed.

For the second comparison, substitute `qwen4_dest285.py` in the four commands. This checker applies 278 first. If 278 qualifies on hardware, keep it enabled in both arms and alternate `STRATA_TEST_DEST285=0`, `1`, `0`. Time one position and four separately before varying group widths or adding clients. Reverse 285 first, then 278. Neither experiment changes the shipped patch series.
