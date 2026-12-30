# Copying Q8_1 rows into shared memory for Q4_K down projections

**Offline experiment 277 · Qwen4-35B-A3B UD-IQ4_XS · Radeon VII · 30 December 2026.** A block can copy four rows with three wave loads instead of nine. With one row it uses one wave load instead of three. The amount of data stays the same. These are counts derived from compiled code. GPU time, energy and model quality still need device tests.

![Wave reads, shared stores and instructions in the copy interval of a 256-thread block](img/qwen4-out277.svg)

[HIP patch](../tools/qwen4-out277.patch) · [Per-group counts](data/qwen4-out277-work.csv) · [Kernel resources](data/qwen4-out277.csv) · [Verifier](../tools/qwen4_out277.py) · [CPU replay](../tools/qwen4_rows275.cpp)

## Which work changes

In [Strata mode 8](qwen4-fold257.md), the down projection reads the intermediate activations of an expert. The rows are contiguous, so the block copies up to four at once. There is no token index read in this loop. Each row has 16 Q8_1 blocks of 36 bytes each. A lane can copy 12 bytes without crossing a block boundary. This trial applies only to the 256-thread Q4_K down kernel with the three optional template switches off. It leaves the [gate and up copy](qwen4-rows275.md), dot products, reduction order, outputs and both barriers unchanged.

| Rows for the expert | Payload | Wave loads and vector waits, each | Shared writes | Instructions between barriers |
|---:|---:|---:|---:|---:|
| 1 | 576 B | 3 to 1 | 3 to 2 | 108 to 77 |
| 2 | 1,152 B | 5 to 2 | 5 to 4 | 135 to 94 |
| 3 | 1,728 B | 7 to 3 | 7 to 6 | 157 to 111 |
| 4 | 2,304 B | 9 to 3 | 9 to 6 | 179 to 111 |

The table counts instructions issued by four waves of 64 lanes. Each wave executes 15 instructions even if it skips the copy. A wave with work executes five more to enter the loop, then 11 instructions per scalar copy iteration or 12 per packed iteration. The verifier checks the two branch destinations in the compiled code. The same 111 instructions serve three and four rows because the third wave uses 16 or 64 active lanes respectively. A partial wave still issues a load and a wait. The device may split `global_load_dwordx3` into several transactions. The new shared write pattern can also affect latency.

Rows belong to one expert in one block. Four rows can arise within one verification window of one client. They do not measure throughput for four simultaneous clients.

## What was checked

* The full HIP object contains 887 kernels. The other 886 code bodies, all descriptors, 11 constant tables and the Linux host code match. The disabled object is byte-identical to the original. The compiler still reports occupancy warnings in a separate `expdec_gu_kernel` in the original build.
* The complete down kernel has 2,726 versus 2,724 static instructions and 216 wait sites in each version. The packed version grows by four code bytes. Both use 61 vector and 68 scalar registers, with no spills. These static totals count each loop once.
* The CPU harness extracted both copies from the pinned source. It compared 2,713,986 words across 960 chunks, checked 699,057 packed copies, varied thread order and exercised five fallback configurations. Short copies, stale source indices and duplicate writers failed independently. Both this harness and the gate/up regression passed AddressSanitizer and UndefinedBehaviorSanitizer.

## Reproduce and roll back

Use Strata commit `53f58154dc32c889d34be7ccd2a0985fc4fa97c7`. The checker reconstructs the tree through patch 0067, verifies the inverse and optionally builds three objects with [nine pinned inputs](../tools/maya_hip_build.py) and Clang/LLD 23.1.8.

```sh
set -e
python3 -B tools/qwen4_out277.py
python3 -B tools/qwen4_out277.py --strata "$strata"
python3 -B tools/qwen4_out277.py --strata "$strata" --sanitize
python3 -B tools/qwen4_out277.py --strata "$strata" --inputs "$inputs" --clang "$clangxx"
```

After migration, hold the gate/up implementation and routing fixed. Compare the control and `STRATA_TEST_OUT277=1` on identical grouped inputs, including partial final chunks. Check FP32 outputs bitwise, then record first-token latency, decode, tool and task correctness, wall time and energy per correct task with one client. Keep concurrent results separate. Remove the define and reverse the standalone patch to restore the control. The packaged binary is unchanged.
