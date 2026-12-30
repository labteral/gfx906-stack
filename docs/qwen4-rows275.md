# Qwen4-35B-A3B · Packing input reads in the IQ4_XS gate and up kernel

**Offline experiment 275 · 30 December 2026.** A 2,048-value input row fits in three 64-lane reads when each lane takes three words. The compiled original needs nine reads across four waves. Both versions copy the same 2,304 bytes. Device memory transactions, latency and energy remain unmeasured.

![For one row the four waves issue 3, 2, 2 and 2 loads in the original loop and 1, 1, 1 and 0 in the packed loop.](img/qwen4-rows275.svg)

[HIP patch](../tools/qwen4-rows275.patch) · [Full kernel counts](data/qwen4-rows275.csv) · [Compilation and replay](../tools/qwen4_rows275.py) · [CPU checks](../tools/qwen4_rows275.cpp)

The [separate down projection trial](qwen4-out277.md) processes contiguous 512-value rows. Its final wave can be partially occupied.

## Work per input position

In the [UD-IQ4_XS model](qwen4-fold257.md), Strata's mode 8 gate and up projections share activations stored as Q8_1. Each block contains 32 values in 36 bytes. Splitting those nine words into three groups of three lets a lane use a 12-byte copy with no padding, alignment assumption beyond the original word access, or read into the next block.

The row contains 64 Q8_1 blocks. In the original loop, 256 threads copy 576 words over three iterations. Only the first wave executes the third iteration. The trial copies 192 triples in one iteration. The last wave skips the inner loop and rejoins the others at the same block barrier. This code keeps all three original barriers and uses the original lane reductions.

| Issued instructions in the copy loops of one workgroup | Original | Packed |
|---|---:|---:|
| Token index reads | 4 | 3 |
| Activation reads | 9 × 4 bytes per lane | 3 × 12 bytes per lane |
| Vector memory waits inside the loops | 13 | 6 |
| Shared memory writes | 9 | 6 |
| Activation payload per position | 2,304 bytes | 2,304 bytes |

The table counts dynamic wave instructions derived from the compiled loops for one position. Multiply by the live positions for that expert in that block. The numbers describe a single session. They exclude the outer barriers, expert weights and downstream arithmetic. A wider instruction can cause several memory transactions, and the shared memory stores have a different stride.

## Verification

The full [compiler table](data/qwen4-rows275.csv) counts each instruction site once across all paths. The loop still has one activation load site. Its opcode changes to `global_load_dwordx3`. The triple uses a pair of shared memory writes. This explains why the binary contains one more shared write site while issuing fewer writes for the row above.

* Clang and LLD 23.1.8 reduce the kernel from 4,294 to 4,285 instructions. Scalar registers fall from 60 to 58, vector registers remain at 79, and neither build spills. Both have 480 packed dot sites.
* Only the IQ4_XS gate and up kernel with 256 threads and all three template switches off changes. The other 886 kernels match after resolving 504 changed PC-relative offsets in 153 kernels. Both objects have identical Linux host code, 11 constant tables and kernel descriptors. The disabled object matches the original byte for byte.
* The host test runs the extracted loops in forward, reverse and permuted thread order. It compares all 2,713,986 live words in 960 chunks with a separate row copy and checks unused space and both ends of the buffer. The instrumented version counts 699,057 packed copies. The five fallback cases use zero packed copies. The 16 synthetic widths include partial waves and values around the 256-thread boundary.
* Shortening a copy, using the previous source and creating duplicate writers all fail the test. AddressSanitizer and UndefinedBehaviorSanitizer passed. These checks cover staging. They cannot establish output quality on the device.

## Reproduce and roll back

Use a Strata checkout with commit `53f58154dc32c889d34be7ccd2a0985fc4fa97c7`. The tool reconstructs the source through patch 0067, verifies the patch and its inverse, and optionally builds the three objects with the [nine cached inputs](../tools/maya_hip_build.py).

```sh
python3 -B tools/qwen4_rows275.py
python3 -B tools/qwen4_rows275.py --strata "$strata"
python3 -B tools/qwen4_rows275.py --strata "$strata" --sanitize
python3 -B tools/qwen4_rows275.py --strata "$strata" --inputs "$inputs" --clang "$clangxx"
```

Keep the [barrier change](qwen4-barrier274.md) disabled. Compare the original with `STRATA_TEST_ROWS275=1` on fixed routes and verify the full Q8_1 output bytes for one to four positions and longer groups. Then alternate builds on the same live tasks, recording time to first token, generation speed, elapsed task time, tool correctness and energy per correct task. Separate concurrent requests from one session. Remove the define and reverse the standalone patch to undo the experiment. No packaged binary has changed.
