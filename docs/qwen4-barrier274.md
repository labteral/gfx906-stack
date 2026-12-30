# Qwen4-35B-A3B · One fewer barrier in the IQ4_XS experts

**Offline experiment 274 · 30 December 2026.** The first candidate drops one block barrier per group of up to four positions. It keeps every per-wave wait in place. The second candidate also removes that barrier, but lets the compiler move a wait inside the loop. Neither has a Radeon timing or quality result.

![Two versions of the gate and up kernel use two barriers instead of three. Moving a wait inside the entry loop adds up to three waits per wave.](img/qwen4-barrier274.svg)

[HIP patch](../tools/qwen4-barrier274.patch) · [Compiled kernels](data/qwen4-barrier274.csv) · [Lifetime and binary checks](../tools/qwen4_barrier274.py)

## What changes in one session

The [packed activation trial](qwen4-rows275.md) changes the copy itself while retaining the original barriers. Its counts use the same row and workgroup.

In Strata mode 8 the [UD-IQ4_XS model](qwen4-fold257.md) groups the positions routed to each expert. The gate and up projections share the same 2,048 input values. A block of 256 threads computes 32 output pairs for each live position. Four 64-lane waves cooperate in that block. The entries count positions within an expert group, independently of client concurrency.

| Active positions for an expert | Chunks | Original block barriers | Trial block barriers | Extra waits per wave with the wait fixed | Extra waits per wave with the wait moved |
|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 3 | 2 | 0 | 0 |
| 2 | 1 | 3 | 2 | 0 | 1 |
| 3 | 1 | 3 | 2 | 0 | 2 |
| 4 | 1 | 3 | 2 | 0 | 3 |
| 5 | 2 | 6 | 4 | 0 | 3 |
| 8 | 2 | 6 | 4 | 0 | 6 |

The counts follow from the compiled control flow for this width. All waves enter the copy loop. For *n* positive entries and *c* chunks, the original executes three barriers per chunk, both candidates execute two and the second candidate adds *n − c* wave waits. A wait can finish immediately. The first barrier may cost very little on the first chunk, especially when all waves arrive together.

## Why the block can proceed

* The copy writes up to 9,216 bytes of activation data to dynamic shared memory. The first retained barrier makes the copy visible to the dot products.
* The dot products read the activations and write 1,024 bytes at most to a separate, fixed result array. The second retained barrier completes these reads and publishes the results for quantization.
* A fast wave may now start copying the next chunk while another still reads the previous results. The two arrays are disjoint. The next copy barrier prevents anyone from overwriting those results too early. The selected format does not stage a lookup table before the first copy.

The [CPU checker](../tools/qwen4_barrier274.py) tracks every shared word between barriers. It treats all copied words as live across waves and models both result layouts for group sizes 0 through 17. These are 72 schedules across the original and modified barriers. Removing either retained barrier or overlapping the arrays fails for each layout. This checks access ordering under the stated model. Device memory behavior and generated answers still need testing.

The Q4_K down projection reuses its activation buffer without a barrier after its last read. A separate prototype skipped only the first fill barrier. It added a branch, raised scalar registers from 68 to 70 and increased compiled wait sites from 216 to 217. The published patch leaves down unchanged.

## Binary checks

The comparison uses Strata through 0067, Clang and LLD 23.1.8, and the [pinned build inputs](../tools/maya_hip_build.py). All builds retain 79 vector registers, 60 scalar registers, 480 packed dot sites and zero spills. The switch at zero reproduces the original object. Both enabled variants preserve the Linux host, the other 886 kernels, all 11 constant tables and all launch descriptors.

* `STRATA_TEST_BARRIER274=1` retains `s_waitcnt vmcnt(0) lgkmcnt(0)` before the copy. Resolving branch displacements leaves all 4,293 remaining instructions identical.
* `STRATA_TEST_BARRIER274=2` lets LLVM place `s_waitcnt lgkmcnt(0)` inside the entry loop and widen the wait at the copy barrier. There are still 367 static wait sites in each version. The loop explains the additional executions above.

## Reproduce, measure and undo

Use a Strata Git checkout containing `53f58154dc32c889d34be7ccd2a0985fc4fa97c7`. The last command builds the original, disabled and both enabled objects in a temporary directory. It only needs the nine cached inputs and the compiler toolchain.

```sh
python3 -B tools/qwen4_barrier274.py
python3 -B tools/qwen4_barrier274.py --strata "$strata"
python3 -B tools/qwen4_barrier274.py --strata "$strata" --inputs "$inputs" --clang "$clangxx"
```

For the first device comparison, use mode 8 and verify the actual kernel dispatch. Compare the original with flag 1 before testing flag 2 or the independent [reduction change](qwen4-fold257.md). Repeat fixed routes with full chunks, tails and several chunks. Compare quantized outputs byte for byte before running the live prompts. Alternate the two builds with profiling disabled and record throughput, first token, task time, task checks and energy per correct task. Report any concurrent test separately. Omit the define and reverse the standalone patch to return to the original build. The packaged series is unchanged.
