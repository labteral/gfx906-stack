# Two output rows per reduction on the Qwen4 verifier

**Experiment 163 · 29 December 2026 · Offline.** The Qwen4-35B-A3B UD-IQ4_XS verifier computes logits for 248,320 vocabulary entries from 2,048 inputs. Its output matrix uses Q6_K. For short windows the existing 0012 reader normally gives each group of 16 lanes two rows. The [standalone patch](../tools/qwen4_pair163.patch) keeps those rows, the original weights and all dot products. The two halves of the group finish different rows, which halves the number of cross-lane instructions and FP32 additions in the compiled reduction.

![Exchange instructions, memory wait sites and register counts by number of verified positions](img/qwen4-pair163.svg)

## What changes

In 0012 each lane accumulates four partial sums per row and column. The reduction combines lanes at XOR distances 8, 4, 2 and 1 for **each** row. Only lane 0 writes the results. After the first exchange each half already has the inputs to finish a row.

For every partial sum, lanes 0–7 send their second row to lanes 8–15 and receive the first row in return. Both sides add the low half to the high half in the original order. Each half then finishes its own eight-lane reduction. Lanes 0 and 8 write consecutive rows with the original final grouping `(s0 + s2) + (s1 + s3)`. Every lane participates in all four exchanges, including a partial final group. The implementation uses register swizzles and adds no workgroup barrier, packing, global buffer or second copy of the head.

The [full HIP table](data/qwen4-pair163.csv) covers 48 original specializations and six additions. **At four columns**, the paired version uses 64 exchange instructions and 76 FP32 additions compared with 128 and 152. Both have 26 global loads and 64 signed dot products. Across all six widths the new kernels add 25,516 bytes of device code. None reports a spill, private scratch allocation or workgroup storage. All 2,152 original device text symbols keep their SHA-256 digests.

The current schedule reduces the number of vector memory and LGKM wait sites at every width relative to 0012. LGKM also covers scalar loads. A single wait can check both counters. Static counts cannot establish stall time, occupancy or throughput.

## Experiment 168 · Schedule the three-column loads and exchanges

The [first paired version](https://github.com/labteral/gfx906-stack/blob/8d6b4aaf28dd9b8c0d1e2c2316e533e6a03b4654/docs/data/qwen4-pair163.csv) used 108 vector registers at three columns. The original 0012 reader used 82. The updated patch reads six Q8_1 scales before decoding the two weight rows and loads the second activation vector first. Each exchange stage issues twelve independent swizzles and consumes the results in reverse component order. The order of additions within each component stays fixed. Compiler scheduling directives and a three-wave occupancy hint apply to this specialization. No device barrier is emitted.

| Three-column paired kernel | Vector registers | Scalar registers | Code bytes | Waits per loop pass | Waits outside loop | Four-pass waits | Of which `vmcnt(0)` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Initial | 108 | 30 | 4,112 | 7 | 41 | 69 | 4 |
| Early scale loads | 83 | 22 | 3,868 | 5 | 6 | 26 | 12 |

These are instruction counts from disassembly. Each half processes four of the eight 256-weight blocks in a 2,048-input row. The checker locates the backward branch and verifies each wait's position. For these two builds, every vector memory wait sits in the loop and every LGKM wait sits outside it. Over four passes and one reduction the total falls, while waits for the vector memory counter to reach zero triple. A wait can finish immediately or stall. Use the same fixed shapes to measure both cases on hardware.

## Experiment 170 · Schedule the other five widths

Each stage now issues four independent exchanges per column before consuming the results. At widths other than three the kernel reads both activation scales just before the two payloads, using the fixed 2,048-input stride. The dispatch guard checks this size. For widths two, four, five and six a 32-bit unsigned index suffices for all 1,986,560 weight blocks. The one-column kernel requests a minimum of four waves per execution unit. The three-column kernel keeps the earlier schedule and its exact bytes.

The [two schedules](data/qwen4-pair163-schedule.csv) below both use paired reductions. The left side of each arrow comes from [experiment 168](https://github.com/labteral/gfx906-stack/blob/a9985e6b4528aee7a694ea6e2f75c4c0040b6127/docs/data/qwen4-pair163.csv). The right side comes from the current revision. The earlier table above this one isolates the change at three columns from the original paired kernel.

| Columns | Vector registers | VM waits per pass | Waits outside the loop | Four-pass waits | Of which `vmcnt(0)` |
|---:|---:|---:|---:|---:|---:|
| 1 | 60 → 56 | 11 → 4 | 14 → 8 | 58 → 24 | 16 → 4 |
| 2 | 74 → 75 | 11 → 6 | 26 → 7 | 70 → 31 | 8 → 4 |
| 3 | 83 → 83 | 5 → 5 | 6 → 6 | 26 → 26 | 12 → 12 |
| 4 | 94 → 83 | 19 → 6 | 57 → 6 | 133 → 30 | 16 → 16 |
| 5 | 105 → 101 | 24 → 12 | 73 → 6 | 169 → 54 | 20 → 4 |
| 6 | 113 → 113 | 28 → 10 | 88 → 6 | 200 → 46 | 24 → 4 |

For four columns, 6 × 4 + 6 gives 30 waits on a complete group. All 16 instructions that require the vector memory counter to reach zero remain. At two columns, register use rises by one. Test both widths separately. The changes preserve the number of loaded values, dot products, reduction additions and swizzles within the paired kernels.

## Experiment 173 · Read packed records as bytes

The HIP `int4` type requires 16-byte alignment. Q6_K weights have a 210-byte stride and Q8_1 activations have a 36-byte stride with a four-byte header. Even when both arrays start on a 16-byte boundary, seven of every eight weight reads and three of every four activation reads here start between such boundaries. The [address table](data/qwen4-safe173.csv) counts the four fields separately for one through six columns. These are counts of source addresses, not measured transactions.

The standalone patch now copies 16 bytes into each local vector using `__builtin_memcpy`. This removes an alignment assumption in the source for both the original wide kernels and the paired kernels. The control and trial still take the same addresses as 0012. A flag change selects the reduction. To restore the original source expressions, reverse the patch and rebuild.

The [host check](../tools/qwen4_safe173.py) extracts the new expressions and the lane indices from the patched source. With the ROCm 7.2.4 vector type, it compares 135,168 copies against independent offsets and bytes over all legal base alignments. ASan and UBSan passed. Clang 23.1.8 also issued no sanitizer diagnostic for the original HIP expressions in the isolated probes. This test establishes an alignment hazard in the source, without evidence of a wrong result or a driver bug.

The complete HIP build preserved every one of the 2,158 device text symbols and all 54 Q6_K records from [experiment 170](https://github.com/labteral/gfx906-stack/commit/7f6a5534d0bd541ac386fdb448c8838bcab4b0b6). The wait counts and chart above still apply. No speed gain is attributed to the byte copies.

## Reproduce the checks

Use a local Git repository with [Strata v0.2.31](../engines/strata/UPSTREAM) and the [cached inputs](maya-q6.md) for LLVM and LLD 23.1.8. The [runner](../tools/qwen4_pair163.py) exports pinned sources and applies the public patches through 0067 in a temporary directory. It verifies the standalone change and its byte-exact reversal. The first command checks the published numbers against the [independent head build](data/qwen4-head.csv). The last command builds and compares both complete HIP translation units and verifier objects. Use `--csv` to print the full kernel records.

```sh
python3 -B tools/qwen4_pair163.py
python3 -B tools/qwen4_safe173.py --strata "$strata" --inputs "$inputs" --clang clang++ --csv \
    | cmp - docs/data/qwen4-safe173.csv
python3 -B tools/qwen4_pair163.py --strata "$strata" --clang clang++
python3 -B tools/qwen4_pair163.py --strata "$strata" --clang clang++ \
    --inputs "$inputs" --sanitize --probe
```

To check the three earlier versions, supply their standalone patches. The runner verifies the patch digests and rebuilds each with the same flags. Among the 2,158 device symbols it expects zero changed kernels relative to experiment 170, five relative to experiment 168 and six relative to the first paired build. It checks the loop branch, store count, wait placement and register usage in the disassembly and metadata.

```sh
prior=$(mktemp -d)
git show 8d6b4aaf28dd9b8c0d1e2c2316e533e6a03b4654:tools/qwen4_pair163.patch > "$prior/first.patch"
git show a9985e6b4528aee7a694ea6e2f75c4c0040b6127:tools/qwen4_pair163.patch > "$prior/early.patch"
git show 7f6a5534d0bd541ac386fdb448c8838bcab4b0b6:tools/qwen4_pair163.patch > "$prior/stride.patch"
python3 -B tools/qwen4_pair163.py --strata "$strata" --clang clang++ \
    --inputs "$inputs" --previous "$prior/stride.patch" "$prior/early.patch" "$prior/first.patch"
```

* The dispatch recorder found 64 eligible selections in 14,168 comparisons. It covers conflicting settings, unrelated callers, other shapes, packed readers and invalid inputs.
* [CPU emulation](../tools/qwen4_pair163.cpp) checked all 32 tail sizes and widths 1–6. All 42,735 finite FP32 results agreed bit for bit with the original reduction, the disabled path and an independent scalar decoder. CPU tests use alignment-safe loads, defined unsigned wraparound, ASan and UBSan.
* Isolated compilations check the disabled path and swizzle offsets. The chart uses the full HIP build because register counts can differ in isolation. Host checks verify verifier linkage names, kernel registrations and launch references. The [two upstream verifier warnings](qwen4-head.md#two-independent-verifier-diagnostics) remain common to these builds.

## Hardware comparison and rollback

Use a disposable tree after 0067. Test separately from the [high-bit sharing experiment](qwen4-head.md). Both patches replace the same dispatch site.

```sh
patch="$PWD/tools/qwen4_pair163.patch"
git -C "$tree" apply --check "$patch"
git -C "$tree" apply "$patch"
# Clean-build the gfx906 engine and keep the original executable.
# After testing in a disposable tree
git -C "$tree" apply --reverse --check "$patch"
git -C "$tree" apply --reverse "$patch"
```

For the original reader, unset `STRATA_GFX906_Q6K_PAIR163`. For the trial set it to exactly `1` before process startup and graph capture. Leave `STRATA_GFX906_Q6K_RR` unset in both. Only a resident, unsplit, native Q6_K verifier head of this shape can take the new route, for one through six columns with the wide wave path active. An explicit row override, registered packed copy, packed mode, bitplane head or earlier special route retains its original dispatch. Restart with the flag unset to roll back, or restore the original build.

Confirm actual kernel selection and compare device logits, generated tokens and tool outcomes before timing. Use the same prompts, model, clock policy and context in control, trial and control. Separate each width and report single-session decode, time to first token, whole-task time and joules per output token. Check concurrent traffic separately. No complete engine execution, hardware parity, latency, throughput or power result is available for this change.
