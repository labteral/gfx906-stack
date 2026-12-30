# A single pass over the hidden projection in Qwen4 MTP

**Experiment 210 · Qwen4-35B-A3B · Q4 Lite · Radeon VII · 29 December 2026.** This [optional patch](../tools/qwen4-fc210.patch) targets one part of producing the next draft in a single session. It removes one logical read of a 4.25 MiB weight matrix and two GPU launches for an eligible four-row round. The existing 16-column kernel takes twice the vector registers of the eight-column version. Hardware timing, task quality and energy remain unmeasured.

## Which rows qualify?

For the distinct case of three active rows, see the [mixed reduction test](qwen4-mixed216.md). The last four columns use the narrow kernel in that graph.

The [server example](../serve/mkcfg.py) requests `--spec 4`. Three different limits matter here.

* The pinned [Strata generator](https://github.com/Niko1221/Strata/blob/53f58154dc32c889d34be7ccd2a0985fc4fa97c7/engine/src/program/generate.cpp) through patch 0067 can expand the window for suffix drafts. With the default suffix setting and no further overrides it saves four for MTP and reserves six. Other lookup settings can change this. The graph capacity is bounded by eight.
* The ordinary [draft call](https://github.com/Niko1221/Strata/blob/53f58154dc32c889d34be7ccd2a0985fc4fa97c7/engine/src/core/mtp.cpp) catches up through the accepted row. When three proposals were accepted, it captures or reuses a graph with `T = 3 + 1` rows. The patch admits a capacity of four through eight, at least three allowed drafts and exactly four active rows starting at zero. A shorter acceptance takes the existing path.
* Each row has four hidden streams of 2,048 elements. That gives 16 columns for the projection. The build must allow at least 16 columns. These are internal columns for one request.

The original loop quantizes and projects two sets of eight. Each call reads the same `fc_hidden.weight` in Q8_0. The trial uses the original Q8_1 quantizer, then selects the existing 64-lane Q8_0 kernel directly. The generic dispatcher would normally choose the wide kernel for 16 columns, changing the accumulation order. The selected wave kernel keeps the same two rows per wave, two waves per block, per-lane products and six-step reduction. The allocated scratch for eight columns of 4,096 elements holds all 16 columns of 2,048. Both paths use the same buffers.

## Offline evidence

| Per four-row projection | Original | Trial |
|---|---:|---:|
| Quantization and projection launches combined | 4 | 2 |
| Logical weight reads | 8,912,896 B | 4,456,448 B |
| Quantized input in use | 18,432 B | 36,864 B |
| Code per wave kernel | 3,652 B | 6,744 B |
| Vector registers per thread | 63 | 127 |
| Scalar registers per wave | 23 | 23 |
| Reported register spills | 0 | 0 |

[Resource table and ISA hashes](data/qwen4-fc210.csv) · [CPU harness](../tools/qwen4_fc210.cpp) · [Reproduction driver](../tools/qwen4_fc210.py)

The CPU harness runs the extracted quantizer, dispatch and wave code with simulated shuffles. The same 1,024 Q8_1 blocks and 32,768 FP32 outputs matched byte for byte at capacities four, six and eight. The test checks guard words, the original inputs and each weight slice. Nine build configurations and 21 fresh environments cover the gates. The synthetic calculation disables floating-point contraction on the host. GPU instruction scheduling, actual memory traffic, the fraction of eligible rounds and generated answers require device measurements.

The cross-build checks one host object and two HIP objects with LLVM and LLD 23.1.8, ROCm 7.2.4 and a 64-row build limit. It resolves the two new host references against their providers. The original, compiled-out and enabled builds have identical GPU images with 19 wide and 2,152 native entries. Compiling out the trial also restores all three original object files byte for byte. This check stops before linking an engine.

## Sharing activations in the same projection

**Experiment 212.** A second [optional patch](../tools/qwen4-wave212.patch) keeps the 16-column input and processes either two or eight columns at a time within a wave. Each lane keeps the weights for two output rows. It loads the activation scale and eight signed bytes once per column for both rows. The two-column version pairs columns eight apart. The eight-column version handles consecutive columns. In either case the order of the four weight blocks per lane, the two signed dot operations, scale product and 64-lane reduction for each output stay fixed.

![Logical weight bytes and compiled kernel resources for one four-row round](img/qwen4-wave212.svg)

| Per projection kernel | Original | 210 | 212 pairs | 212 groups of eight |
|---|---:|---:|---:|---:|
| Output columns | 8 | 16 | 16 | 16 |
| Vector registers per thread | 63 | 127 | 62 | 82 |
| Scalar registers per wave | 23 | 23 | 17 | 17 |
| Vector memory wait instructions | 13 | 17 | 16 | 8 |
| Code bytes | 3,652 | 6,744 | 6,748 | 6,716 |

[Compiled resources and ISA hashes](data/qwen4-wave212.csv) · [Verification](../tools/qwen4_wave212.py)

Both additions have zero reported spills, private scratch and shared memory. The scheduling hints emit no workgroup barrier. Each has 64 signed dot instructions, 16 activation scale conversions, 32 mixed scale products, 32 FP32 multiply-accumulates and 192 cross-lane permutations in the binary, matching 210. The 2,152 existing native kernels keep their code and resource counts. Compiler wait instructions are static sites. Their counts cannot tell us how often the GPU stalls or how long it waits. The two-column schedule targets register pressure. The eight-column schedule trades more registers for fewer wait sites.

The CPU test replays the extracted kernels with simulated wave shuffles and compares every output bit with the two original eight-column projections. Each schedule matched the same 32,768 FP32 outputs and 1,024 Q8_1 blocks at capacities four, six and eight. The test removes compiler scheduling hints and the empty assembly constraint that keeps the activation scale in FP32. A device comparison is still essential.

## Reproduce and roll back

Use the [pinned Strata checkout and offline archives](qwen4-hip.md). The checker reads the commit, applies the public series through 0067 in a temporary directory, verifies the source blobs and checks reversal of all six files.

```sh
python3 -B tools/qwen4_fc210.py --strata "$strata"
python3 -B tools/qwen4_fc210.py --strata "$strata" --sanitize
python3 -B tools/qwen4_fc210.py --strata "$strata" --inputs "$inputs" --clang "$clang"
python3 -B tools/qwen4_wave212.py --strata "$strata" --sanitize
python3 -B tools/qwen4_wave212.py --strata "$strata" --inputs "$inputs" --clang "$clang"
```

Apply the patch after 0067 in a separate build. Define `STRATA_TEST_FC210=1` in **both C++ and HIP** units. In fresh processes run `STRATA_GFX906_FC210=0`, `1`, then `0` before graph capture. The decision stays with the graph. Use one gfx906 device with wave64 and an owned, unpacked 2,048 by 2,048 Q8_0 matrix. Coupled sampling, forced capture, batched MTP, tree or top-two mode, full catch-up, incompatible layouts and an eight-column path already using a different kernel keep the original loop. Test this separately from [the mapped input change](qwen4-mapped205.md).

For 212 only, apply the second patch on top of 210 and add `STRATA_TEST_FC212=1` to both languages. Keep `STRATA_GFX906_FC210=1` fixed while comparing `STRATA_GFX906_FC212=0` (the 210 kernel), `2` and `8`. Each choice needs a fresh process. Values other than the exact strings `2` and `8` keep 210. Setting `STRATA_GFX906_FC210=0` restores the original two launches of eight columns even when 212 was selected.

First check a trace for the actual four-row branch, two launches in place of four and fallback on other widths. Compare quantized inputs, projection bytes, logits, proposal IDs and acceptances at fixed prefixes. Reject any drift or missing evidence. Then use an untraced control, trial and return for fresh single-session tasks, with identical contexts and sampling. Record eligible rounds, sustained decode, first token, task time, correctness and energy per completed task. Keep concurrency results separate. Disable with `STRATA_GFX906_FC210=0` and restart, or restore the original build to remove both patches.
