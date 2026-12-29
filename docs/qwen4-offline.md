# Qwen4 offline check for Strata narrow dense windows

The [full HIP build](qwen4-hip.md) confirms the Q4_K spill reduction. Its four-column VM wait count drops from 16 to 14. The isolated compiler probe below uses different vector declarations and its wait counts differ.

[Optional patch](../tools/qwen4_narrow_rows.patch) · [CPU runner](../tools/qwen4_offline.py) · [Wave emulator](../tools/qwen4_narrow_check.cpp) · [Aggregate results](data/qwen4-offline.csv)

At stack revision `4648c2a`, Strata patch 0066 computes a fourth dense column whenever the verify window has three rows. It reads the third activation column twice and drops the fourth result. The candidate removes that duplicate column from the dot products. It also handles a block barrier hazard in one Q5_K layout.

This is a standalone experiment outside the numbered series. The CPU check reconstructs only the three narrow kernel files from 0065 and 0066. Patch 0067 leaves them unchanged. No model, prompt, device runtime or service is required.

## Reproduce from the stack root

Use Python 3, Git and a C++17 compiler with `_Float16` on a little-endian CPU. Each run checks the original Git blob IDs, applies and reverses the candidate in a temporary directory, verifies byte-for-byte restoration, and compiles the CPU test there. The first two commands also compare the measured aggregates with the checked-in CSV.

```sh
python3 -B tools/qwen4_offline.py
python3 -B tools/qwen4_offline.py --sanitize
python3 -B tools/qwen4_offline.py --csv | cmp - docs/data/qwen4-offline.csv
```

The normal run used Apple Clang 15 on arm64. Its AddressSanitizer runtime aborted before main even for an empty program. The sanitized run passed with local Clang 23.1.8, AddressSanitizer and UndefinedBehaviorSanitizer. The runner prefers the installed Homebrew LLVM on Apple Silicon for `--sanitize`. Use `--cxx` to select another compiler.

## What changes

The exact process setting `STRATA_GFX906_NARROW_ROWS=1` enables the experiment in a build containing the patch. Leave it unset or use `0` before process startup to restore the original dispatch. The existing `STRATA_GFX906_NARROW_DENSE` and `STRATA_GFX906_NARROW_TYPES` gates still apply. The patch can also be reversed cleanly. The runner tests both directions without changing the stack.

- **Three columns.** The Q8_0, Q4_K, Q5_K and IQ4_XS paths load three activation columns and compute three dot products per weight unit. Each lane first folds complete triples across groups of four or eight weight rows. Just before the column reduction, it appends a zero in a register. Keeping a four-slot output stride preserves the original lane owners, XOR partners and addition order for columns 0 through 2. The spare slot never reaches shared memory or output. The launch count and weight layout stay the same.
- **Q5_K tail.** With 4096 inputs, two wavefronts cooperate on a weight row (`WK=2`). Two such teams share a block. For two to four columns, 0066 allows eight rows per pass (`PR=8`) when the output count is divisible by 8 but not 16. The last pass then has only one team reaching both block barriers. For exactly those shapes the candidate uses four rows per pass with one row in flight, giving both teams equal iteration counts. This changes the grid from 60 to 120 blocks in the same launch.

For a synthetic 4096 × 1032 Q5_K matrix, block 4 visits the two barriers **4, 4, 2, 2** times across its four wavefronts in total, versus **4, 4, 4, 4** with the candidate. The CPU probe counts calls without waiting. This demonstrates divergent participation at source level. No device hang was observed or tested. The common 2048 and 8192 output sizes avoid this edge case.

**Four columns.** An independent setting, `STRATA_GFX906_NARROW_DEPTH=1`, changes only Q4_K at 4096 inputs and four columns. It keeps two weight rows in flight per wave instead of four. Unsetting both flags and restarting restores the original launch layouts. Both flags default off.

## CPU results

The enabled run compared **253,304 finite float outputs in 50 synthetic cases, with zero bit mismatches**. Every output had exactly one writer. Of these, 47 cases used equal shapes. The three tail cases used the first 1032 rows of a safe 1040-row baseline with identical weights for those rows. An independent signed integer Q8_0 reference checked 11,544 of the outputs. Eight additional default-off cases checked 24,576 outputs and unchanged operation counts.

For the **23 equal-shape cases with three columns**, filter the CSV by `T == 3` and `n_out == control_n_out`. These sums weight each test case by its work and do not estimate the mix of requests.

| Source operations counted across lanes | 0066 | Candidate | Reduction |
|---|---:|---:|---:|
| Signed four-byte dot calls | 164,413,440 | 123,310,080 | 25% |
| Lane exchanges | 20,496,640 | 16,680,000 | 18.62% |
| Shared partial-sum writes | 113,728 | 85,296 | 25% |
| Weight unit loads | 4,892,160 | 4,892,160 | 0% |

A Q5_K 2048 × 8192 product at three columns used 17,268,736 vs 12,951,552 dot calls. A Q8_0 4096 × 2048 product used 8,388,608 vs 6,291,456. Both shapes appear in the Qwen4 microbenchmark in patch 0004. Counts include the activation sums of the K formats. Each weight unit is one call to the format loader and can involve multiple reads.

The dispatcher check covers 989,216 combinations of the four formats, both input widths, one to four columns and every multiple of eight from 1024 through 248320 outputs. The two-team schedule has an odd pass count in 46,368 original combinations and zero enabled combinations. This is a shape sweep. It gives no frequency estimate for a real model. The test also checks unsupported shapes and types, disabled routing, type filters and malformed flag values.

The four-column depth switch passed separate checks on 4096 inputs with 1024, 1032, 2048 and 4096 outputs. The emulator checked the same 32,800 FP32 values with the three-column switch both enabled and disabled. All bits and source operation counts matched the control. These extra runs are separate from the 50-case CSV.

## Device-only compiler probe

[Compiler runner](../tools/qwen4_isa.py) · [24 assembly summaries](data/qwen4-isa.csv)

![Vector register counts, static dot instructions and spills for the three-column dispatch](img/qwen4-narrow.svg)

Clang 23.1.8 lowered the actual fold, decoder and kernel bodies for `gfx906:sramecc+:xnack-` at `-O3` using [minimal substitute HIP declarations](../tools/maya_fetch_probe.hpp). The probe instantiates a single layout per translation unit and reads the generated AMDGPU metadata and assembly. It bypasses the host launch, device libraries, ROCm headers and runtime. All eight ordinary three-column layouts have 25% fewer static signed dot instructions. The compiler's occupancy estimate increased only for IQ4_XS with 2048 inputs, from two to three waves per SIMD.

| Separate four-column cases, 4096 inputs | Rows in flight | VGPRs | VGPR spills | Private bytes | VM wait sites |
|---|---:|---:|---:|---:|---:|
| Q4_K, 0066 | 4 | 128 | 2 | 12 | 12 |
| Q4_K, depth switch | 2 | 114 | 0 | 0 | 14 |
| Q5_K, even-pass alternative | 4 | 128 | 58 | 140 | 43 |
| Q5_K, even-pass candidate | 1 | 124 | 0 | 0 | 14 |

The two Q5_K rows compare ways to avoid divergent barriers at the tail. Both use four rows per pass. The original eight-row pass for ordinary widths remains in place. The two Q4_K rows use the same grid and math. Fewer prefetched rows can reduce overlap, and the extra wait sites make elapsed time an open question. The probe counts instructions in a compiled body, without loop trip counts, time, GPU counters or power readings.

```sh
python3 -B tools/qwen4_isa.py --clang "$clang" > probe.csv
diff -u docs/data/qwen4-isa.csv probe.csv
```

Set `clang` to a Clang++ executable with the AMDGPU backend. Other versions may choose different instruction schedules and registers.

## Evidence and limits

The runner uses Strata's actual dispatcher, weight decoders, inner loop, fold and store expressions. It substitutes CPU launch recording, packed loads, signed dot operations, lane exchanges and checked storage. Six levels of dependent XOR exchange are resolved by replaying each wave from prior snapshots. Only the final replay contributes counts. Each iteration has separate simulated shared storage, with the second wave producing its partial sums first. This checks indexing and barrier counts under that execution order. It cannot validate device scheduling, alignment requirements, synchronization visibility, compiler lowering, register pressure or spills.

The reference is 0066, including its rounded activation sum. The [phase 13 correction](report-phase13-gfx906.md#correction-2026-12-25) about the formula and 0065 clamp still applies. These tests establish neither model quality nor parity with earlier formulas. The tests omit the full ROCm build, GPU execution, physical memory traffic and throughput.

[A separate alignment check](qwen4-alignment.md) found misaligned weight reads in two formats. The proposed byte-copy patch composes with the narrow dispatch patch in both orders. Check it independently before measuring different layouts.

## Next hardware measurement

First count eligible dense calls by actual window width and shape. An older [Qwen4 report](report-qwen4-gfx906.md) gives a mean width of 3.97 in one four-token setup. If four is the maximum, every three-row window adds one to the deficit from four, so that rounded mean would allow only about 3% three-row windows at most. The [phase 7 comparison](report-phase7-gfx906.md) also tested a three-token draft limit. Neither result gives the current width distribution.

Check the Q4_K depth switch independently with four columns and 4096 inputs. Confirm the production code object actually spills before profiling the change. For the other switch, prioritize forced three-row windows on Q5_K 2048 × 8192 and Q8_0 4096 × 2048, with four rows as a control. Compare the same build with the switch off and on, fixed inputs, warmed graphs and interleaved repetitions. Require matching output bits first. Then compare median kernel and window times, spills and the fraction of total work covered. Avoid the divergent control shape on a device. Keep the candidate off if three-row calls are rare or the whole-window measurement is neutral.
