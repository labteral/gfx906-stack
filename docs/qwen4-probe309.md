# Qwen4-35B-A3B · Expert reuse in a single conversation

**31 December 2026 · Offline experiment 309 · gfx906.** A Q4_K change that saves **34.95%** of active wave instructions when all four positions use the same eight experts saves **0.16%** when all 32 selections differ. The IQ2_XXS and IQ4_XS changes save more instructions in the disjoint case. This gives us three distinct tests to run on the Radeon VII. **Device speed, energy and model quality remain unmeasured for these changes.**

![Projected wave instructions for three expert kernels with eight, fifteen and thirty-two active experts](img/qwen4-probe309.svg)

[All 90 configurations, digests and counts](data/qwen4-probe309.csv) · [Verifier](../tools/qwen4_probe.py) · [HIP launcher](../tools/qwen4_probe.cpp) · [CPU tests](../tools/qwen4_probe_test.py)

## What changes at fixed output size

The first four synthetic windows have one through four positions, all selecting the same eight experts. Two more windows also have four positions and 32 selections. The mixed one has six experts with a single position, four with two, two with three and three with four. The last has 32 different experts. Positions represent tokens within one sequence. There are no concurrent requests. The windows illustrate sensitivity to reuse and make no claim about how often these patterns occur.

| Four positions in one window | Shared | Mixed | Disjoint |
|---|---:|---:|---:|
| Experts with work | 8 | 15 | 32 |
| Active gate and up blocks out of 512 | 128 | 240 | 512 |
| Active down blocks out of 1,024 | 256 | 480 | 1,024 |
| Distinct IQ2_XXS gate and up weights, MiB | 4.125 | 7.734 | 16.500 |
| Distinct IQ4_XS gate and up weights, MiB | 8.500 | 15.938 | 34.000 |
| Distinct Q4_K down weights, MiB | 4.500 | 8.438 | 18.000 |
| [IQ2_XXS](qwen4-fold307.md) · both307 vs original | −18.77% | −21.61% | −21.79% |
| [IQ4_XS](qwen4-iq299.md) · iq299 vs fold257 | −7.50% | −10.07% | −12.23% |
| [Q4_K](qwen4-batch298.md) · batch298 vs slots291 | −34.95% | −29.62% | −0.16% |

The last three rows compare modeled **wave instructions** at embedding width 2,048 and feed-forward width 512. Each expert contributes 16 gate and up blocks or 32 down blocks. Multiply those by the [IQ2_XXS](data/qwen4-fold307-work.csv), [IQ4_XS](data/qwen4-iq299-work.csv) or [Q4_K](data/qwen4-batch298-work.csv) count for that expert's group size and sum across experts. Counts exclude blocks returning immediately. For comparability, gate estimates use the nonzero-maximum branch throughout. The synthetic inputs also exercise a zero maximum. The CSV leaves untraced paths empty. Distinct weight bytes count each selected weight once, independent of lane requests, cache misses and physical memory traffic.

This matters for the order of experiments. The down trial specializes groups of two through four, so the disjoint case tests whether it slows the common single-position path. The gate readers save work even when an expert sees one position. Measure each projection separately and keep the original control for each. Never change which experts the model selects to match the synthetic cases.

## What the checks cover

The original 0067 module supplies all three reference kernels. Each run compares one projection. The wide IQ2_XXS case deliberately changes only the input width to 2,560 to exercise a second reader in the same specialization. That case has 80 items per row instead of 64. It is a synthetic branch check, separate from the model geometry.

| Family | Input width | Output | Modules in comparison | Dynamic shared bytes per block |
|---|---:|---|---|---:|
| `qwen-iq2` | 2,048 | Q8_1 | base, sign305, fold307, both307 | 9,216 |
| `qwen-iq2-wide` | 2,560 | Q8_1 | Same four modules | 11,520 |
| `qwen-gate` | 2,048 | Q8_1 | base, fold257, read299, iq299 | 9,216 |
| `qwen-down` | 512 | FP32 | base, slots291, batch298 | 2,304 |

* The offline build checks the 13 fields of [the host layout](../tools/qwen4_layout.hpp) against the pinned Strata source. It checks all seven arguments, the 136-byte argument segment, the original code and register counts, whole-module digests and host imports from the pinned HIP runtime. It also checks that disabling both IQ2_XXS edits reproduces the original object.
* On a device, every build must reproduce all bytes of the reference on all six windows. A second reference run must agree. Each gate build writes 2,304 Q8_1 blocks across the six windows. Each first block has a single marker lane set by expert ID. Its exact scale and sum depend on token position. The last block of expert zero tests the zero-maximum branch. Separate sentinels detect missing halves of a header and unwritten quantized bytes.
* Each down build writes 294,912 floats across the six windows. A separate scalar implementation computes all of them from Q4_K nibbles, six-bit scales and minima. The weight scales are 2⁻⁸ and 2⁻⁹. Q8_1 uses 2⁻⁵ with integer activations between −7 and 7. The absolute numerator is at most 512 × 7 × (2 × 63 × 15 + 63) = 6,999,552, below the exact integer limit of binary32. The denominator is 16,384. This makes the independent equality check exact for these inputs.
* CPU tests use a stand-in for the HIP calls. A second, paired implementation checks the down calculation. The gate stand-in checks markers and uses placeholders for the other rows. Nineteen deliberately altered cases must fail for their intended reason before timing. These tests exercise the host checks without executing AMD instructions.

## Prepare and verify offline

Use the [pinned Strata source](qwen4-fold257.md#reproduce-and-reverse), [LLVM tools and Linux packages](maya-linux.md#reproduce). The command below builds the reference once together with the three IQ2_XXS alternatives. Reuse the `qwen-gate` and `qwen-down` directories from [module preparation](gfx906-occupancy300.md#prepare-without-a-gpu). Keep each directory separate and outside the source tree.

```sh
set -e
python3 -B tools/qwen4_probe_test.py
python3 -B tools/qwen4_probe.py --prepare --directory "$out/iq2" \
  --strata "$strata" --inputs "$inputs" --link-inputs "$link_inputs" --clang "$clangxx"
for family in qwen-iq2 qwen-iq2-wide
do
  python3 -B tools/qwen4_probe.py --verify "$family" --directory "$out/iq2"
done
for family in qwen-gate qwen-down
do
  python3 -B tools/qwen4_probe.py --verify "$family" \
    --directory "$out/$family" --base "$out/iq2/base.co"
done
```

## Device comparison after migration

Use an idle [Linux x86-64 test machine with the intended 60-CU Radeon VII and pinned HIP runtime](gfx906-occupancy300.md#device-check-after-migration). Set `device` to the visible HIP ordinal. Only `--check-output` and `--time` contact a device. Run one family at a time. For example, start with the IQ2_XXS pair of widths.

```sh
set -e
for family in qwen-iq2 qwen-iq2-wide
do
  python3 -B tools/qwen4_probe.py --check-output "$family" \
    --device "$device" --directory "$out/iq2"
done
```

For the other two families keep the `--base` and `--directory` arguments from verification and replace `--verify` with `--check-output`, adding `--device "$device"`. Stop on any discrepancy. For a passing family, `--time` repeats all checks before issuing any timed batch. It rotates and reverses the order, putting each build twice in every slot. A four-build test has 30 preflight launches and 192 batches of 16 launches. Three builds have 24 preflight launches and 108 batches. Check the final output of each batch. The Python wrapper emits the CSV only after a successful exit and a complete report.

Compare the same window and projection. The event intervals cover repeated warm inputs and can include host submission gaps. They exclude model loading, routing, graph replay, dispatch frequency and CPU offload. A candidate still needs matched single-session trials with output and tool checks, time to first token, task time, board energy and separate concurrency results. To revert, exit the process and keep the original engine. The probes install nothing and never load model weights.
