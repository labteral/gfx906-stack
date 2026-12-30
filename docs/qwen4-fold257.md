# Qwen4-35B-A3B · Fewer waits in the IQ4_XS expert reduction

**30 December · Offline experiment.** In Strata's mode 8 gate and up kernel, LLVM combines 60 data transfers between lanes with floating-point additions. The patch changes one of the 887 kernels in the expert translation unit. The packaged series and Radeon performance figures stay unchanged.

![The compiled gate and up kernel retains 190 lane transfers and combines 60 with additions. Wait instructions fall from 367 to 288.](img/qwen4-fold257.svg)

[Experiment 299](qwen4-iq299.md) compares two IQ4_XS weight readers on top of this reduction. [Experiment 278](qwen4-fold278.md) tests the same reduction order on the Q4_K down projection in an independent build.

[Instruction counts and hashes](data/qwen4-fold257.csv) · [Standalone patch](../tools/qwen4-fold257.patch) · [Build and verification](../tools/qwen4_fold257.py) · [CPU replay](../tools/qwen4_fold257.cpp)

## Which work reaches this kernel

The [separate synchronization experiment](qwen4-barrier274.md) keeps the original lane reductions and removes one block barrier per chunk. Test the changes independently first.

The [UD-IQ4_XS model](qwen4-q6.md#which-head-and-which-kernel) uses IQ4_XS for the routed gate and up projections. Its Q4_K down projection and Q6_K vocabulary matrix use different kernels. The [gfx906 defaults](../engines/strata/patches/) select expert mode 8 via the 9.0 table when enabled. The fallback in `iq_kernels.cu` alone would select mode 7. Check the actual dispatch on each build.

For a 2,048-element row, eight 256-element blocks give 64 work items. Each group of 32 lanes processes two items per lane. Two such groups share each hardware wave. The kernel handles one to four entries for an expert at a time and reuses decoded weights across entries. Several entries can come from verifying proposals within **one conversation**. They give no concurrency result. The change applies to the regular 32-lane path of `native_gu_fused_kernel<23,256,false,false,false>`, including other compatible widths. The 80-item path, other formats, alternate layouts and quantization after SwiGLU retain the original arithmetic.

The earlier [Radeon Pro VII profile](report-qwen4-gfx906.md#where-the-time-goes-internal-profiler) spent 4.24 of 23.6 profiled GPU ms on all resident experts in a four-position window. This includes down projections. A hypothetical 10% time saving across that entire stage would save 0.424 ms, or 1.8% of that window. This trial covers only part of the stage. Its effect on the Radeon VII is unknown.

## What changes

The original reduction adds the partner at XOR distances 16, 8, 4, 2 and 1. Only the first lane of each group writes the result. The trial interleaves both rows and every active entry at each step. The five steps keep the same addition tree for each value that reaches a store.

| Distance | How the trial selects a partner | Lanes still needed in each group |
|---:|---|---|
| 16 | Fixed swap between the two 16-lane rows | 0–15 |
| 8 | Rotate each 16-lane row by eight | 0–7 |
| 4 | Shift left by four, supplying lanes 0–3 from 4–7 | 0–3 |
| 2 | Swap pairs within a group of four | 0–1 |
| 1 | Swap neighbors | 0 |

The four-place shift differs from XOR in discarded lanes. Keep the helper local to reductions with a single writer. The final quantizer needs results in every lane and retains its own shuffle sequence. See AMD's [Vega 7 nm DPP control table](https://docs.amd.com/api/khub/documents/QCer_iui4EP~tr~Xlf4VGA/content#page=276) and [DS swizzle specification](https://docs.amd.com/api/khub/documents/QCer_iui4EP~tr~Xlf4VGA/content#page=205).

| Whole kernel, static counts | Original | Trial |
|---|---:|---:|
| Instructions | 4,294 | 4,060 |
| Wait instructions | 367 | 288 |
| Indexed lane exchanges | 190 | 90 |
| Fixed lane exchanges | 0 | 20 |
| DPP additions / moves | 0 / 0 | 60 / 20 |
| No-ops | 13 | 17 |
| LDS read / write instructions | 151 / 18 | 151 / 21 |
| Vector loads / packed dot products | 74 / 480 | 74 / 480 |
| Vector / scalar registers | 79 / 60 | 79 / 60 |
| Spills / private bytes | 0 / 0 | 0 / 0 |

Each column covers mutually exclusive entry counts and different row widths. A wait instruction can complete immediately. The extra stores and no-ops also need device timing. The counts do not estimate stalls or tokens per second. A separate attempt to pack the header reads across all widths increased register use from 79 to 123 in an isolated build. This patch leaves the weight reads alone.

## Reproduce and reverse

Use a local Strata Git checkout containing `53f58154dc32c889d34be7ccd2a0985fc4fa97c7`. The script reconstructs the relevant files through 0067 in a temporary directory. The last command requires the [nine cached inputs](../tools/maya_hip_build.py), Clang and LLD 23.1.8, with LLVM tools beside the compiler and `ld.lld` on `PATH`.

```sh
python3 -B tools/qwen4_fold257.py --strata "$strata"
python3 -B tools/qwen4_fold257.py --strata "$strata" --sanitize
python3 -B tools/qwen4_fold257.py --strata "$strata" --inputs "$inputs" --clang "$clangxx"
```

- A CPU simulator runs the original helper and the new functions on two independent groups of 32 lanes. It checks every source position, signed zeros and randomized finite values at all four entry counts. All 1,269,760 live intermediate results and 40,960 final values matched bitwise, including in the [Linux CPU replay](https://github.com/labteral/gfx906-stack/actions/runs/52735194961). Changing the four-place shift to three fails the check. AddressSanitizer and UndefinedBehaviorSanitizer passed.
- With the switch at zero, the entire HIP object matches the original byte for byte. With it at one, the Linux host code, 11 constant tables, kernel metadata and launch resources agree. Among 886 other kernels, 153 moved references to the same tables. The checker resolves each of the 504 changed PC-relative offsets before comparing the code.

For a device trial, apply `tools/qwen4-fold257.patch` in an isolated copy after 0067. Compile only `iq_kernels.cu` with `-DSTRATA_TEST_FOLD257=1` in the trial. Keep `STRATA_EXP_MODE=8` in both processes. Check launches, tensor types and entry counts before timing. Use the same model, residency, fixed prompts, context, proposal width and sampling settings. Alternate fresh control, trial and control processes. Compare window hashes, complete answers, tool calls and coding tests before comparing decode rate, first-token latency, task time, GPU Wh and joules per output token. Record single-session and concurrent runs separately. Count a run without the target kernel as unexposed.

To revert, use the control build or remove the definition and rebuild. Reverse the standalone patch with `git apply -R` to restore the source.
