# Qwen4 expert selection with 32 or 64 lanes

**29 December 2026 · Qwen4-35B-A3B · Experimental, disabled by default.** Each position selects eight experts out of 256. The existing HIP selector can handle up to 512 experts. A [specialization](../tools/qwen4_select194.patch) keeps just eight probabilities per lane for 32 lanes or four per lane for 64. Every participating lane already has the winner after each reduction, so it can add that value to the running FP64 total in rank order. This removes eight later exchanges of winning weights. All eight experts still run.

## What changed in the gfx906 code

The [DPP follow-up](gfx906-dpp195.md) uses the same fixed shapes and changes how lanes exchange candidates.

| Kernel | Selector | Text bytes | Vector registers | Scalar registers | Lane permutations | Wait sites |
|---|---|---:|---:|---:|---:|---:|
| Select | Original | 6,916 | 50 | 57 | 37 | 81 |
| Select | 32 lanes | 4,932 | 34 | 54 | 28 | 62 |
| Select | 64 lanes | 4,916 | 31 | 52 | 30 | 64 |
| Select and plan | Original | 9,396 | 53 | 59 | 42 | 102 |
| Select and plan | 32 lanes | 7,336 | 51 | 59 | 33 | 81 |
| Select and plan | 64 lanes | 7,324 | 51 | 59 | 35 | 83 |

[Compiler output and code hashes](data/qwen4-select194.csv) · LLVM 23.1.8, ROCm 7.2.4 inputs. Permutations count `ds_bpermute_b32` instructions. Waits count `s_waitcnt` sites with `lgkmcnt` in the complete kernel, including exceptional paths. These are static counts. Each of the eight selection rounds needs one more score and ID exchange for 64 lanes than for 32. The 32-lane candidate has fewer waits and uses the same register counts as 64 in the combined kernel. Try it first for the combined path. Measure both on the standalone path. No inference speed, latency, quality or energy change has been measured.

All six entries have zero spills and zero private memory. Fixed shared memory stays at 200 bytes for selection and 2,288 for selection plus planning. Both retain the 3,328-byte dynamic allocation. With the patch compiled out, the entire Linux object matched the original byte for byte. Enabling the experiment added four GPU kernels. All five existing bodies retained their instruction bytes and resource counts.

## Equivalence tests

[Experiment 196](qwen4-finite196.md) reproduces the stale-buffer behavior on malformed rows and tests a separate guard against the original 0067 code. It must be evaluated independently of this selector.

The patch preserves the exponential, reciprocal check and serial fallback. It compares probabilities after conversion to FP32 and breaks ties by lower expert ID. It leaves the original handling of exceptional rows in place, including the contents of unwritten slots. Equality there says nothing about the usefulness of an answer.

* The [CPU harness](../tools/qwen4_select194.cpp) ran both kernels in original, generic, 32-lane and 64-lane form over 256 windows with 1 to 32 positions. All 2,304 positions agreed on expert IDs and weight bits. A separate serial sort checked the 1,872 rows with defined probabilities, including a case where logits differ but the probabilities round to a tie.
* The other 432 rows contained NaN, positive infinity or only negative infinities. Plan buffers, error flags and final counters agreed under shuffled block completion, two addressing modes and 128 windows with a selected resident missing. The tests use initialized buffers and a sequential simulator. They cannot establish GPU memory ordering or device math.
* The host tests checked dispatch and fallback in 36 independent processes, including disabled plans and malformed values. AddressSanitizer and UndefinedBehaviorSanitizer passed.

## Reproduce

Use the [pinned Strata sources and HIP inputs](qwen4-hip.md) through patch 0067. The [driver](../tools/qwen4_select194.py) checks the source digest and reverses the overlay in a disposable tree. The last command requires the matching LLVM tools alongside `clang++`.

```sh
python3 -B tools/qwen4_select194.py --strata "$strata"
python3 -B tools/qwen4_select194.py --strata "$strata" --sanitize
python3 -B tools/qwen4_select194.py --strata "$strata" --inputs "$inputs" --clang "$clangxx"
```

## Live comparison and rollback

Apply the patch after 0067 in a separate build, without the [one-position host change](qwen4-single189.md). Set `-DSTRATA_TEST_SELECT194=1` when compiling `router_top10.cu` for gfx906. Run fresh processes with `STRATA_GFX906_SELECT194` set to `0`, `32`, `0`, `64` and `0`. Reverse that order for a second block. The setting is cached on first use. Only the fast 256-by-8 selector and its eligible fused plan opt in. Forced serial selection and all other shapes keep their original code.

Trace actual selected kernels outside timed runs. Require equal IDs, weights, plans, generated files and tool decisions before comparing timings. Hold model, quantization, prompt, context, clocks and sampling fixed. Measure single-client code, free generation and edits separately, including time to first visible token, decode rate, task time and energy. Keep concurrent throughput separate. Unset the variable and restart for the original kernels. Revert to the unpatched build to remove the extra code.
