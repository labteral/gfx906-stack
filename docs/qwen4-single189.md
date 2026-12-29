# Qwen4 routing for a one-position verification group

**29 December 2026 · Qwen4-35B-A3B · Off by default.** The [host patch](../tools/qwen4_single189.patch) reuses the existing combined router and expert planner. It removes one separate planning launch for each eligible layer. In a one-position group traversing 40 eligible trunk layers that is **40 fewer launches**. The coverage of this path on Radeon VII is unknown. A single client can produce windows of many sizes.

## Why this case was skipped

For a separate change inside the selector, see [experiment 194](qwen4-select194.md). Test the two patches independently.

On Strata 0067, `verify.cpp` can supply an all-resident plan for a single position. The gfx906 routing helper in `layer.cpp` previously returned before consulting that plan for fewer than two rows. The [existing fused kernel](../engines/strata/patches/0022-gfx906-router-top-k-and-the-all-resident-expert-plan.patch) accepts one row. The new path uses the original one-column BF16 projection, leaves the shared expert's gate separate, and asks the combined router to perform the selection and plan. If it declines, the regular selector runs on those logits and the caller still makes its plan.

| Per eligible layer | Prior path | Pilot |
|---|---:|---:|
| BF16 projections for router logits | 1 | 1 |
| Launches to select experts | 1 | 1 |
| Standalone resident plans | 1 | 0 |
| Expert choices | 8 | 8 |

The scope is the 40-layer trunk with 2,048 inputs, 512 intermediate channels, 256 experts and eight selections. It requires the native BF16 path, a valid router weight and stream, resident locations, plan capacity and an allocated counter. The alternate native router, per-token overrides, partial residency and wider groups keep their existing paths. The verifier allocates the counter storage only with its applicable fused quantization paths. A missing counter leaves the pilot inactive. No change to precision, model files, HIP libraries or driver.

## Evidence

* The [CPU harness](../tools/qwen4_single189.cpp) runs the original and modified host branches with launch recorders. It checks 364 cases in each of 25 processes, including unset, invalid and disabled flags, missing inputs, separate shared gates, different models, 1–64 positions and both ends of the trunk. Ten inputs in the one eligible process selected the new path. This artificial ratio is unsuitable for estimating use in a session.
* A [C++20 simulator](../tools/gfx906_lanes.hpp) runs the actual fast selector and separate 128-thread plan, then the combined 256-thread kernel. It checks collective participation, ordered IDs, FP32 weight bits, the plan buffer, error flag and return of the counter to zero. All **1,024** comparisons matched, including 832 finite inputs, ties, extreme logits, nonfinite values, two addressing modes and four capacities. Half the cases deliberately removed one chosen resident. Matching behavior on invalid input does not establish a meaningful model answer. ASan and UBSan passed. Host math and a sequential simulator cannot validate device rounding, fences or scheduling.
* The Linux cross-build checked the verifier, layer and full HIP router for compatible symbols. The compiled-out layer object matched the control byte for byte. The two router device images matched in the same build directory, 48,400 bytes each. Clang also reported the [two known diagnostics](../tools/qwen4_diag.patch) in the unmodified verifier and expert header. No Linux executable was run.

## Reproduce

Use the [Strata source and offline compiler inputs](qwen4-hip.md) with the public series through 0067. The [test driver](../tools/qwen4_single189.py) reads pinned Git objects and applies and reverses the overlay in a temporary directory.

```sh
python3 -B tools/qwen4_single189.py --strata "$strata"
python3 -B tools/qwen4_single189.py --strata "$strata" --sanitize
python3 -B tools/qwen4_single189.py --strata "$strata" --inputs "$inputs" --clang "$clangxx"
```

## Radeon test and rollback

Apply the patch after 0067 in an isolated tree. Add `-DSTRATA_TEST_SINGLE189=1` to the C++ flags for `layer.cpp`. Leave the existing fast selector and fused plan available. Compare fresh processes with `STRATA_GFX906_SINGLE189` set to `0`, `1`, then `0`. Keep the model, quantization, prefix, sampler and context fixed. Trace launches separately from timed runs. Require an actual one-position group with the separate resident plan absent and the fused kernel present. If this path never runs, record an inactive trial.

Check exact route selections, plan errors, deterministic window hashes, complete files and tool arguments. Measure decode rate, first visible token, total task time and energy for single-client code, free generation and edits separately. Use wider verification and simultaneous requests as independent regression controls. Unset the variable and restart to disable the path, or return to the original build to remove the overlay. No binary or default setting changed.
