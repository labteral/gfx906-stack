# Qwen4-35B-A3B · Folding narrow dense products on gfx906

**Offline experiment 267 · 30 December 2026.** All 24 dense layouts that the host can select have fewer wait instructions and retain the same number of vector loads and registers. The CPU test reproduced 245,760 FP32 outputs bit for bit. Device throughput, latency, energy and model quality still require a Radeon VII.

![Wait sites for the original and trial kernels at one, two and four slots with vector registers at four slots](img/qwen4-dense267.svg)

[HIP overlay](../tools/qwen4-dense267.patch) · [Compiler report and hashes](data/qwen4-dense267.csv) · [Driver](../tools/qwen4_dense267.py) · [CPU tests](../tools/qwen4_dense267.hpp)

## Scope and cost

These products are dense layers **inside a mixture-of-experts model**. They process one conversation with one to four positions. Three positions use the four-slot code with the final activation repeated. This change leaves expert placement, routing, sampling, padding and dot products alone.

During each reduction the original kernel selects two values, exchanges one with its partner and adds the result to the other. The partner has the opposite lane bit, so the two terms belong to the same array index. The [same lane rule as in the hyper-connection trial](qwen4-hcf266.md#what-changes) lets the dense path compute two candidate sums with DPP instructions and select one. The final pair and distances of 16 or more keep the original sequence. The two overlays can be tested independently.

| Format with 4,096 inputs and four slots | Static instructions | Wait sites | DPP adds | Separate swizzles | Vector memory waits |
|---|---:|---:|---:|---:|---:|
| IQ4_XS | 751 to 723 | 31 to 17 | 0 to 28 | 16 to 2 | 10 |
| Q4_K | 862 to 834 | 36 to 22 | 0 to 28 | 16 to 2 | 16 |
| Q5_K | 1,635 to 1,576 | 62 to 33 | 0 to 60 | 31 to 1 | 28 |
| Q8_0 | 500 to 471 | 32 to 18 | 0 to 28 | 16 to 2 | 11 |

Each pair of DPP adds produces one useful result. The trial reduces synchronization instructions at the cost of arithmetic. The number of waits that mention vector memory stays fixed. The original Q4_K layout for 4,096 inputs at four slots retains two spills and 12 private bytes. The separate [depth trial](qwen4-hip.md#static-results) addresses those spills. Counting instructions cannot predict how much time a memory-bound kernel will save.

## Verification

The [Linux host check](https://github.com/labteral/gfx906-stack/actions/runs/52758838170) reproduced all 245,760 FP32 outputs across 64 shapes. The independent integer check passed for 40,960 values. The negative control caught 2,048 changed outputs.

```sh
python3 -B tools/qwen4_dense267.py
python3 -B tools/qwen4_dense267.py --sanitize
python3 -B tools/qwen4_dense267.py --strata "$strata" --inputs "$inputs" --clang "$clangxx"
```

* The [host harness](../tools/qwen4_narrow_check.cpp) runs the extracted selector and kernels on 64 synthetic shapes. These span the four formats, 2,048 and 4,096 inputs, 1,024 and 2,048 outputs and all four position counts. It checks each writer, the two-wave shared reduction, the number of weight units and every dot and exchange. An independent integer sum also matched 40,960 Q8_0 outputs. Reversing a distance-four shift in the test corrupted 2,048 of 4,096 Q5_K values. AddressSanitizer and UndefinedBehaviorSanitizer passed with packed CPU load types.
* The [pinned cross-build](qwen4-hip.md#reproduce-locally) uses LLVM 23.1.8. The driver checks DPP directions, operands and masks. All 30 dense bodies change. The report excludes six Q5_K specializations without a host launch. The three hyper-connection kernels keep their code, metadata and resolved descriptors. Compiling out the trial reproduces the control object byte for byte.
* This overlay preserves the [existing load alignment assumptions](qwen4-alignment.md). Packed host loads cannot establish device alignment safety. It also retains the [Q5_K tail hazard](qwen4-offline.md#what-changes). With 4,096 inputs and two to four positions, skip Q5_K shapes whose output count is divisible by eight but not by sixteen.

## Device test and rollback

After migration, apply only this overlay to the pinned Strata series through 0067 in an isolated build. Compile `gfx906_narrow.cu` with `STRATA_TEST_DENSE267=1`. Confirm the dense path and actual formats with identical inputs in both builds. Compare control, candidate and control in fresh processes. Hold placement, clocks, sampling and draft settings fixed. Check output bits on the card, window hashes, acceptance, final answers and tools before comparing time. Record verification latency by format and width, single-session decode, TTFT, total task time, GPU Wh and joules per token. Keep concurrent runs separate. Restore the original binary to revert. The packaged series is unchanged.
