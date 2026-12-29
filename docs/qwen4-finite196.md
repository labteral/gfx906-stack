# Qwen4 can reuse an earlier expert list on invalid input

**29 December 2026 · Correctness experiment 196 · Strata through 0067 · Disabled by default.** The same malformed input can produce two different accepted execution plans. The difference comes from the previous contents of the router output buffers. This is a CPU reproduction of the pinned implementation. There is no evidence of how often this happens on real prompts.

## Reproduction

First fill a two-position buffer using ordinary logits. On the next call the first position picks experts 0 through 7. The second contains a NaN, a positive infinity or only negative infinities. Each makes the normalized scores unusable. When no winner is found the original loop leaves the old IDs in place and renormalizes the old weights. All of the old IDs can be resident, so the existing residency check succeeds.

| Previous second row | Original distinct groups | Original assignments | Original error | Guarded result |
|---|---:|---:|---:|---|
| 0 through 7 | 8 | 16 | 0 | Empty plan, error 2 |
| 64 through 71 | 16 | 16 | 0 | Empty plan, error 2 |
| Eight copies of 3, deliberately injected | 8 | 16 | 0 | Empty plan, error 2 |

The [C++ harness](../tools/qwen4_finite196.cpp) checks five selector paths, three malformed inputs, three buffer histories, two block orders and two slot addressing modes. The original accepted **180 of 180** stale plans. The [guard](../tools/qwen4_finite196.patch) rejected all 180. A single negative infinity among otherwise finite logits remains a valid mask.

## Failure handling

* For 256 experts and eight selections, the block, wave, fast, forced-serial and fused paths replace an unusable row with in-range IDs 0 through 7 and zero weights. This avoids reading an old output or indexing outside the expert table.
* A valid row has a strictly positive first weight. The fused and separate all-resident planners check it. An invalid row sets bit 2 and a missing resident sets bit 1. The error stays set across successive layers until the host checks it. An empty plan clears every expert result for the affected group before the later combination can read it. This matters because multiplying a stale NaN by zero still yields NaN.
* The ordinary, batched and pipelined host paths check the status before returning output. The verifier rejects the window and blocks reuse after failure. Discard the affected session and restart the isolated process. The guard does not roll back state that a graph has already written.
* This diagnostic build disables batch self-commit and the alternate approximate Qwen4 router. Keep those options off in its control too. Partial residency gets the deterministic replacement and the tail ranking ignores neutral rows. **Only the all-resident verifier has the end-to-end rejection check.** Do not use this experiment to certify partial residency, standalone inference or a draft model.

## Additional checks

| CPU comparison with the original | Result |
|---|---|
| Valid distributions, including 86 missing-resident controls | 258 of 258 matched IDs, weight bits, plans and error codes |
| Malformed windows of 1–64 positions | 258 of 258 rejected, unaffected rows preserved |
| Positions across those two groups | 9,396 |
| Failed-plan cleanup | Cleared the full group, preserved both guards, including 2,048-column tests |
| AddressSanitizer and UndefinedBehaviorSanitizer | Passed |

The [test driver](../tools/qwen4_finite196.py) extracts the actual kernels and host status helper and checks the five call sites in the verifier source. The CPU scheduler runs one block at a time. It cannot verify system fences, concurrent faults, graph capture or asynchronous handoffs.

With LLVM 23.1.8 and ROCm 7.2.4 headers the Linux host and HIP builds passed. Compiling out the overlay produced the four original objects byte for byte. The enabled build retained five selector kernels and 79 verification kernels, including four resident plan entries. The checker verifies the host symbols against device launch wrappers. Clang also reported the [existing format and override warnings](../tools/qwen4_diag.patch) and an unroll warning in the state replay kernel. There is no hardware performance or energy result.

## Reproduce and roll back

Use the [pinned sources and offline inputs](qwen4-hip.md). The driver reconstructs the eight affected files from public Git objects and checks exact reversal. This overlay is independent of [189](qwen4-single189.md), [194](qwen4-select194.md) and [195](gfx906-dpp195.md).

```sh
python3 -B tools/qwen4_finite196.py --strata "$strata"
python3 -B tools/qwen4_finite196.py --strata "$strata" --sanitize
python3 -B tools/qwen4_finite196.py --strata "$strata" --inputs "$inputs" --clang "$clangxx"
```

For the Radeon trial, apply the overlay alone after 0067 in a disposable tree. Build all C++ and HIP objects together with `-DSTRATA_TEST_FINITE196=1`. Internal structures and launch signatures change. Never mix objects from different builds. Set `STRATA_BATCH_SELF_COMMIT=0` and `STRATA_Q4_ARCH=0` in both processes. Check both fused and separate planning. First inject malformed rows in isolation, verify rejection before sampling and ensure the verifier cannot be reused. Then restart with clean inputs and compare exact outputs, code files and tools in a single session. Measure first token, task time, decode rate and energy before running separate batch and pipeline tests. Restore the complete original build to roll back. No distribution or default changed.
