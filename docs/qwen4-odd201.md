# Reusing Qwen4 projection weights for odd verifier windows

**Experiment 201 · Qwen4-35B-A3B · 29 December 2026 · Offline.** An [optional patch](../tools/qwen4_odd201.patch) groups positions within one session when the verifier has five or seven positions to check. The original staged kernel reads one copy of each down and injection weight per position at these widths. The trial reads one copy per pair and a separate copy for the remaining position. Each position keeps its own activations, accumulators and outputs. All positions are verified.

![Control and paired projection grids, including normalization and up projection](img/qwen4-odd201.svg)

| Verifier positions | Group sizes | Down and injection blocks | Total blocks | Weight bytes avoided per eligible call |
|---|---|---:|---:|---:|
| 5 | 2 + 2 + 1 | 165 to 99 | 313 to 247 | 8.125 MiB |
| 7 | 2 + 2 + 2 + 1 | 231 to 132 | 387 to 288 | 12.1875 MiB |

A group reads 256 down rows and four injection rows of 8,192 BF16 elements each. The 260 rows occupy 4.0625 MiB. The [CPU replay](../tools/qwen4_odd201.cpp) counts the 16-byte reads, checks that activation staging stays constant and checks every output writer. Both positions use lane zero for the final reduction, just as each does on its own. The original counter now waits for 33 blocks per group. Normalization still uses four blocks per position and the up projection still uses 128 per call.

These figures count requested bytes. The change in HBM traffic depends on cache hits. Less work can also reduce parallelism. We have no device timing, quality or energy result for this trial.

## Scope and fallback

* The new entry point requires a single unsplit, non-tree verifier window in the 40-layer Q4 Lite geometry. Widths one through four, six, eight, larger windows and concurrent batches retain their existing routes. A four-position workload cannot benefit from this change.
* The existing checks for staged mode, aligned BF16 weights, fast normalization, shared counters and sufficient capacity still apply. The model's earlier persistent, split or quantized-weight paths keep priority. Q8 output is supported. Any explicit `STRATA_GR_DOWN_TG` disables the trial.
* The pinned HIP code budgets one staged slot per 8 KiB of reported capacity. With no opt-in size it assumes 48 KiB, admitting five positions and excluding seven from this path. A simulated 64 KiB permits both. Query the actual device and count eligible calls during capture and replay.

## Offline evidence

The [test driver](../tools/qwen4_odd201.py) restores public Strata through 0067, checks the three patched files and reverses the changes in a temporary directory. Nineteen independent process environments exercise both halves of the layer, unsupported shapes, pointer checks, per-device variant selection and the original capacity calculation with simulated device attributes. Eight full pairs of control and trial runs matched bit for bit. An independent calculation checked 12,480 down and injection results. The cases include both zero signs, pending writes, Q8 output, shuffled completion within phases, complete tile coverage and counter reuse. The tests passed with and without AddressSanitizer and UndefinedBehaviorSanitizer.

The harness checks the order of the original cross-block waits, fences, barriers and counter resets in the source. It runs phases in dependency order. Hardware visibility and forward progress still require a device test.

| Clang 23.1.8 · gfx906 wave64 | Original, one position per group | Trial, pairs and tail |
|---|---:|---:|
| Vector / scalar registers | 126 / 28 | 126 / 40 |
| Dynamic / fixed shared bytes | 10,240 / 48 | 16,384 / 48 |
| Kernel argument bytes | 1,444 | 1,444 |
| Machine code bytes | 11,604 | 14,428 |
| Spills / private bytes | 0 / 0 | 0 / 0 |

The Linux verifier and full HIP translation units built for the original, disabled and enabled configurations. The disabled objects matched the original byte for byte. Of 334 original kernels, 332 matched exactly. The other two matched after verifying the displacement to `g_gr_part`. The enabled build contains 335 kernels.

## Reproduce and revert

Use the [pinned source and nine cached inputs](qwen4-hip.md). The last command builds and inspects the objects without running them.

```sh
python3 -B tools/qwen4_odd201.py --strata "$strata"
python3 -B tools/qwen4_odd201.py --strata "$strata" --sanitize
python3 -B tools/qwen4_odd201.py --strata "$strata" --inputs "$inputs" --clang "$clangxx"
```

Apply the patch after 0067 in an isolated tree. Define `STRATA_TEST_ODD201=1` when compiling both `verify.cpp` and `fused_gr.cu` for gfx906. Leave `STRATA_GR_DOWN_TG` unset. Use fresh processes and fresh graphs. Set `STRATA_GFX906_ODD201=1` before capture only for the trial. The generic startup self-test does not exercise the new kernel. Confirm `gr_read_one_kernel<0>` with the expected grid and compare projection bytes, Q8 output, counters, logits and accepted positions on fixed prefixes before timing. Include a four-position negative control. Stop on any mismatch, stall or invalid answer.

Alternate control, trial and control with the same prompts, settings and context. Report decode, first payload, elapsed task time, tool and file checks, and joules per completed task for individual sessions. Keep concurrent results separate. Restart with the switch unset and recapture to disable. Return to the unpatched executable for a full rollback.
