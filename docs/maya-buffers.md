# Prompt storage and expert coverage in Maya

**30 December 2026 · CPU replay of three independent HIP changes.** Experiment 223 requests **38.25 MiB less per device and stream** for the [Maya-XS geometry](maya-fetch-hip.md). Experiment 224 releases partial GGUF allocations on failure. Experiment 225 corrects a gap in MXFP4 expert dispatch under nondefault row limits. These are host functions in Maya. None of the three requires installing a new HIP runtime or kernel driver.

![Requested bytes and bytes retained after simulated allocation failures](img/maya-buffers.svg)

[Numeric results](data/maya-buffers.csv) · [CPU fixture](../tools/maya_buffers.cpp) · [Source extraction and replay](../tools/maya_buffers.py) · [Linux links](maya-linux.md)

## Maya-XS prompt storage

The original prompt path for small expert groups reserves int8 rows for 512 experts, 16 rows per expert and at least 8,192 columns. Its error message reports the **64 MiB** int8 allocation. The FP32 scales need **another 8 MiB**, one per 32 values. If the second request fails, the first allocation stays in the cache until another attempt.

The [light223 patch](../tools/maya-light223.patch) reserves one contiguous block for up to 384 groups of 16 rows with 5,120 columns. It accepts a 5,120 by 2,304 SwiGLU projection with IQ1_S gate and up and IQ1_S or IQ2_XXS down. The scales start at the 30 MiB boundary. Gate/up and down share the buffer on the same stream, including when down runs first. The scale offset is a multiple of 256 bytes.

| Successful request | Original | light223 |
|---|---:|---:|
| Int8 rows | 64 MiB | 30 MiB |
| FP32 scales | 8 MiB | 3.75 MiB |
| Total | 72 MiB | 33.75 MiB |
| Allocation calls on the first use | 2 | 1 |

The CPU fixture exercised all 384 set sizes, two down formats and two projections. It wrote and checked 45,613,056 synthetic values and their scales at the largest size, checked reuse by device and stream, and forced a failed allocation followed by a retry. The single allocation failed cleanly in the simulation. A direct call with light rows disabled returned before asking for space. The regular IQ caller already has an early exit for this setting.

**Scope and tradeoff.** The compact cache has independent storage so a later incompatible shape cannot move a queued XS pointer. Mixing geometries on a stream can keep both caches alive, or **105.75 MiB** for the compact block plus a standard 72 MiB allocation. Test one XS model per process. Memory pressure and allocator rounding can change the physical saving. Keep the expert count and the prompt ring fixed during comparison.

In the [historical log counts](data/maya-memory.csv), A1 run 117 recorded 96 allocation failures with 63 gate/up and 33 down out-of-memory reports. The [run 124 bypass](report-maya-gfx906.md#portable-maya-1235-build-1) avoided those errors and A1 still gave the wrong year. Both valid rank131 sessions recorded zero scratch failures. These observations provide no evidence that reducing scratch fixes a wrong answer or increases decode speed. A successful allocation where the control fell back to tiles can change floating-point results.

## Partial allocation failure

The [scratch224 patch](../tools/maya-scratch224.patch) covers a separate GGUF cache. The success path still makes seven requests totaling 6,307,840 bytes. The original code returns after a failure without recording the preceding pointers. Failing the last request left 5,783,552 bytes unreachable in the simulation. The trial records only successful pointers, releases them in reverse order and reports cleanup errors.

The fixture failed each request in turn, wrote an invalid pointer to the failed output, then verified the retry, byte counts and pointer reuse. **Zero bytes remained after each failure with successful frees.** Another 96 consecutive last-request failures exercised 576 releases. This synthetic stress count is separate from the historical prompt failures. When the fixture independently failed each of the six possible frees, the trial reported the error and attempted every other release. A failed free leaves that allocation outstanding. Discard the process after any cleanup error.

## MXFP4 row coverage

The small-group kernels accept up to 4, 8 or 16 rows. The MXFP4 callers used 16 for both the early return and the tile exclusion even when the small-group kernel stopped at 4 or 8. For example, with a cap of 4 and a largest group of 12, an eight-row expert had no producer. The [limit225 patch](../tools/maya-limit225.patch) uses the same limit as the dispatch function for both gate/up and down. If the light launch declines, tiles still cover every group.

| Setting | Missed pairs in control | Missed pairs in limit225 |
|---|---:|---:|
| Default or explicit 16 | 0 | 0 |
| `DS4_IQ_LIGHT_MAX=4` | 1,308 | 0 |
| `DS4_IQ_LIGHT_MAX=8` | 840 | 0 |
| `DS4_PROMPT_FAST=1` with automatic limit | 792 | 0 |
| Explicit 0 or `MAYA_DS4_NO_LIGHT=1` | 0 | 0 |

Each setting covers 4,160 pairs across both projections. The set maximum ranges from 1 to 64 and each group size ranges from 1 to that maximum. The adaptive limit changes from 16 to 4 at 32 rows. No pair had two producers. These counts describe the synthetic dispatch grid. **Maya-XS uses the IQ branch**, which already propagates the limit. Its A1 and B1 scores cannot validate an MXFP4 correction.

## Reproduce and roll back

Use the [pinned repositories](maya-pilot.md#prepare-offline) and a C++20 compiler. The replay extracts the actual host functions from Git, checks the corresponding device indexing and row guards, substitutes host allocations and records the intended launches. It checks each patch in isolation and verifies exact source restoration. It does not evaluate GPU arithmetic.

```sh
python3 -B tools/maya_buffers.py
python3 -B tools/maya_buffers.py --maya "$maya" --csv > buffers.csv
cmp buffers.csv docs/data/maya-buffers.csv
python3 -B tools/maya_buffers.py --maya "$maya" --sanitize
python3 -B tools/maya_prepare.py --trial light223 --maya "$maya" --llama "$llama" --out "$out"
python3 -B tools/maya_prepare.py --verify "$out"
```

Choose `scratch224` or `limit225` in a fresh directory to prepare either of the other controls. Each trial compiles a separate executable. Restore the unmodified control in a fresh process to discard cached pointers. No flags are enabled by default.

For a Radeon trial, verify the allocation sizes, exact prefix scores, expert outputs, tool calls and final artifacts before timing. Use the same input prompts, initial expert profile and coefficients in control, trial and control. Report single-session A1 and B1 separately with time to first token, task time, decode rate, peak VRAM and GPU joules per streamed token. Use an isolated MXFP4 fixture for 225. Stop on any allocation, cleanup or dispatch error. No concurrency or live performance result is implied.
