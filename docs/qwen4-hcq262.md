# Qwen4-35B-A3B · Packing Q8 values in the narrow hyper-connection reader

**Offline experiment 262 · 30 December 2026.** The new store path removes one block barrier in each up block. It uses five integer exchanges within each group of 32 lanes. All 2,560 Q8_1 blocks matched the original in CPU simulation. Device timing, energy, TTFT and task quality are still open.

![Compiled resource counts by width, showing the smaller shared allocation and identical vector register counts](img/qwen4-hcq262.svg)

[HIP patch](../tools/qwen4-hcq262.patch) · [Compiler report and hashes](data/qwen4-hcq262.csv) · [Reproduction driver](../tools/qwen4_hcq262.py) · [CPU test](../tools/qwen4_hcq262.cpp)

The [Linux host checks](https://github.com/labteral/gfx906-stack/actions/runs/52746992327) reproduced all 4,209,664 bytes across 32 windows, including guards. The negative control rejected 256 incorrect headers.

## Which work changes

This trial targets the [narrow BF16 reader](qwen4-hip.md) for one to four positions of a single conversation. Three positions still use four slots. Leave the separate [three-position trial](qwen4-hc235.md) disabled. The Q8_1 output buffer must be active to exercise the new stores. Check the actual buffer for each half of a layer. The [gfx906 defaults](../engines/strata/patches/) can enable `STRATA_QFUSE`, and the second half also depends on the native expert layout.

Both paths compute the same FP32 projections and mixing coefficients, reduce the maximum absolute value, divide by 127 and round the same way. The original stores all 32 rounded integers in shared memory and synchronizes the block. Eight lanes then pack four bytes each. One of them reads and adds all 32 values to compute the scaled sum.

In the trial, each lane stores one byte. The **signed integer** sum is formed before narrowing, using XOR exchanges at distances 1, 2, 4, 8 and 16 within each half-wave. For ordinary Q8_1 values the sum is in [−4,064, 4,064]. The two FP16 header fields keep the original conversions. The final barrier before counter publication stays in place. The other 32 lanes in the wave cannot contribute to this sum. See the [Vega 7 nm swizzle instructions](https://docs.amd.com/api/khub/documents/QCer_iui4EP~tr~Xlf4VGA/content#page=205).

| Positions | Shared bytes per block | Static shared reads | Wait sites | Explicit delay slots | VGPR / SGPR |
|---|---:|---:|---:|---:|---:|
| 1 | 1,344 to 1,024 | 19 to 9 | 89 to 83 | 1 in both | 94 / 56 |
| 2 | 2,624 to 2,048 | 19 to 9 | 120 to 115 | 4 in both | 107 / 56 |
| 3 or 4 | 5,184 to 4,096 | 19 to 9 | 190 to 185 | 9 in both | 125 / 57 |

The complete kernels have seven barrier sites instead of eight. Each up block executes three barriers instead of four, even when the Q8 buffer is absent. The down path needs at most `32 + 68 × slots` shared floats and still fits. The linked gfx906 code has no spills. The 30 unrelated kernels retained their code, launch metadata and descriptors after resolving their entry addresses. Compiling out the trial restored the entire object byte for byte.

Byte stores can cost more than packed word stores. A change in the static instruction count cannot establish a speedup. The [earlier Radeon Pro VII profile](report-qwen4-gfx906.md#where-the-time-goes-internal-profiler) covers the whole hyper-connection stage. It cannot isolate these stores.

## Verify and revert

The [shared CPU harness](../tools/qwen4_hc_replay.hpp) runs the extracted down and up routines at all four widths with and without the residual update, injection and Q8 output. It includes a zero row, padded strides, shuffled block order and exact guards. All 4,209,664 bytes across 32 windows matched, including intermediate and unused storage. It also recomputes the signed bytes, scale and scaled sum independently. Replacing the final distance of 16 with 8 corrupted all 256 headers in the negative test. AddressSanitizer and UndefinedBehaviorSanitizer passed. This checks arithmetic and indexing. Scheduling, cache traffic and device visibility still need a hardware check.

```sh
python3 -B tools/qwen4_hcq262.py
python3 -B tools/qwen4_hcq262.py --sanitize
python3 -B tools/qwen4_hcq262.py --strata "$strata" --inputs "$inputs" --clang "$clangxx"
```

The first two commands reconstruct the narrow source from the repository. The last uses the [pinned link inputs](qwen4-hip.md) and LLVM 23.1.8. The overlay applies after Strata patch 0067 in an isolated build. Compile `gfx906_narrow.cu` with `STRATA_TEST_HCQ262=1`. Confirm the original narrow reader and its Q8 output are selected, including both half-waves and the padded three-position case.

After migration, compare control, candidate and control in fresh processes. Hold prompt, placement, clocks, sampling and speculation settings fixed. Check each Q8_1 block, window hash and final output before comparing time. Record verification latency by width, acceptance, single-session decode, TTFT, total task time, GPU Wh and joules per token. Keep concurrent results separate. Restore the original binary to revert. The packaged series is unchanged.
