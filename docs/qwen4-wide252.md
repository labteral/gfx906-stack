# Qwen4 wide projections with scheduling and lane-order reads

**30 December 2026 · Offline build for Radeon VII.** In two Qwen4-35B-A3B Lite projection kernels, scheduling the first group of dot products before more shared-memory reads makes it possible to use the vector exchange without spilling. The combined build emits 38 wait instructions in each kernel, down from 54. Device latency, quality and energy remain unmeasured.

![Compiler counts for the original, scheduling alone and scheduling with the new exchange](img/qwen4-wide252.svg)

[Results and kernel digests](data/qwen4-wide252.csv) · [Reproduction tool](../tools/qwen4_wide252.py) · [Combined switch](../tools/qwen4-wide252.patch)

## Which work is covered

The isolated change applies to Q5_K and Q8_0 dense projections at **17–64 positions in one window**. A block covers 64 weight rows and up to 32 positions. A second tile handles positions above 32. The wide path requires a compatible input and output shape, an enabled dispatcher and enough positions. Multiple positions can come from verifying proposed tokens within one conversation. They do not measure throughput across users.

Check the tensor and actual launches before timing. The [documented UD-IQ4_XS file](qwen4-q6.md#which-head-and-which-kernel) has a Q6_K vocabulary matrix. Its head cannot benefit from the two isolated changes here. A Q5_K draft tensor alone gives no evidence that it reaches this width. Record a session with no covered calls as unexposed.

## What the two changes buy

The [earlier exchange](qwen4-lds243.md) leaves these two wider kernels alone because their temporary values were already spilling. The [scheduling change](qwen4-lds243.md#keeping-the-wide-q5_k-and-q8_0-temporaries-in-registers) limits how many shared-memory reads overlap the dot products. The compiler can then keep the partial sums in registers while the final exchange groups four adjacent values per lane. The original FP32 reduction order stays `(a + b) + (c + d)`.

| Kernel and build | Vector registers per thread | Spilled vector registers | Private bytes | Final LDS reads | Wait instructions |
|---|---:|---:|---:|---:|---:|
| Q5_K control | 128 | 7 | 32 | 48 | 54 |
| Q5_K scheduling | 120 | 0 | 0 | 48 | 48 |
| Q5_K scheduling and exchange | 121 | 0 | 0 | 24 | 38 |
| Q8_0 control | 128 | 5 | 24 | 48 | 54 |
| Q8_0 scheduling | 118 | 0 | 0 | 48 | 49 |
| Q8_0 scheduling and exchange | 119 | 0 | 0 | 24 | 38 |

The exchange uses one more vector register than scheduling alone. The read count covers the final exchange. Each reader still loads **384 bytes** and each producer writes 128 bytes. Waits count all `s_waitcnt` sites in the kernel. A site may wait for many cycles or none. The two workgroup barriers, dot-product counts (264 and 256), global loads and stores, and shared storage (30,720 and 29,184 bytes per block) match the respective controls.

## Scope of each build

Apply the experimental overlays in this order to an isolated Strata v0.2.31 tree with the public series through 0067. The [exchange](../tools/qwen4-lds243.patch), [packed reads](../tools/qwen4-load244.patch), [scheduler](../tools/qwen4-spill245.patch) and [combined switch](../tools/qwen4-wide252.patch) affect only `gfx906_wide.cu`. Define `STRATA_TEST_WIDE252` on that translation unit. Omit the three earlier definitions. Every explicit mode includes the [packed-weight alignment fix](qwen4-load244.md).

| Mode | Effect | Kernel bodies changed from control |
|---|---|---:|
| 0 | Byte-aligned source reads, original schedule and exchange | 0 of 19 |
| 1 | Schedule the two wider Q5_K and Q8_0 kernels | 2 of 19 |
| 2 | Also exchange their partial sums in lane order | 2 of 19 |
| 3 | Mode 1 plus the earlier exchange on the other 14 eligible kernels | 16 of 19 |
| 4 | Mode 2 plus that same exchange on the other 14 | 16 of 19 |

The mode 0 object and the build with no switch both reproduce the original host and device object byte for byte with this compiler. In mode 3, all 16 changed kernels reproduce the separate experiments. Mode 4 matches mode 2 for the two wider kernels and mode 3 for all others. The checker verifies each kernel's machine code and resource counts.

## Reproduce the checks

Use Clang with C++20 and vector extensions for the CPU replay. The full gfx906 check needs the [pinned Git object and compiler inputs](qwen4-hip.md#reproduce-locally). Set `clangxx` to the absolute path of Clang++ 23.1.8 with the sibling LLVM tools and `ld.lld` on the search path.

```sh
set -e
python3 -B tools/qwen4_wide252.py --check-table
python3 -B tools/qwen4_wide252.py --sanitize
python3 -B tools/qwen4_wide252.py --strata "$strata" --inputs "$inputs" --clang "$clangxx"
```

- In **each** mode the CPU replay checked 1,124,736 FP32 outputs bitwise, 2,589,696 producer cells and 9,697,920 untouched output positions. It stages the producers before the consumer, with synthetic partial sums and every width from 9 to 64. A different addition order changes 374,912 control results.
- The packed reader matched 15,200 calls covering 976,960 source bytes. Optimized HIP IR retains byte alignment for packed weights and four-byte alignment for Q8_1 payloads across the ten quantized specializations in each mode.
- For modes 1 and 2, the checker compares the compiled matrix loop and 32 partial sums reaching the first barrier after accounting for compiler numbering. It rejects deliberate arithmetic and address edits in each affected kernel. The replay cannot test GPU synchronization, actual occupancy or application output.

## Device test and rollback

After migration, test one isolated change at a time. Compare 0/1/0, then 1/2/1, using the same profile, prefixes, sampling, clocks, context and placements in fresh processes. Verify actual dispatch in a separate diagnostic pass. Compare proposals, accepted tokens, verifier outputs, tool calls and exact files before measuring single-session decode, time to first token, task time and GPU joules per correct task. Keep concurrent results separate. Reserve 3/4/3 for checking the interaction after the individual changes qualify.

Return to mode 0 to remove the scheduling and exchange changes. To remove the experimental sources, return to the original build or reverse the four patches in descending order in the disposable tree and rebuild. The stable series remains unchanged.
