# Qwen 4 MTP with two summation orders in one projection

**Experiment 216 · Qwen4-35B-A3B Lite · 30 December 2026 · Offline.** When a single session accepts two proposals, the ordinary draft graph can process three positions. Each has four hidden streams. The [optional patch](../tools/qwen4-mixed216.patch) quantizes the 12 columns together and reads the 2,048 × 2,048 Q8_0 weight matrix once. The existing graph reads it twice. The benefit in tok/s, task quality, latency and energy is unknown.

![One projection pass saves 4.25 MiB of logical weight reads and uses 112 vector registers per thread](img/qwen4-mixed216.svg)

## Why the last four columns need different arithmetic

In the [pinned Strata engine](https://github.com/Niko1221/Strata/tree/53f58154dc32c889d34be7ccd2a0985fc4fa97c7/engine) through 0067, the default eight-column kernel and four-column kernel group integer products differently. Simply launching the generic kernel for 12 columns would select the wide path. The trial uses a group of 16 lanes per output row. Lane `g` reads four full blocks of 32 weights, at `g`, `g+16`, `g+32` and `g+48`. Both parts consume the same bytes.

- **Columns 0–7** keep four independent sums per column. Each update uses eight signed products and multiplies the scales first. The original wave's first four XOR offsets become 8, 4, 2 and 1 within 16 lanes. The last two stages combine the partials as `(s0 + s2) + (s1 + s3)`.
- **Columns 8–11** accumulate all 32 signed products before applying either scale. They multiply the integer result by the activation scale in FP32, then use the weight scale in a fused multiply-add with zero. They reduce the 16 lanes in ascending XOR order and combine the steps as `(s0 + s1) + (s2 + s3)`. The source accounts for which lane owned the result in the original four-row reduction.

The single quantization writes 27,648 bytes within 36,864 bytes of existing scratch. The projection uses the same stream and finishes reading before its next use. The original loop needs at most 18,432 bytes at once. There is no extra weight layout.

## What was checked

| Compiled projection | Columns | Weight bytes per call | Vector registers per thread | Scalar registers per wave | Code bytes |
|---|---:|---:|---:|---:|---:|
| Original wave | 8 | 4,456,448 | 63 | 23 | 3,652 |
| Original narrow | 4 | 4,456,448 | 102 | 28 | 2,984 |
| Mixed | 12 | 4,456,448 | 112 | 26 | 3,592 |

[Static resources and instruction hashes](data/qwen4-mixed216.csv) · [Checker](../tools/qwen4_mixed216.py) · [CPU adapter](../tools/qwen4_mixed216.hpp)

The CPU replay runs the extracted quantizer, dispatch, wave, narrow and mixed arithmetic. It substitutes byte copies for the [unaligned narrow vector loads](qwen4-alignment.md) and simulates lane shuffles. Capacities 3, 4, 6 and 8 each matched all **768 Q8_1 blocks and 24,576 FP32 values** both with separate rounding and with fused wave updates. Inputs, scratch guards and unused space stayed intact. The same fixture passed with AddressSanitizer and UndefinedBehaviorSanitizer. As a negative control, multiplying the two scales together first changed 809 of the 8,192 narrow outputs. This test uses synthetic finite inputs.

The full HIP builds use the [offline compiler and headers](qwen4-hip.md). The new entry has no reported spills, private scratch or shared memory. The checker compares all 2,152 existing native kernels, the 33 narrow and 19 wide kernels, and all four host objects with the change compiled out. It also checks the signed dots, mixed-scale operations and lane exchanges. The static wait counts cover different loop bodies. Logical weight bytes cannot predict cache hits, activation traffic or GPU occupancy. Only a paired device test can establish a gain.

## Reproduce and reverse

Use a local Strata checkout with the pinned commit. The runner exports the source into a temporary directory, verifies the source identities, applies the patches and checks byte-exact reversal. Only the last command needs the [pinned compiler inputs](qwen4-hip.md).

```sh
python3 -B tools/qwen4_mixed216.py --strata "$strata"
python3 -B tools/qwen4_mixed216.py --strata "$strata" --sanitize
python3 -B tools/qwen4_mixed216.py --strata "$strata" --inputs "$inputs" --clang "$clang"
```

For an isolated hardware test, apply [210](../tools/qwen4-fc210.patch) after 0067, then 216. Leave 212 and other experiments out of that tree. Define `STRATA_TEST_FC210=1` and `STRATA_TEST_FC216=1` for both HIP and C++. This build inherits the limit of at least 16 compiled columns. Keep `STRATA_GFX906_FC210=0` throughout to isolate the three-row path. Set `STRATA_GFX906_FC216` to `0`, `1`, then `0` in fresh processes before graph capture. A fresh process with that variable unset also restores normal dispatch. To remove the change, reverse the two patches in reverse order and rebuild.

The three-row gate requires two or more allowed drafts, graph capacity 3–8, a zero starting row, the [210 model and device checks](qwen4-fc210.md), and the actual cached wave and narrow paths. Any narrow type filter declines the trial. A weight pointer change falls back to the original loop. Full catch-up, prefill, individual steps and coupled or batched drafting are excluded.

Count eligible rounds and verify the two reference kernels first. Compare quantized blocks, all output bits and accepted tokens before timing held-out text, edits and tool responses. Record single-session decode, first payload, time to complete the task and GPU Wh. Keep concurrent throughput separate and revert on any difference or instability.
