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

## Splitting a weight block between two lanes

**Experiment 221 · 30 December 2026 · Offline.** The [alternative kernel](../tools/qwen4-half221.patch) assigns 32 lanes to each output row. Two lanes 16 apart take opposite halves of the same block. Each keeps only 16 floating-point partials for the first eight columns and eight for the last four. They still visit all 64 weight blocks in the original order within each sum.

![Compiled registers per thread fall from 112 to 47 while waves rise from 512 to 1,024 and scale loads increase](img/qwen4-half221.svg)

For columns 0–7, the partners exchange partials at XOR offset 16 to form `s0 + s2` and `s1 + s3` before the final addition. For columns 8–11, each partner computes both half-block integer dots of a column pair for its own 16 weights. Each sends one sum and receives its missing half. Only the complete 32-product integer dot enters the scale calculation. The last four columns keep the narrow kernel's original operand order.

| Three-row projection | 216 | 221 |
|---|---:|---:|
| Workgroups of 128 threads | 256 | 512 |
| Vector registers per thread | 112 | 47 |
| Scalar registers per wave | 26 | 18 |
| Compiled code in bytes | 3,592 | 2,376 |
| Lane exchanges per wave including loop iterations | 52 | 42 |
| Lane exchange instructions across the launch | 26,624 | 43,008 |
| Weight bytes requested by lanes | 4,456,448 | 4,718,592 |
| Activation bytes requested by lanes | 56,623,104 | 60,817,408 |

[Counts and code hashes](data/qwen4-half221.csv) · [Checker](../tools/qwen4_half221.py)

Both kernels visit each signed weight once. Over 2,048 × 64 blocks, the two halves repeat a two-byte weight scale and eight four-byte activation scale words per block. The extra requests total 256 KiB for weights and 4 MiB for activations. Caches and coalescing determine how much reaches memory. The five-wave compiler hint lowers register use without reported spills or private scratch on the pinned build. It does not measure occupancy. The extra waves and lane exchanges could offset any latency benefit.

Each CPU replay again matched the original two kernels for 768 quantized blocks and 24,576 floating-point results at graph capacities 3, 4, 6 and 8, with both wave rounding modes. Changing the scale order deliberately still broke 809 outputs. The HIP comparison checks that only one of 2,153 native kernels changes, both dense kernels' translation units stay identical and compiling the change out reproduces all four control objects byte for byte.

```sh
python3 -B tools/qwen4_half221.py --strata "$strata"
python3 -B tools/qwen4_half221.py --strata "$strata" --sanitize
python3 -B tools/qwen4_half221.py --strata "$strata" --inputs "$inputs" --clang "$clang"
```

For a device comparison, use the 216 build above as both controls around a separate build with the 221 patch and `STRATA_TEST_FC221=1`. Keep `STRATA_GFX906_FC216=1` in all three processes and the four-row trial off. First check each arm against the original graph. Require the same eligible calls, identical outputs, accepted tokens and correct tasks before comparing latency and GPU joules per completed task. Unset `STRATA_GFX906_FC216` and restart to restore the normal graph. Reverse 221 and rebuild to recover the 216 binary.
