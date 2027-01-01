# Qwen4-35B-A3B · IQ2_XXS gate and up projections

**Offline experiment 305 · Radeon VII · 30 December 2026.** A compact sign table cuts the modeled instruction count by **9.4–16.1%** per full block. The one-position path adds 128 wait instructions. Test that case first on hardware. The change is off by default. Speed, answer quality and energy remain open.

![Wave instructions fall at all four group sizes. Wait counts rise for one and four positions and fall for two and three.](img/qwen4-sign305.svg)

[HIP patch](../tools/qwen4-sign305.patch) · [Block counts](data/qwen4-sign305-work.csv) · [Compiled kernel](data/qwen4-sign305.csv) · [Verifier](../tools/qwen4_sign305.py) · [CPU test](../tools/qwen4_sign305.cpp)

[1 January · Fault injection](maya-signs263.md#fault-injection-in-the-iq2-readers) checks all four index fields with both signs after replacing the last staged magnitude code.

## Which weights change

The [earlier GSQ-RCO IQ2_S profile](report-phase2-gfx906.md) identified IQ2_XXS gate and up projections in a mixed model. This trial applies only to those type-16 weights in the 256-thread mode-8 fused kernel on gfx906. The [community model identification](report-phase13-gfx906.md) matters when choosing the file for a comparison. The [IQ4_XS experiment](qwen4-iq299.md) targets a different weight format.

For each group of eight weights, the model stores one of 256 grid indices and seven sign bits. Parity determines the eighth sign. The pinned grid contains only magnitudes 8, 25 and 43. Their upper nibbles give exactly 0, 1 and 2. That leaves bit 2 available to select the negative value.

- The control stages two 32-bit words per grid entry and applies signs with integer operations.
- The trial packs the eight magnitude codes into a single word per grid entry. Half the threads also prepare 128 sign words. Each lane combines a grid word with a sign word. Two byte permutations select the signed values for the same eight weights.
- A single eight-byte copy reads four indices and the sign and scale word. The 66-byte weight blocks retain their original two-byte alignment. The dot products, reduction order and output quantizer are unchanged.

## Cost per block

The [four-build follow-up](qwen4-fold307.md) tests the table and a different reduction separately and together. It retains both controls below.

One active expert receives one to four positions from a verification window. Each block computes 32 gate and up pairs with 2,048 inputs. One conversation can supply all four positions. Concurrency and session throughput require separate tests.

| Positions | Control instructions | sign305 instructions | Change | Control waits | sign305 waits |
|---:|---:|---:|---:|---:|---:|
| 1 | 9,287 | 7,791 | −16.1% | 380 | 508 |
| 2 | 11,742 | 9,926 | −15.5% | 905 | 649 |
| 3 | 14,029 | 12,117 | −13.6% | 1,169 | 817 |
| 4 | 16,068 | 14,556 | −9.4% | 1,422 | 1,486 |

The verifier follows four waves through the compiled code. The table uses nonzero output maxima. The CSV also covers all-zero maxima. Each count includes table setup, activation staging, four row passes and output quantization. A wait instruction can complete immediately or stall. Its count gives no duration.

Weight loads fall from 192 to 128 wave instructions with the same 40,960 requested lane bytes. Grid lookups change from 256 paired reads to 512 single reads. Both request the same number of 32-bit words. Actual cache traffic and shared-memory bank conflicts require a profile.

The whole kernel drops from 4,584 to 3,982 static instructions. Both builds use 82 vector registers per lane, three barriers and zero spills. Fixed shared memory drops from 3,072 to 2,560 bytes. Both also request 9,216 dynamic bytes for four activation rows. The [resource model](gfx906-occupancy300.md) still gives three blocks per compute unit at this register count.

## Reproduce and reverse

Use the [Strata checkout, toolchain and cached inputs](qwen4-fold257.md#reproduce-and-reverse). The script applies only 305 above series 0067 in a temporary directory and checks reversal. The final command cross-compiles three Linux HIP objects without a GPU.

```sh
python3 -B tools/qwen4_sign305.py
python3 -B tools/qwen4_sign305.py --strata "$strata"
python3 -B tools/qwen4_sign305.py --strata "$strata" --inputs "$inputs" --clang "$clangxx" --sanitize
```

The CPU test compares the extracted readers with an independent scalar calculation for all 32,768 grid and sign pairs, all 63,488 finite binary16 headers, all 16 scales and 2,031,616 partial dot products. The separate 2,560-input path uses the same compact reader. Its two-row helper is checked up to the unchanged shuffle loop. Nine deliberate reader errors must fail. The CPU emulates the permutation instruction. Full device parity remains to be tested.

With the flag off, the complete object must match the control byte for byte. With it on, the verifier checks the host stub, 11 constant tables, 886 other kernels and 507 adjusted references to the same table addresses. Only the type-16 kernel can change, with the expected scalar register count and fixed shared memory.

For a hardware trial, compile only `iq_kernels.cu` with `-DSTRATA_TEST_SIGN305=1`. Use the same model digest and prompts for control, trial and control. Verify that type 16 actually runs. Compare quantized outputs, accepted tokens, final answers and tools before timing. Record single-session decode, time to first token, task time, GPU Wh and joules per output token. Keep concurrent results separate. To roll back, select the control build or reverse the patch with `git apply -R` and rebuild. The packaged series is unchanged.
