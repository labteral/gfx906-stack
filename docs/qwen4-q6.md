# Exact Q6_K reads for the Qwen4 vocabulary head on gfx906

**Patch 0066 rejects Q6_K.** The UD-IQ4_XS vocabulary head can use reordered reads in 0012. The offline prototype preserved all 1,000,040 synthetic FP32 results. Clang emitted fewer global load sites in all 24 cases, but more wait sites in 19. Keep this experiment opt-in. The checks measure neither GPU time nor physical memory traffic.

[Row layout](../tools/qwen4_q6.hpp) · [CPU regression](../tools/qwen4_q6.cpp) · [Runner](../tools/qwen4_q6.py) · [Results](data/qwen4-q6.csv)

The [follow-up trial](qwen4-head.md) retains the original weight layout. Pairs of lanes share high bits in registers. Its tests use the complete HIP translation unit and a separate CPU reference.

## Which head and which kernel

The [Qwen4 report](report-qwen4-gfx906.md) identifies Qwen4-35B-A3B as `qwen4exp`, with Strata geometry `q4_lite`. The documented UD-IQ4_XS file uses IQ4_XS gate/up experts, Q4_K down experts, a **248,320 × 2,048 Q6_K vocabulary matrix** and Q5_K native MTP. The file label alone cannot identify the head tensor.

The [phase 13 report](report-phase13-gfx906.md#not-verified) explicitly excludes that Q6_K head from 0066. Its 0066 comparison used a GSQ-RCO IQ2_S community fine-tune. The [0046 benchmark](../engines/strata/patches/0046-gfx906-wide-windows-int8-tile-kernel-for-the-dense-p.patch) includes a Q5_K head of the same dimensions, which would take 0066 at one to four columns. The benchmark entry alone does not establish the IQ2_S tensor type.

The [Strata v0.2.31](../engines/strata/UPSTREAM) patch series shows these gfx906 branches of `native_mmvq` in dispatch order.

| Branch | Eligible weights and columns | What happens to type 14 |
|---|---|---|
| [0066](../engines/strata/patches/0066-gfx906-narrow-windows-dense-products-and-the-output-.patch) `gfx906_narrow_mmvq` | 1–4 columns, 2048 or 4096 inputs, at least 1024 outputs divisible by 8. Cases 8, 12, 13 and 23 select Q8_0, Q4_K, Q5_K and IQ4_XS. | Returns false, even with `STRATA_GFX906_NARROW_TYPES=14`. |
| 0046 `gfx906_wide_mmvq` | Normally 9–64 columns, subject to `STRATA_GFX906_WIDE_DENSE` and its `_MIN_T` setting. | `DQ6` reads native 210-byte blocks in the tiled kernel. It has a separate summation order. |
| [0012](../engines/strata/patches/0012-gfx906-MMVQ-a-Q6_K-kernel-with-four-wave-kernel-lane.patch) `wave_launch_n<Q6KTraits>` | Short Q6_K passes, including 1–4 column verify windows. | `q6k_wide_kernel` groups four old lanes into one and decodes once across columns. `STRATA_GFX906_Q6K_RR` selects 1, 2 (default) or 4 rows per group. `STRATA_GFX906_Q6K_WIDE=0` keeps the earlier wave kernel. |

0012 reuses activations and decoded weights directly from native blocks. The local series through 0067 contains no equivalent Q6_K repack. A future 0046 reader would need its own check against the 0046 arithmetic.

## Reversible layout

Each row has eight 210-byte blocks. Each block holds 128 low bytes, 64 high bytes, 16 signed scales and one FP16 scale. Even with an aligned row base, seven blocks have low and high vectors off a 16-byte boundary.

In 0012 lane `g` in a 16-lane group handles position `u = g & 7` of block `kbx`. Each lane reads 16 low bytes and 16 high bytes. Lanes `u` and `u ^ 2` read the same high bytes, using disjoint pairs of bits in each nibble. The prototype gives each lane a unique eight-byte high field. For each of its 16 source bytes, shift right by `u & 2` and mask with `0x33`. The first eight results occupy bits 0–1 and 4–5. The last eight occupy bits 2–3 and 6–7. Two word shifts expose the latter to the original decoder.

| Plane in a packed row | Byte offset | Read for slot `8 * kbx + (g & 7)` |
|---|---:|---|
| Low nibbles in original order | 0 | 16 bytes aligned to 16 |
| Lane's high bits | 1024 | 8 bytes aligned to 8 |
| Scale pair at `so = 8 * (u >> 2) + (u & 3)` and `so + 4` | 1536 | One aligned 16-bit pair |
| Original half bits | 1664 | 2 bytes shared by the block's eight lanes |

Counting repeated addresses, the source requests **36 → 28 weight bytes per lane per block**, or 2304 → 1792 per complete row. Hardware may already combine duplicate reads. Both layouts store **1680 bytes per row**.

Keeping the native weights for fallback and wider windows would make a second copy cost **417,177,600 bytes (397.85 MiB)** plus packing work. Only a reader explicitly selected for the packed representation can use its pointer. The prototype leaves the engine and numbered patches untouched.

## Checks and limitations

Run from the stack root with Python 3, Git and a little-endian Clang++ supporting C++17 and `_Float16`. Set `clang` to a local Clang++ with ASan, UBSan and the AMDGPU backend for the last three commands.

```sh
python3 -B tools/qwen4_q6.py
python3 -B tools/qwen4_q6.py --repack
python3 -B tools/qwen4_q6.py --repack --sanitize --clang "$clang"
python3 -B tools/qwen4_q6.py --probe --clang "$clang"
python3 -B tools/qwen4_q6.py --csv --clang "$clang" | cmp - docs/data/qwen4-q6.csv
```

The runner reconstructs the narrow sources in a temporary directory, checks the dispatch cases and verifies the extracted 0012 kernel digest. Both variants guard on 2048 inputs, use byte copies for potentially misaligned native vectors, and use unsigned intermediates for left shifts and wrapping subtraction. Each lane keeps its four accumulators, block order, signed dots, scales and reduction order through `(s0 + s2) + (s1 + s3)`. Both builds disable fast math and FP contraction.

The default CPU run checks 0012 against a scalar Q6_K decoder with the original 64 accumulators. `--repack` adds a byte-for-byte inverse check and compares every packed output directly to 0012. It also tests all 13,440 single-bit row positions and every FP16 bit pattern in the scale field. Arithmetic tests use finite scales. The host visits lanes in descending order to evaluate the XOR partners needed by each writer and checks exactly one writer per output.

Optimized and ASan/UBSan runs had **zero bit mismatches** across 1–8 columns and all three `RR` settings. The four-column, two-row case streamed 248,320 synthetic rows in 512-row chunks, covering 993,280 outputs. Each other case used 65 rows to exercise partial groups. The CSV records a checksum in row then column order. The comparisons use the FP32 words themselves.

`--probe` includes the packed CPU check and compares all CSV fields. `--csv` reruns both checks and prints fresh results. The reference uses Clang 23.1.8 at `-O3` for `gfx906:sramecc+:xnack-` with [substitute HIP declarations](../tools/maya_fetch_probe.hpp). Each kernel compiles separately. The table shows static instruction sites for the default two rows per group, including activation reads. Each pair lists control then packed.

| Columns | Global loads | VGPRs | VM wait sites | Signed dot sites in each |
|---:|---:|---:|---:|---:|
| 1 | 14 → 12 | 58 → 63 | 7 → 8 | 16 |
| 2 | 18 → 16 | 81 → 83 | 13 → 9 | 32 |
| 3 | 22 → 20 | 109 → 83 | 9 → 18 | 48 |
| 4 | 26 → 24 | 104 → 101 | 19 → 22 | 64 |

In all 24 pairs the packed reader trades one 16-byte load for an eight-byte load and combines two signed byte loads into a halfword per row in the loop. Dot and shuffle counts match. Neither side reported spills. Compiler versions, width specialization and shuffle lowering can change register allocation and scheduling. These counts omit loop trips, cache behavior, physical transactions, runtime packing cost and device execution. GPU result parity and any throughput benefit remain unverified.
