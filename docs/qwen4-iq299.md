# Qwen4-35B-A3B · IQ4_XS gate and up projections

**Offline experiment 299 · Radeon VII · 30 December 2026.** A full block with one position at an expert takes **7,519 wave instructions** along the selected path, down from 8,567 in [fold257](qwen4-fold257.md). Four positions share the weights and save 7.5% of the instructions. Both new readers ask for more bytes per lane. Radeon timing, quality and energy are pending.

![Gate and up wave instruction counts with one to four positions at an expert](img/qwen4-iq299.svg)

[HIP patch](../tools/qwen4-iq299.patch) · [Block counts](data/qwen4-iq299-work.csv) · [Kernel totals](data/qwen4-iq299.csv) · [Verifier](../tools/qwen4_iq299.py) · [CPU replay](../tools/qwen4_iq299.cpp)

## Changes to the reader

Each lane consumes 32 weights from a 136-byte IQ4_XS block. The eight header bytes hold the half-precision scale and eight six-bit scale codes. All three builds use the same codebook, signed dot products, reduction order and output quantization.

- **fold257** reads a four-byte field, one scale byte and 16 payload bytes.
- **read299** copies the entire header and the 16 payload bytes. It extracts the scale directly from the two header words. The compiler emits two weight loads per lane. Copying bytes also avoids requiring 16-byte alignment of each packed block.
- **iq299** adds one `v_and_or_b32` per high-half selector. For each of four bytes, the top bit of a nibble selects one of two groups of eight table entries. The selector keeps bits 0 and 1 of the byte index and changes bit 2. See [AMD Vega 7nm ISA, opcodes 493 and 513](https://docs.amd.com/api/khub/documents/QCer_iui4EP~tr~Xlf4VGA/content#page=176). The verifier checks 64 new sites and their mask operands. The number of byte permutations stays the same.

| Per full block | fold257 | read299 | iq299 |
|---|---:|---:|---:|
| Wave instructions, 1 position | 8,567 | 8,003 | 7,519 |
| 2 positions | 10,110 | 9,514 | 9,030 |
| 3 positions | 11,965 | 11,401 | 10,917 |
| 4 positions | 13,540 | 13,008 | 12,524 |
| Weight load instructions | 192 | 128 | 128 |
| Weight bytes requested across lanes | 86,016 | 98,304 | 98,304 |
| Byte permutations | 1,536 | 1,536 | 1,536 |

The checker follows the compiled branches of `native_gu_fused_kernel<23,256,false,false,false>` from entry to exit. It counts four waves, a 2,048-wide input, 32 gate and up pairs, 576 activation words per position, four passes and two iterations per lane. The table assumes a nonzero maximum in each active output group. If every maximum is zero the quantizer skips 22 instructions per participating wave in every build. The CSV includes that path. The alternative 80-item path and other formats keep their original readers.

Counts include staging, arithmetic, synchronization and stores. A wave instruction can run under a partial mask. A wait can complete immediately. The 64 rows cover the same 69,632 distinct weight bytes in all builds. Repeated header reads across lanes mean that the sum of requested bytes cannot predict cache or HBM traffic.

| Whole compiled kernel | fold257 | read299 | iq299 |
|---|---:|---:|---:|
| Code bytes | 25,980 | 25,608 | 25,120 |
| Static instructions | 4,060 | 3,991 | 3,932 |
| Vector registers used / allocated per lane | 79 / 80 | 80 / 80 | 82 / 84 |
| Scalar registers used | 60 | 60 | 60 |
| Fixed shared bytes | 1,024 | 1,024 | 1,024 |
| Spills / private bytes | 0 / 0 | 0 / 0 | 0 / 0 |

## One verification window

The [synthetic device test](qwen4-probe309.md) adds an original 0067 control to the three IQ4_XS builds and compares their Q8_1 output bytes over six windows.

A position here is a row of activations for a selected expert. One conversation can supply several positions while verifying proposals. These scenarios give no concurrent throughput result. The [Pro VII profile](report-qwen4-gfx906.md#where-the-time-goes-internal-profiler) recorded rounded mean distinct expert counts. The [bounds](data/qwen4-iq299-groups.csv) assume that all eight selections per position use this kernel. They cover possible group sizes at each reported mean.

| Width | Mean distinct experts | Fewer wave instructions with read299 | Fewer with iq299 |
|---:|---:|---:|---:|
| 1 | 8.0 | 6.58% | 12.23% |
| 2 | 12.7 | 6.38% | 11.78% |
| 3 | 17.0 | 6.09–6.27% | 11.31–11.53% |
| 4 | 20.1 | 5.84–6.15% | 10.91–11.25% |
| 4 | 20.6 | 5.88–6.18% | 10.99–11.31% |

Both columns compare active blocks with fold257. The [down projection](qwen4-batch298.md) runs separately. The historical 4.24 ms for all resident experts at width four includes both stages. Neither set of percentages can be applied directly to that time or to session throughput.

## Reproduce and reverse

The separate [HIP module check](gfx906-occupancy300.md) includes the 9,216 dynamic LDS bytes when comparing the three gate/up builds.

Use the [pinned Strata checkout and offline LLVM inputs](qwen4-fold257.md#reproduce-and-reverse). The script applies 257 then 299 on top of 0067 in a temporary directory, verifies each reversal and checks the published tables. The last command builds four HIP objects from the cached packages.

```sh
python3 -B tools/qwen4_iq299.py
python3 -B tools/qwen4_iq299.py --strata "$strata"
python3 -B tools/qwen4_iq299.py --strata "$strata" --inputs "$inputs" --clang "$clangxx" --sanitize
```

The CPU replay compares the extracted readers with a scalar reference. It models the AMD instruction in C++ and checks 262,144 rotated byte pairs, all 63,488 finite binary16 headers, all 64 scale codes at every offset, 507,904 decoded segments and 2,031,616 FP32 partials. All matched bitwise. Eight deliberate errors failed. AddressSanitizer and UndefinedBehaviorSanitizer passed. The disabled HIP object matched fold257 byte for byte. The two trials retained the host code, 11 constant tables and 886 other kernels after checking 504 table offsets in 153 relocated kernels.

For hardware testing, enable `STRATA_TEST_FOLD257=1` in all three builds of `iq_kernels.cu`. Set `STRATA_TEST_IQ299` to 0, 1 or 2 for the respective columns. Keep `STRATA_EXP_MODE=8` and the model, window, expert placement and sampling fixed. Verify actual dispatch and compare complete windows, tool calls, coding outputs and tests before timing. Bracket each trial with the control, reverse the trial order on the repeat and record single-session decode, TTFT, wall time, GPU Wh and joules per output token. Keep concurrent tests separate. To roll back, select the control build or reverse 299 then 257 with `git apply -R` and rebuild. The packaged series is unchanged.
