# Maya XS single-token IQ1_S on AVX2

**Keep this experiment off by default.** The [patch](../tools/maya_iq1_single.patch) reduces the number of 256-bit `vpmaddwd` instructions per 256 weights from eight to one. The emulated and [native Linux AVX2 kernels](https://github.com/labteral/gfx906-stack/actions/runs/52437405231) matched all 79,832 single-token FP32 results bit for bit. Broadwell timing and end-to-end effects remain unverified.

[Modeled Broadwell loop costs](maya-iq1-mca.md) · [Isolated SIMD delta and worker checks](maya-iq1-bench.md)

## Why this path

The [paired Q8 reader](maya-pair248.md) keeps the 50-byte IQ1_S blocks and rearranges the input so adjacent chunks share a scale vector. It leaves separate rounding modes on the original code.

The later [static copy experiment](maya-copies231.md#reading-the-copy-with-avx2) reuses the bounded pair reduction and takes the grid lookup out of the inner loop for selected matrices. It costs 40% more bytes per copied matrix.

In the [reuse census](data/maya-reuse.csv), summing `n1` and `groups` for `held,rank131` on the CPU gives **404,882 / 412,649 = 98.12%**. This is a modeled split across mixed prompt and decode windows. It measures group multiplicity. It cannot establish the fraction of CPU time spent here.

Gate and up each use 2,304 rows of 20 IQ1_S blocks. In the 276,597 singleton groups with IQ1_S down, another 5,120 rows of nine blocks qualify. The 128,285 other singleton groups use IQ2_XXS down. Assuming every eligible call takes Maya's AVX2 rows, that gives `404882 × 2 × 2304 × 20 + 276597 × 5120 × 9 = 50,059,514,880` IQ1_S block evaluations on the held windows. The change saves no weight bytes.

The [earlier CPU probes](report-maya-gfx906.md#cpu-and-pcie-probes-2026-12-26) and [kernel comparisons](report-maya-gfx906.md#cpu-kernels-cache-reuse-and-draft-confidence) give three reasons to focus on the integer dot product.

- The report records zero wins in 54 trials for three compressed lookup tables. This patch keeps the original 16 KiB grid, index generation and loads.
- Recomputing [experiment 86](data/maya-iq1.csv) against the faster adjacent controls gives 2, 0, 3, 3, 5 and 2 wins out of nine at nine blocks and 3, 0, 2, 4, 4 and 3 at 20 blocks. The [generator](../tools/maya_iq1.py) orders them as fixed length, gather, prefetch, shorter segments, two-way unrolling and tree reduction. None won a majority at both lengths.
- All four [compiler variants](data/maya-compilers.csv) had negative single-token medians at both lengths. The queued input quantization run in experiment 98 also failed quality. Experiments 134 and 137 cover scheduling separately. This patch leaves the build policy, quantizers and worker jobs alone.

## Arithmetic and dispatch

Maya revision `51748ca0ee993e970e7dd15f06bbac624531e102` dispatches through `iq1s_rows_n` in `src/ds4/ds4_iq_cpu.cpp`. Only a build with `-DDS4_TEST_IQ1_SINGLE=1` and a call with `nt == 1` selects the new form. A final one-token pass in a longer call keeps the old form. The existing ISA selection and ggml startup check remain in place.

Each of eight 32-byte chunks has one odd scale from 1 through 15. Both versions use `vpsignb` first. In particular, negating −128 still produces −128. The original forms adjacent byte sums, then scales and widens four bytes at a time with `vpmaddwd`.

The candidate copies each scale into unsigned bytes with two shuffle masks and the existing dword broadcasts. It uses that scale in `vpmaddubsw` instead of one. Each signed pair now lies in [−3,840, 3,810], so the instruction cannot saturate. Summing the same pair position across all eight chunks with `vpaddw` stays in **[−30,720, 30,480]**, including every partial sum. One `vpmaddwd` with ones then adds neighboring pairs into the original eight int32 lanes. No contribution crosses a lane or a block.

The signed delta scales and Q8 block sums stay separate. The candidate selects the existing fused or separately rounded delta update once per call. This keeps the mode branch out of the block loop, where Apple Clang 15 otherwise spilled grid loads. The final delta mode, block order, vector FMAs and horizontal sum are unchanged. Each new specialization has its own thread-local pair-sum buffer.

## Verifying which kernel ran

[Worker checks and CPU timing procedure](maya-iq1-bench.md) · [End-to-end CPU projection comparison](maya-cpu-offline.md#checking-the-single-token-dispatch)

A build flag alone cannot establish that the engine took the new branch. Maya can choose the native library, a VNNI kernel or the AVX2 rows. The comparison build counts the actual calls to the candidate after selection. A fallback-only result provides no AVX2 performance evidence.

## Static x86 evidence

The [runner](../tools/maya_iq1_single.py) cross-compiled the extracted functions at `-O3 -march=broadwell -fno-fast-math -ffp-contract=off`. These counts cover a straight-line block loop through its back edge in MinGW GCC 16.2.0 assembly. The separate index loop, row setup and final reduction are excluded.

| Delta update | Original instructions | Candidate instructions | Original with memory operand | Candidate with memory operand |
|---|---:|---:|---:|---:|
| Fused | 153 | 143 | 79 | 81 |
| Separate multiply and add | 155 | 145 | 81 | 83 |

Both GCC and Apple Clang 15 emitted eight YMM `vpmaddubsw` and one YMM `vpmaddwd` per candidate block. GCC emits both original mode loops in one function, so the function totals are doubled there. The 128-bit delta multiply-add is excluded. The two extra mask operands, the final widening dependency, code size and unchanged grid loads can offset the instruction savings. These cross-builds use different ABIs from the target Linux GCC build. Instruction counts give no measured speedup.

## Correctness checks

The [C++20 test](../tools/maya_iq1_single.cpp) calls the original, patched-disabled and patched-enabled dispatchers on generated inputs. All three use Maya's actual row functions and `ggml-common.h`. An independent scalar decoder reconstructs grid indices, computes delta directly from Q8 bytes, reproduces the FP32 addition order and checks the output bits and surrounding guards. The [portable intrinsic definitions](../tools/maya_iq1_single_emu.hpp) also check the widening count and all eight pre-FMA integer lanes against the original.

| [arm64 results](data/maya-iq1-single.csv) | Fixtures | FP32 outputs | Eight-lane block results | Mismatches |
|---|---:|---:|---:|---:|
| Single token | 19 | 79,832 | 547,408 | 0 |
| Longer calls | 14 | 3,980 | 51,288 | 0 |

Counts include all four `g_iq1_fma` modes once per output. The last two CSV columns count outputs that change **between modes** 0 and 1 or 0 and 2 in the scalar reference. A subnormal fixture distinguishes final rounding. Coverage includes both full XS matrix shapes, 64-row bands with padding, empty ranges, segment boundaries, Maya's startup shapes, all 65,536 high words, all 2,048 grid indices at every position and both signed-word accumulation limits. The fixtures do not load a model or call the ggml quantizer.

The arm64 run passed AddressSanitizer and UndefinedBehaviorSanitizer. Separate negative controls in temporary copies caught a bypassed candidate, a wrong high shuffle mask and accidental use on a five-token tail. The native harness linked for x86-64 macOS and Windows. Only the Linux x86-64 build ran natively. It passed the CPU feature check and matched the emulated CSV, including the 3,980 multi-token outputs.

## Reproduce offline

Use Python 3.10+, Git and a C++20 GCC or Clang compiler. Set `MAYA` to a local repository containing the pinned object or an export with the same two source files. The local tests used a source export. The runner verifies SHA-256 digests, applies and reverses the patch in a temporary directory, checks byte-exact restoration and compares stdout with the saved CSV. It never fetches a dependency.

```sh
python3 -B tools/maya_iq1_single.py --maya "$MAYA"
CXX=clang++ python3 -B tools/maya_iq1_single.py --maya "$MAYA" --sanitize
```

On an arm64 Mac with the two cross-compilers installed, the optional assembly probes are compile-only.

```sh
python3 -B tools/maya_iq1_single.py --maya "$MAYA" \
  --cross 'clang++ -arch x86_64' --cross x86_64-w64-mingw32-g++
```

On x86-64 the default command also builds a native executable. It checks CPUID and XCR0 for AVX2, FMA, F16C and OS support for YMM state. The `tools/check.sh --patches` job runs both tests when the hardware permits and reports any native skip. The strict option fails on a skipped native run.

```sh
python3 -B tools/maya_iq1_single.py --maya "$w" --require-native
```

Before enabling the patch, require native parity and Maya's own ggml checks on the target build. Then bracket each candidate with two controls on identical inputs at nine and 20 blocks, first on one worker and then on 15 with 64-row jobs. Check control drift, compare against the faster control and verify fixed-placement task outputs separately. Omit the define and rebuild to disable the variant.
