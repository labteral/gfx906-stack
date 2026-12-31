# DeepSeek XS · Faster Q8_K input conversion on the CPU

**31 December 2026 · Experiments 311 and 314.** An [early Linux check](https://github.com/labteral/gfx906-stack/actions/runs/52868916993) caught a one-byte discrepancy in the opt-in Q8_K conversion. The revised patch checks how the linked ggml library rounds products before selecting a SIMD routine. Leave it off pending target checks. The Radeon VII session results remain unchanged.

## Matching the linked library

The [Linux x86-64 rerun](https://github.com/labteral/gfx906-stack/actions/runs/52882944291/job/163715859275) passed on GNU 15.2.0. The probe selected fused rounding and all 75,524 blocks matched the linked library. The check used synthetic inputs and included patch reversal.

The [ggml rounding helper](https://github.com/ggml-org/llama.cpp/blob/3cf03257f219afbe7334045ff7c6a06ac68c627d/ggml/src/ggml-quants.c#L621-L626) adds 12,582,912 to the scaled input and extracts the low bits. A compiler can fuse that addition with the multiplication. In block 419 at byte 79, the exact product of the float operands is about 70.500003. Rounding the product to float first yields 70.5 and then 70 under ties to even. Fusing the two operations yields 71. Rebuilding the original experiment with Apple Clang and `CFLAGS=-ffp-contract=fast` reproduced the same first failing block, offset and byte.

On the first eligible call, the [patch](../tools/maya-quant311.patch) compares four generated blocks against the linked library. The probes vary the position and sign of the peak. The separate path rounds a float product. The fused path uses a vector multiply-add with ggml's bias and subtracts the integer bit pattern of that bias. Exactly one path must reproduce every scale, byte and group sum. A mixed or unrecognized result keeps the original implementation. Each subsequent call still checks the rounding environment. No compiler flag for the deployed model needs to change.

On the M1 Max, two builds of the C library selected the expected routines. Each passed **75,524 blocks** against its own reference. The test also compared both SIMD paths with independent scalar calculations on 19,334,144 values. The scalar calculations disagreed on 4 of 2,097,152 random inputs and on 64,858 values across the entire suite, which deliberately includes rounding boundaries. This distribution cannot estimate a model's error rate. The [whole CPU call matrix](maya-quant312.md) passed 36 configurations and 42,819,584 reference bytes per build. Neither build ran a model. This optional change came after the archived agent sessions.

![Measured Q8_K conversion times for two builds on one M1 Max CPU thread](img/maya-round314.svg)

| Apple Clang 15 C flags | ggml µs | Matched NEON µs | Median paired speedup | Faster pairs across all sizes |
|---|---:|---:|---:|---:|
| `-ffp-contract=off` | 7.580 | 0.911 | 8.32× | 96/96 |
| `-ffp-contract=fast` | 7.484 | 0.818 | 9.14× | 96/96 |

Times are medians for 5,120 values after calibration. Each row compares two paths within one build. Switching between builds can change quantized values. The speedups cover only conversion on one CPU thread. [By size](data/maya-round314.csv) · [Separate samples](data/maya-round314-separate.csv) · [Fused samples](data/maya-round314-fused.csv)

## Original measurement

On the [first M1 Max build](https://github.com/labteral/gfx906-stack/tree/cf5ff650fb9bafd783331a0fd57ad8e27c8a46a6), converting 5,120 synthetic values took **0.910 µs** with NEON and **7.583 µs** with ggml. That build rounded the product separately. The following chart preserves those measurements.

![Median conversion time for six row sizes on an Apple M1 Max](img/maya-quant311.svg)

**Follow-up.** The [full CPU expert calls](maya-quant312.md) gained 0.31–1.63% in seven stable cases on the same host. Five more had high variation. The option remains off.

[Summary](data/maya-quant311.csv) · [All 192 timings](data/maya-quant311-cpu.csv) · [Linux links](data/maya-quant311-linux.csv) · [Patch](../tools/maya-quant311.patch) · [Harness](../tools/maya_quant311.cpp) · [Reproduction script](../tools/maya_quant311.py)

## What it changes

The CPU converts activations before multiplying them by expert weights. A full input uses 20 blocks of 256 floats. The down projection uses nine. Workers can also receive smaller slices. The [original Maya entry point](https://github.com/mw00/project-maya/blob/51748ca0ee993e970e7dd15f06bbac624531e102/src/ds4/ds4_iq_cpu.cpp#L1869-L1874) calls ggml through the native expert interface. Both pinned CPU implementations forward Q8_K to the [reference loop](https://github.com/ggml-org/llama.cpp/blob/3cf03257f219afbe7334045ff7c6a06ac68c627d/ggml/src/ggml-quants.c#L2768-L2803).

The patch finds positive and negative peaks in parallel using integer comparisons on IEEE-754 bits. When magnitudes tie it uses the sign of the first maximum, just as ggml does. It uses the same single-precision scale and the selected rounding routine, packs the bytes in input order and sums each group of 16. The AVX2 path adds a bias of 128 for unsigned byte sums and subtracts 2,048 per group. No weights, routing, KV cache or sampling settings change.

Only complete Q8_K blocks up to 5,120 values with properly aligned output are eligible. The original implementation handles other formats, other rounding modes, zero blocks, nonfinite peaks and magnitudes outside [2⁻¹¹⁹, 2¹¹⁹]. Zero blocks inherit the selected ggml behavior. [Experiment 310](maya-zero310.md) fixes the stale sums independently. On x86-64, Maya must detect AVX2, FMA and OS support for the vector state. The patch rejects fast-math builds.

## Evidence and limits

* The native NEON test compared 75,524 blocks byte for byte, including 65,280 opposite-sign ties and 390,144 values at or adjacent to rounding midpoints. It checked 2,560 fallback cases, mixed rows up through 21 blocks, Q8_0 passthrough, guard regions and a change of rounding mode. The test also passed with AddressSanitizer and UndefinedBehaviorSanitizer on the harness and patched Maya source.
* With the switch off and on, both before and after the zero-block fix, 870 clean blocks and 222,720 FP32 projection outputs matched across all four runs. Each snapshot contains 1,144,920 bytes. Inputs cover one and four positions in a single window. These are CPU fixtures.
* Apple Clang 15.0.0 built the release harness at `-O3`. Each size used 64 recurring synthetic rows, two warm-up pairs and 16 measured pairs in alternating order. The baseline uses the original wrapper body. Both arms include dispatch and use separate output buffers, checked after each pair. The chart reports median times and the median of within-pair ratios. All 96 pairs favored NEON. These are warm single-thread measurements with no model or concurrent sessions.
* Clang 23.1.8 linked the full Linux x86-64 CLI for Broadwell with 95 original objects and one recompiled unit. The revised binary grew by 7,128 bytes. All 33 HIP images and 4,172 kernel descriptors were unchanged. The default object matched the original byte for byte. Reversing the patch restored the original object and executable. This link check never ran that executable.

**How much could this help a session?** At unchanged tokens per round, [the passing A1 agent and B1 coding sessions](maya-rounds142.md) need to save about 32.65 and 29.10 ms per round to reach 30 tok/s. Even eliminating the conversion completely could save only the part that delays the next step. Measure that part on the Xeon before prioritizing it over the expert matrix products. The M1 figures provide no estimate of Radeon VII throughput, first-token latency, task time or energy.

## Reproduce and reverse

Use the [pinned repositories and Linux build inputs](maya-pair248.md#linux-build). The host test makes temporary copies. It needs CMake, a C++20 compiler and either AArch64 NEON or AVX2 with FMA. Omit `--time` for correctness checks alone. The raw series stays separate from the published Apple measurement.

```sh
set -e
python3 -B tools/maya_quant311.py | cmp - docs/data/maya-quant311.csv
python3 -B tools/maya_quant311.py --rounding-table | cmp - docs/data/maya-round314.csv
python3 -B tools/maya_quant311.py --maya "$maya" --llama "$llama" --require-native --time > "$out/local311.csv"
python3 -B tools/maya_quant311.py --summary "$out/local311.csv"
python3 -B tools/maya_quant311.py --linux --maya "$maya" --llama "$llama" \
  --inputs "$inputs" --link-inputs "$link_inputs" --clang "$clangxx" > "$out/linux311.csv"
cmp "$out/linux311.csv" docs/data/maya-quant311-linux.csv
```

To reproduce the two C library builds on the M1 Max, use the commands below. The mode assertion checks the result of calibration. It never forces a rounding path. Other compilers may choose separate operations even when contraction is allowed.

```sh
set -e
CFLAGS=-ffp-contract=off python3 -B tools/maya_quant311.py --maya "$maya" --llama "$llama" \
  --expect-rounding separate --time > "$out/separate314.csv"
CFLAGS=-ffp-contract=fast python3 -B tools/maya_quant311.py --maya "$maya" --llama "$llama" \
  --expect-rounding fused --time > "$out/fused314.csv"
for flag in off fast; do
  CFLAGS="-ffp-contract=$flag" python3 -B tools/maya_quant312.py --maya "$maya" --llama "$llama" --matrix
done
```

In a disposable Maya checkout, apply `tools/maya-quant311.patch` at its root. Compile `src/ds4/ds4_iq_cpu.cpp` with `-DDS4_TEST_QUANT311=1`. The process must also start with `DS4_TEST_QUANT311=1`. Leave it unset and restart for the original path. To remove the change, reverse the patch with `git apply -R`, remove the definition and rebuild, or select the original binary. No default profile enables it.

Before considering deployment, compare identical CPU snapshots on the Xeon, then alternate control and trial in isolated A1 and B1 runs. Verify tool use and all four A1 turns, all five B1 turns, exact files and tests. Record first-token latency, task duration, decode, joules per token and energy per completed task. Keep failures and concurrent throughput separate.
