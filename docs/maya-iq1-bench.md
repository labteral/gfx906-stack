# Maya IQ1_S single-token CPU microbenchmark

By default the [runner](../tools/maya_iq1_bench.py) tests the [experiment 139 scaled-pair patch](maya-iq1-single.md) against the original Maya dispatcher. Add `--simd-delta` to compare 139 against 139 with just the delta conversion changed. **Timing requires `--run-native`.** No native measurements are available yet.

Use Python 3.10+, Git and a C++20 compiler with threads and barriers. Set `MAYA` to a local repository containing `51748ca0ee993e970e7dd15f06bbac624531e102` or the matching source export. The [existing helper](../tools/maya_iq1_single.py) verifies the two source hashes and applies and reverses the patch in a temporary directory. Nothing is fetched.

Use one of `--tile236`, `--line246` or `--pack237` to compare the original dispatcher with [transposed copies of 70, 64 or 62 bytes](maya-tile236.md). The 64-byte layout keeps the scales and signs in one aligned record. Conversion happens before timing. The cost of preparing each activation stays inside the benchmark.

## Offline checks

Run the [linked CPU comparison](maya-share253.md#linked-cpu-checks) as well for `stage251` and `share253`. That check includes the real Q8_K conversion and IQ2_XXS down projection with the complete CPU scheduler.

Use `--index259` for [direct indices](maya-pair248.md#direct-grid-indices), `--stage251` for the [previous Linux revision](maya-pair248.md#linux-build) or `--pair248` for the first pairing. Each compares the selected reader against the original dispatcher with the same unmodified weights. Each candidate column includes its input permutation and index pass. The worker fixture uses mode 3.

```sh
python3 -B tools/maya_iq1_bench.py --maya "$MAYA" --check
python3 -B tools/maya_iq1_bench.py --maya "$MAYA" --check --workers 15
python3 -B tools/maya_iq1_bench.py --maya "$MAYA" --cross 'clang++ -arch x86_64'
```

The default check uses two passes per leg and no clock. It serializes calls into the scalar emulator because its counters are shared. Both worker counts passed on arm64. On x86-64 the same command also checks the actual unlocked AVX2 workers if CPUID and XCR0 allow them. An unsupported CPU reports a skip. The untimed build cannot enter the timing loop. Injecting a wrong last output into a temporary copy failed the run with empty stdout. Synthetic brackets checked the noise rules. Apple Clang and MinGW GCC compiled x86-64 objects without executing them. The cross-compile example uses macOS.

## Isolating the SIMD delta conversion

Both controls use 139 with scaled pairs enabled. In a disposable copy the candidate converts the four identical correction lanes with `_mm_cvtepi32_ps(ps)` and takes the low float with `_mm_cvtss_f32`. The control extracts the low integer before converting it. The correction magnitude is at most `256 × 128 × 15 = 491520`, exactly representable in FP32. The fallback expression, accumulation order and mode 3 stay unchanged.

Run the untimed check locally or in native x86-64 CI from the repository root.

```sh
python3 -B tools/maya_iq1_bench.py --maya "$MAYA" --check --workers 15 --simd-delta
```

For native coverage require the message `Native AVX2 worker parity passed (workers=15, no timing)`. A skip or an emulation pass alone gives no native coverage. Each untimed job checks that all `64 × nb` blocks entered the expected conversion in the fused single-token specialization. Both legs also compare every FP32 output bitwise with the independent scalar decoder. On arm64, bypassing the SIMD branch and perturbing its result in separate temporary copies each failed with empty stdout. The timed builds omit the counters.

## After migration

The independent `--planes232` comparison uses the [two-bit CPU copy](maya-copies231.md#reading-the-copy-with-avx2) against original IQ1_S. Select it on the parity check and worker commands below. The candidate column is `planes232_ns`. This option and `--simd-delta` are mutually exclusive. The untimed `--sanitize` mode runs the worker checks with address and undefined behavior sanitizers.

On an idle Linux x86-64 host, choose allowed CPU lists `ONE` and `FIFTEEN` with one logical CPU per physical core in the same NUMA node. Use the same compiler and placement throughout. The workers inherit the process mask. They can migrate within it.

```sh
set -e
export CXX=g++
python3 -B tools/maya_iq1_single.py --maya "$MAYA" --require-native >/dev/null
taskset -c "$ONE" python3 -B tools/maya_iq1_bench.py --maya "$MAYA" --run-native --workers 1 > iq1-one.csv
taskset -c "$FIFTEEN" python3 -B tools/maya_iq1_bench.py --maya "$MAYA" --run-native --workers 15 > iq1-fifteen.csv
```

For the isolated comparison, add `--simd-delta` to the worker commands and use separate output files. The timing columns become `scaled_before_ns`, `scaled_simd_delta_ns` and `scaled_after_ns`. The default CSV schema is unchanged.

Stop if native parity fails. The benchmark checks AVX2, FMA, F16C and OS YMM support before entering the kernels. The [C++ harness](../tools/maya_iq1_bench.cpp) uses one persistent team including the caller. Mode 3 selects both scalar FMAs. Each worker takes a first 64-row job, then draws from a shared queue spanning 32 complete matrix passes.

| IQ1_S projection | Blocks per row | Rows | Jobs per pass |
|---|---:|---:|---:|
| Down | 9 | 5,120 | 80 |
| Gate or up | 20 | 2,304 | 36 |

Hot repeats one generated weight matrix and activation. Rotating visits 32 distinct pairs in the same order each leg. Weight footprints are 2,304,000 and 73,728,000 bytes respectively. Cache residency is unmeasured.

Each case warms up with one control–candidate–control bracket, then records nine. CSV times are wall nanoseconds per entire leg including dispatch and synchronization. Input generation, output poisoning and bitwise checks against the scalar reference are outside the clock. Each pass has separate output space. Any mismatch or malformed series fails the command before the runner publishes CSV.

The last four CSV fields summarize each case across nine rounds. Spread is the larger of `100 × (max/min − 1)` over all 18 controls and over all nine candidates. Above 3% the verdict is `inconclusive_noise` and gain is blank. Keep all samples. A win beats both adjacent controls. `faster` requires at least seven wins and a median of `100 × (min(before, after)/candidate − 1)` above 3%. Otherwise a stable case gets `no_clear_win`. Evaluate each shape, buffer pattern and worker count separately. These timings exclude quantization, routing and the rest of the model.
