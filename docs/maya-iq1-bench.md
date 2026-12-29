# Maya IQ1_S single-token CPU microbenchmark

The [runner](../tools/maya_iq1_bench.py) tests the [scaled-pair patch](maya-iq1-single.md) against the original Maya dispatcher. **Timing requires `--run-native`.** No native measurements are available yet.

Use Python 3.10+, Git and a C++20 compiler with threads and barriers. Set `MAYA` to a local repository containing `51748ca0ee993e970e7dd15f06bbac624531e102` or the matching source export. The [existing helper](../tools/maya_iq1_single.py) verifies the two source hashes and applies and reverses the patch in a temporary directory. Nothing is fetched.

## Offline checks

```sh
python3 -B tools/maya_iq1_bench.py --maya "$MAYA" --check
python3 -B tools/maya_iq1_bench.py --maya "$MAYA" --check --workers 15
python3 -B tools/maya_iq1_bench.py --maya "$MAYA" --cross 'clang++ -arch x86_64'
```

The default check uses two passes per leg and no clock. It serializes calls into the scalar emulator because its counters are shared. Both worker counts passed on arm64. On x86-64 the same command also checks the actual unlocked AVX2 workers if CPUID and XCR0 allow them. An unsupported CPU reports a skip. The untimed build cannot enter the timing loop. Injecting a wrong last output into a temporary copy failed the run with empty stdout. Synthetic brackets checked the noise rules. Apple Clang and MinGW GCC compiled x86-64 objects without executing them. The cross-compile example uses macOS.

## After migration

On an idle Linux x86-64 host, choose allowed CPU lists `ONE` and `FIFTEEN` with one logical CPU per physical core in the same NUMA node. Use the same compiler and placement throughout. The workers inherit the process mask. They can migrate within it.

```sh
set -e
export CXX=g++
python3 -B tools/maya_iq1_single.py --maya "$MAYA" --require-native >/dev/null
taskset -c "$ONE" python3 -B tools/maya_iq1_bench.py --maya "$MAYA" --run-native --workers 1 > iq1-one.csv
taskset -c "$FIFTEEN" python3 -B tools/maya_iq1_bench.py --maya "$MAYA" --run-native --workers 15 > iq1-fifteen.csv
```

Stop if native parity fails. The benchmark checks AVX2, FMA, F16C and OS YMM support before entering the kernels. The [C++ harness](../tools/maya_iq1_bench.cpp) uses one persistent team including the caller. Mode 3 selects both scalar FMAs. Each worker takes a first 64-row job, then draws from a shared queue spanning 32 complete matrix passes.

| IQ1_S projection | Blocks per row | Rows | Jobs per pass |
|---|---:|---:|---:|
| Down | 9 | 5,120 | 80 |
| Gate or up | 20 | 2,304 | 36 |

Hot repeats one generated weight matrix and activation. Rotating visits 32 distinct pairs in the same order each leg. Weight footprints are 2,304,000 and 73,728,000 bytes respectively. Cache residency is unmeasured.

Each case warms up with one control–candidate–control bracket, then records nine. CSV times are wall nanoseconds per entire leg including dispatch and synchronization. Input generation, output poisoning and bitwise checks against the scalar reference are outside the clock. Each pass has separate output space. Any mismatch or malformed series fails the command before the runner publishes CSV.

The last four CSV fields summarize each case across nine rounds. Spread is the larger of `100 × (max/min − 1)` over all 18 controls and over all nine candidates. Above 3% the verdict is `inconclusive_noise` and gain is blank. Keep all samples. A win beats both adjacent controls. `faster` requires at least seven wins and a median of `100 × (min(before, after)/scaled − 1)` above 3%. Otherwise a stable case gets `no_clear_win`. Evaluate each shape, buffer pattern and worker count separately. These timings exclude quantization, routing and the rest of the model.
