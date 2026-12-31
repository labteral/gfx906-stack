# DeepSeek XS · How much faster is a full CPU expert call?

**31 December 2026 · Experiment 312.** [Converting 5,120 values to Q8_K](maya-quant311.md) was 8.33× faster on one Apple M1 Max thread. Including both expert projections, activation work and worker coordination reduced the observed throughput gain to **0.31–1.63%** in the seven stable cases. Five other cases had too much variation. None met the existing promotion rule. The optional switch stays off.

![Median times and bracketed throughput changes for full Maya CPU calls on Apple M1 Max](img/maya-quant312.svg)

**Rounding update.** These timings describe the [original experiment](https://github.com/labteral/gfx906-stack/tree/dfb554028907e56ab545edbe79e35f7a6486d3cb) on a build that rounds the product separately. After the [compiler compatibility fix](maya-quant311.md#matching-the-linked-library), all 36 correctness configurations passed on the M1 Max with separate and fused rounding, each against its own ggml control. The original timing series remains here for comparison.

[Summary](data/maya-quant312.csv) · [108 brackets](data/maya-quant312-cpu.csv) · [Harness](../tools/maya_quant312.cpp) · [Runner](../tools/maya_quant312.py) · [Negative tests](../tools/maya_quant312_test.py)

## What the timer includes

The test runs the public rank131 `cpu_experts_iq` function, its job distribution, native Maya and ggml arithmetic, synthetic weights and a pool of one or four CPU threads. The M1 Max uses the ggml row kernels in both arms. Only the Q8_K conversion changes. Apple Clang 15.0.0 compiled the release fixture. Each call processes one window. Four CPU threads serve the same window, and four weight banks rotate on successive calls. Neither setting represents concurrent clients.

* The [input patterns](maya-fan270.md) cover one expert, two or three experts on one input plus one expert on a second input, and a mixed case with four experts serving three inputs. Gate and up weights are IQ1_S. The down projection uses either IQ1_S or IQ2_XXS.
* Each distinct input needs 20 blocks and each expert-position pair needs another nine. For two inputs and three pairs this gives 67 blocks per call. A separate build counted every successful fast block. The test rejects an unexpected count, fallback, changed reader, duplicate bank, changed guard or mismatch in quantized values or outputs. No counter is present in the timed build.
* Across 36 correctness cases, 42,819,584 reference bytes matched the alternate paths. This includes four schedules, both down formats and one or four banks. It covers serial input conversion, conversion by queued jobs and block splitting with and without overlapping projection work.
* Each of 12 timing cases used nine control / trial / control brackets. Each batch ran 64 complete calls after warm-up, totaling **20,736 timed calls**. The meter excludes allocation, initialization, validation and snapshot I/O. It includes selecting the next bank. The chart shows median times across all 18 control batches and nine trial batches for each case.

## Why leave the switch off?

The candidate beat both controls in 103 of 108 brackets, counting all cases. The [existing rule](../tools/maya_iq1_bench.py) compares the trial with the faster control in each bracket and takes the median throughput change. It requires at least seven wins and more than 3% gain. A time range above 3% of the minimum in either arm suppresses the gain estimate. For the common two-plus-one layout with IQ1_S down and four workers, the median times were 1,797.37 and 1,783.79 µs. The paired gain was 0.694%.

The measured change is small relative to a whole CPU call. The Xeon has different vector kernels, memory bandwidth and scheduling. Test those paths directly. No model, GPU, A1 or B1 session ran here. No first-token latency, energy saving or change in tok/s follows from these data.

## Reproduce

Use the [pinned code](maya-pilot.md#prepare-offline) on a CPU with AArch64 NEON or AVX2 and FMA. Keep other work off the measured cores. The commands create disposable source trees. The first two only use the published data. The matrix checks correctness without collecting timings.

```sh
set -e
python3 -B tools/maya_quant312.py | cmp - docs/data/maya-quant312.csv
python3 -B tools/maya_quant312_test.py
python3 -B tools/maya_quant312.py --maya "$maya" --llama "$llama" --matrix
python3 -B tools/maya_quant312.py --maya "$maya" --llama "$llama" --time-suite > "$out/calls312.csv"
python3 -B tools/maya_quant312.py --summary "$out/calls312.csv"
```

On Linux, set affinity to the intended cores of one package. For example, use the [validated CPU set and RAPL package](maya-share253.md) to compare one layout with rotating weights. Omit `--rapl-zone` if the counter is unavailable. Package energy includes other activity on that CPU. It excludes the discrete Radeon and is distinct from energy at the wall.

```sh
taskset -c "$cpus" python3 -B tools/maya_quant312.py --maya "$maya" --llama "$llama" \
  --time --layout fan-21 --down 19 --workers 15 --banks 4 --passes 256 \
  --schedule serial --rapl-zone "$zone" > "$out/xeon312.csv"
python3 -B tools/maya_quant312.py --summary "$out/xeon312.csv"
```

The [pilot](maya-pilot.md) now accepts `--trial quant311`. Preparation and verification use a shared build for control, trial and control. Only `DS4_TEST_QUANT311` changes between launches. Leave it at zero to return to the original conversion and use the original executable for a full rollback. Keep the CPU checks, A1 tool and answer checks, B1 file and test checks, and any multi-client experiments separate.
