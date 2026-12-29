# Schedule the next ready CPU expert

**Experiment 169 · DeepSeek V4.1 Flash 1214 Maya-XS · Offline, 29 December 2026.** The CPU pool already lets an idle worker claim the next job. A worker can still take a job for an expert that has yet to finish its input computation. If the first expert is slow, all the other workers can end up waiting for it while independent output work is ready.

The [optional queue patch](../tools/maya-queue169.patch) lets those workers take the first ready expert instead. This is a scheduling hypothesis for a single session. It keeps the same 15 workers, expert placement, weights, quantization and final addition order.

![Historical batch sizes and a synthetic held-producer test on separate axes](img/maya-ready169.svg)

## How often is there a choice?

The [CPU group comparison](maya-sample150.md#experiment-176--does-the-wait-cluster-on-busy-cpu-layers) gives the expected distribution by width and the commands for checking actual exposed wait after migration.

The [batch census](data/maya-ready169.csv) replays rank 131 on the held half of the [same route archive](maya-reuse.md). It groups CPU picks by expert and divides groups at the engine limit of eight slots. This replay mixes prompt and generation. Its 1,815 windows cover 6,255 rows across 40 trunk layers. The [auditor](../tools/maya_ready169.py) verifies the totals against the published layer and multiplicity tables.

| CPU entries in one layer and window | Layer and window pairs |
|---|---:|
| None | 416 |
| One | 6,107 |
| Two | 6,432 |
| Three | 9,708 |
| Four to six | 28,340 |
| Seven or more | 21,597 |

Assuming one batch per layer and window, 66,077 of 72,600 have at least two entries. They contain 406,542 of the 412,649 CPU entries. In 61,095 of these batches (92.5%) every entry serves one row. The original longest-first ordering can do little to distinguish those entries. Runtime eligibility, publication order and stall frequency remain unknown. A batch that qualifies can still finish entirely in the original order.

## How it works

The original flow queues 36 gate/up bands, a hidden quantization job and 80 down bands per entry. Each band covers 64 output rows. The [worker pool](https://github.com/mw00/project-maya/blob/51748ca0ee993e970e7dd15f06bbac624531e102/src/ds4/ds4_pool.hpp) assigns the next unclaimed job through an atomic counter. The original down jobs are bound to particular entries when issued.

The candidate keeps the gate/up order. The worker completing an entry's last band acquires the preceding writes and quantizes the complete hidden vector. It publishes the logical entry number plus one in the first empty slot of the existing counter array. Each slot is assigned once with a release compare-and-swap. A down worker acquires the number and keeps its original band index. The routine maps that entry back to the existing output slots. Every producer ticket precedes the consumers. No additional thread or weight buffer is needed.

This removes one pool job per eligible entry (117 to 116, excluding input quantization). Publishing can require up to `n(n+1)/2` slot probes over `n` entries. It can reduce locality or delay an expensive entry. The [256-row producer](maya-cpu-offline.md) changes the producer granularity and must be tested separately.

## What the tests establish

The [stress test](../tools/maya_queue169.cpp) holds one gate/up callback until the other workers have exhausted available work and reached dependency waits. With six entries and the first one delayed, the control completes zero down bands before release. The candidate completes 400. Delaying the last entry gives 400 in both schedules. The [five results](data/maya-queue169.csv) measure work completed before the artificial hold ends. They provide no timing or incidence estimate.

* The optimized host fixture, ASan plus UBSan and ThreadSanitizer passed 112 active and 13 fallback cases each. Tests include simultaneous publishers, 128 entries, wrong model shapes, multiple devices, multiple sequences, a smaller pool, malformed flags and disabled flow. The ThreadSanitizer fixture backs off for 10 µs on spin loops to avoid starving a producer.
* A [native CPU build](data/maya-queue169-native.csv) ran the actual Maya IQ projections and ggml quantizer with synthetic weights, IQ1_S gate/up and both IQ1_S and IQ2_XXS down. Four entries per case, three width patterns, three worker counts and two input modes gave 36 comparisons. Exactly 12 used the new queue with 15 workers. Those 12 covered 880,640 FP32 output values. All 2,641,920 values across the active and fallback cases matched bit for bit, as did the hidden buffers and quantized bytes. The local ARM build exercises the portable implementation. Its timings would not establish Xeon performance.
* The [diagnostic reader](../tools/maya_queue169.py) checks for gaps, impossible counts, a change of mode and discrepancies in the independent flow checks. The counters observe ticket assignment after the pool returns. They do not measure worker idle time or prove a speedup.

## Reproduce offline

Use the [pinned repositories](maya-pilot.md). The default census check uses only aggregate data. The local replay additionally accepts `--trace` with the original archive. Keep the archive private.

```sh
python3 -B tools/maya_ready169.py
python3 -B tools/maya_queue169_test.py
python3 -B tools/maya_queue169.py --maya "$maya"
python3 -B tools/maya_queue169.py --maya "$maya" --native "$llama"
python3 -B tools/maya_queue169.py --maya "$maya" --sanitize address,undefined --cxx "$clang"
python3 -B tools/maya_queue169.py --maya "$maya" --sanitize thread --cxx "$clang"
```

The [Linux link check](maya-linux.md) rebuilt the model object with the queue and linked a 57,167,592-byte executable. Its [33 GPU images](data/maya-queue169-linux.csv) match the reference byte for byte. The check inspects the executable without running it.

```sh
python3 -B tools/maya_linux.py --maya "$maya" --llama "$llama" \
  --inputs "$inputs" --link-inputs "$link" --clang "$clang" --queue169 > queue169.csv
cmp queue169.csv docs/data/maya-queue169-linux.csv
```

## Reversible hardware test

Prepare `--trial queue169` using the [pilot tool](maya-pilot.md). Only `DS4_TEST_QUEUE169=1` enables the candidate. Keep `DS4_CPU_FLOW=1`, 15 workers including the caller in one pool, 64-row bands in both projections, the same rank 131 coefficients and the same memory budget. The candidate requires the 40-layer XS shape with 5,120 inputs, 2,304 hidden values and three MTP layers on one device with one sequence. The original code handles ineligible batches and all other expert paths.

1. For a diagnostic run, set `DS4_TEST_QUEUE169_AUDIT=1` and `DS4_CPU_FLOW_CHECK=1` in both arms. Read each complete process log, including startup. The independent flow check recomputes the original output. Require zero differences.
2. The first eligible batch and every 256th one report cumulative totals. `changed` counts batches with a different logical entry order, `moved` counts positions that changed and `first` counts batches in which the first entry changed. Up to 255 batches can follow the last marker. Controls must report zeros for all three counts.
3. Before timing, **unset** `DS4_CPU_FLOW_CHECK`. Its mere presence activates the extra work. Set `DS4_TEST_QUEUE169_AUDIT=0`. Compare fresh processes with `DS4_TEST_QUEUE169=0`, `1`, `0`. Use the same executable for all three. Check [startup](maya-startup155.md), exact files, tools and all turns on A1 and B1 separately. Compare the [matched requests](maya-requests164.md), TTFT, wall time, GPU Wh and joules per output token. Record system energy separately if available because this changes CPU work.
4. Unset the trial and audit switches and restore the original executable for rollback.

```sh
python3 -B tools/maya_queue169.py --log "$before" --active 0 --check-flow
python3 -B tools/maya_queue169.py --log "$trial" --active 1 --check-flow
python3 -B tools/maya_queue169.py --log "$after" --active 0 --check-flow
```

Hardware timing, energy, real scheduling order and end-to-end quality are pending.
