# Pair two output jobs when the CPU has enough independent experts

**Experiment 179 · DeepSeek V4.1 Flash 1214 Maya-XS · Offline, 29 December 2026.** The 15 workers already share one queue. The [optional change](../tools/maya-pair179.patch) lets a worker claim two adjacent 64-row output bands at once. The last expert keeps all 80 jobs independent so an idle worker can still help finish the batch. Each band calls the original projection function. Weights, quantization, placement and output order stay fixed.

## Where the change applies

A job is one successful claim from the worker pool. A worker can take many jobs in one layer. Each job requires a shared counter update. Larger jobs reduce that cost but can leave workers idle when the last few jobs have different costs. This experiment targets that tradeoff independently of the [ready queue](maya-queue169.md) and [input grouping](maya-cpu-offline.md).

| One layer with seven qualifying experts | Original jobs | Paired jobs |
|---|---:|---:|
| Gate and up projections | 252 | 252 |
| Hidden quantization | 7 | 7 |
| First six output projections | 480 | 240 |
| Last output projection | 80 | 80 |
| Total excluding input quantization | 819 | 579 |

The selector requires one session, one device, one pool of 15 workers including the caller, a 40-layer trunk with three draft layers, 5,120 input and 2,304 hidden features, and 64-row bands. Gate and up weights are IQ1_S. The down projection can use IQ1_S or IQ2_XXS. There must be at least seven ordered, distinct experts in the RAM copy table, each serving one position. An external source, expert store, explicit lookahead order, repeated expert or a multi-position entry keeps the original schedule.

![Potential decrease in CPU jobs by width with count of qualifying visits](img/maya-pair179.svg)

The [public counts](data/maya-pair179.csv) come from the same held [rank 131 replay](maya-queue169.md). Of 72,600 layer visits, 21,597 have at least seven CPU experts. In 19,774 of those, each serves one position. These visits contain 201,340 experts. Pairing would remove at most 40 × (201,340 − 19,774) = **7,262,640 of 48,279,933** expert jobs. This assumes every other selector condition holds. The trace mixes prompt processing and generation and cannot verify live residence or time spent waiting. The largest share is at width six. The work per dot product and the number of bytes of weights read by the arithmetic remain unchanged.

## Independent checks

The [runner](../tools/maya_pair179.py) extracts the original and modified CPU methods from pinned Maya, checks reversal and uses the original pool. The [fixture](../tools/maya_pair179.cpp) supplies generated weights and compares hidden values, quantized buffers, outputs and sentinels. Both serial and queued input quantization are covered.

| CPU check | Cases | Paired cases | FP32 outputs matching bit for bit | Jobs avoided in these cases |
|---|---:|---:|---:|---:|
| Synthetic operators | 148 | 100 | 18,165,760 | 124,800 |
| Maya IQ and GGML quantization, ARM64 | 22 | 16 | 1,136,640 | 6,720 |

The synthetic tests also trace the down-band indices per job and delay the first, middle or last producer. Cases with 128 entries stress the queue capacity. The synthetic fixture passed ASan/UBSan and ThreadSanitizer. Native paired cases account for 942,080 of the 1,136,640 output values. Tests use synthetic inputs throughout. A [linked Linux build](data/maya-pair179-linux.csv) kept all 33 GPU images identical. Both runtime switches and the audit message were present in the candidate only.

```sh
python3 -B tools/maya_pair179_counts.py
python3 -B tools/maya_pair179_test.py
python3 -B tools/maya_pair179.py --maya "$maya"
python3 -B tools/maya_pair179.py --maya "$maya" --native "$llama"
python3 -B tools/maya_pair179.py --maya "$maya" --cxx "$clang" --sanitize address,undefined
python3 -B tools/maya_pair179.py --maya "$maya" --cxx "$clang" --sanitize thread
python3 -B tools/maya_linux.py --maya "$maya" --llama "$llama" \
  --inputs "$inputs" --link-inputs "$link" --clang "$clang" --pair179 > pair179.csv
cmp pair179.csv docs/data/maya-pair179-linux.csv
```

With access to the original local route archive, `python3 -B tools/maya_pair179_counts.py --trace "$trace"` reconstructs the pairing counts and checks them against the public table and the [existing placement census](data/maya-ready169.csv).

## Test one session after migration

1. Measure [exposed CPU wait by width and CPU expert count](maya-sample150.md) first. If little time remains exposed on those visits, give the transfer or draft trials priority.
2. Prepare `--trial pair179` in an [isolated pilot](maya-pilot.md). Keep [both profile inputs](maya-static171.md), the CPU placement and `DS4_CPU_FLOW=1` fixed. Use the same binary in three fresh processes with `DS4_TEST_PAIR179=0`, `1`, `0`. During diagnostics only, set `DS4_TEST_PAIR179_AUDIT=1` and `DS4_CPU_FLOW_CHECK=1`. The audit reports eligible batches one and every 256 thereafter. Require zero differences and reject incomplete reports.
3. For timing, **unset** `DS4_CPU_FLOW_CHECK` entirely and disable the audit. Compare matching fixed prefixes, then complete A1 and B1 separately. Check exact edits, final files and tool calls even if prose generation is faster. Record [request medians, slow requests and aggregate rate](maya-requests164.md), TTFT, wall time, CPU time, GPU Wh and total system joules per output token. Test concurrent service separately.
4. To roll back, restore the original executable and environment. The standard build and service remain unchanged.

```sh
python3 -B tools/maya_pair179.py --log "$before" --control --check-flow
python3 -B tools/maya_pair179.py --log "$trial" --check-flow
python3 -B tools/maya_pair179.py --log "$after" --control --check-flow
```
