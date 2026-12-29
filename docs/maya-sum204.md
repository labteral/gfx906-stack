# Let CPU workers finish the weighted expert sum

**Experiment 204 · DeepSeek V4.1 Flash 1214 Maya-XS · Offline, 29 December 2026.** The [change](../tools/maya-sum204.patch) cut the median paired CPU time by 2.96% in a local test. It won only 371 of 720 pairs. Four of ten shapes got slower. The option stays off pending measurements on the Xeon with the Radeon VII.

![Per-shape paired changes in elapsed CPU time and separate replay counts of down jobs](img/maya-sum204.svg)

## What changes

The CPU normally writes a 5,120-float result for each expert assigned to RAM. After the worker pool finishes, the serving thread reads those rows in slot order and builds one weighted sum for each position. The trial gives a worker 64 consecutive output coordinates of **one position**. That worker waits for the existing quantization signal of each contributing expert, computes those coordinates into up to six local rows, then calls the same weighted sum in the same slot order. Longer groups start first. Workers write disjoint bands. Only after they join does the serving thread set the CPU flags. The release fence and sequence publication stay in place.

The trial needs a single device and session, one team of 15, one NUMA partition, the ordinary resident IQ path and 64-row bands. It applies to trunk windows of 2–6 positions with at least seven CPU experts, each used exactly once. It checks slot order, residency, geometry and formats at runtime. All six router choices, weights and projections per position stay intact. One position can have no CPU work. More work per job can delay the tail while a worker waits for several experts.

## What the trace predicts

The [counting tool](../tools/maya_sum204_counts.py) reproduces the [rank 131 placement](maya-policy.md) with the same held-out segment as the [earlier pairing test](maya-pair179.md). Only 18,821 of 72,600 layer visits meet the width and assignment conditions. The [format breakdown](data/maya-sum204.csv) combines prompt and generation. Actual eligibility can be lower.

| Width | Eligible / visits | CPU slots | Occupied positions | Original down jobs | Grouped down jobs |
|---:|---:|---:|---:|---:|---:|
| 2 | 420 / 24,200 | 3,074 | 840 | 245,920 | 67,200 |
| 3 | 3,727 / 18,800 | 29,620 | 10,912 | 2,369,600 | 872,960 |
| 4 | 4,203 / 8,800 | 37,392 | 15,755 | 2,991,360 | 1,260,400 |
| 5 | 3,165 / 4,480 | 31,715 | 14,300 | 2,537,200 | 1,144,000 |
| 6 | 7,306 / 9,400 | 80,517 | 38,067 | 6,441,360 | 3,045,360 |
| **2–6** | **18,821 / 65,680** | **182,318** | **79,874** | **14,585,440** | **6,389,920** |

Each row takes 80 down jobs. The 56.19% reduction counts only those jobs in the eligible subset. Gate/up and hidden quantization still take 37 jobs per slot. The original shared intermediate accounts for 7,467,745,280 logical bytes written and read here. Local temporary rows replace it. DRAM traffic depends on cache behavior.

## What ran on the host

Three fresh builds used Apple Clang 15 on a ten-core M1 Max with the pinned Maya and GGML CPU kernels and Maya's portable weighted sum. The [fixture](../tools/maya_sum204.cpp) uses 15 workers including the caller. It generates deterministic weights, cycles through eight buffers and assigns `width + 5` experts round-robin to occupied positions. Each of the two down formats and five widths had four warm-up pairs and 24 timed pairs per process. Control ran first in even pairs. The timer covers the IQ method and the final sum, excluding setup and comparison. Every pair matched bit for bit.

| Process | Control median ms | Trial median ms | Median paired change | Control first | Trial first | Trial faster |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 8.454 | 8.288 | −2.16% | +1.46% | −4.21% | 122 / 240 |
| 2 | 9.562 | 9.569 | −0.70% | −7.18% | +5.16% | 122 / 240 |
| 3 | 14.914 | 14.371 | −5.30% | −3.77% | −6.16% | 127 / 240 |
| **Pooled** | **10.203** | **9.708** | **−2.96%** | **−4.76%** | **−1.86%** | **371 / 720** |

The change is the median of `trial_ns / control_ns − 1` over [individual pairs](data/maya-sum204-host.csv). Machine load varied, workers outnumbered cores and the result depended on order. This test gives each shape equal weight. It cannot establish a session speedup, energy savings or a new serving default.

The [independent comparison](../tools/maya_sum204.py) checked 471,040 final FP32 values in 34 native cases including 30 fused cases. Reversing the four contributors of a test sum produced a detectable difference in both formats. The synthetic version checked 2,181,120 values in 140 cases, including delayed producers, empty positions, guard failures and audit runs. It passed ASan/UBSan and ThreadSanitizer. The [Linux link](data/maya-sum204-linux.csv) added 9,136 host bytes and retained all 33 device images byte for byte. No model or GPU ran in these tests.

## Reproduce

Use the [pinned source trees](maya-pilot.md#prepare-offline). The first three commands need only this repository. To reconstruct the private replay locally, pass `--trace "$trace"` to the counts command.

```sh
python3 -B tools/maya_sum204_test.py
python3 -B tools/maya_sum204_counts.py
python3 -B tools/maya_sum204_host.py
python3 -B tools/maya_sum204.py --maya "$maya"
python3 -B tools/maya_sum204.py --maya "$maya" --native "$llama"
python3 -B tools/maya_sum204.py --maya "$maya" --sanitize address,undefined
python3 -B tools/maya_sum204.py --maya "$maya" --sanitize thread
out=$(mktemp -d)
for i in 1 2 3
do
  nice -n 15 python3 -B tools/maya_sum204.py --maya "$maya" --native "$llama" --timings > "$out/$i.csv" || exit 1
done
python3 -B tools/maya_sum204_host.py --join "$out/1.csv" "$out/2.csv" "$out/3.csv" > "$out/paired.csv"
```

## Radeon test and rollback

1. Prepare `--trial sum204` in a [separate pilot](maya-pilot.md). For an offline cross-link use [`--sum204`](maya-linux.md). Keep the rank table, costs, input, worker affinity and `DS4_CPU_FLOW=1` fixed. Compare fresh processes with `DS4_TEST_SUM204=0`, `1`, `0`.
2. First enable `DS4_TEST_SUM204_AUDIT=1`. The active path recomputes full rows and the original serial sum, aborting on a mismatch before publication. Validate each log with `python3 -B tools/maya_sum204.py --audit-log "$log"`, adding `--control` for control processes. Require a clean exit and at least 256 qualifying visits in each log. The last reported multiple of 256 excludes the unreported tail.
3. For timing unset the audit and `DS4_CPU_FLOW_CHECK` entirely. The trial includes the sum inside the CPU interval. Check planner decisions and exposed CPU wait alongside total elapsed time. Start with fixed prefixes, then complete A1 and B1 separately with tool checks, exact edits and all tests. Record decode, TTFT, task time, GPU Wh and total system joules per output token. Keep concurrent results separate.
4. Unset both `DS4_TEST_SUM204` switches and restart. Return to the unpatched rank 131 executable to remove all instrumentation.
