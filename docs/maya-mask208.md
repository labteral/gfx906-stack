# Reuse the current expert set when reserving a VRAM slot

**Experiment 208 · DeepSeek V4.1 Flash 1214 Maya-XS · Offline, 29 December 2026.** The [host patch](../tools/maya-mask208.patch) shortened a single-thread planner replay on an Apple M1 Max by **13.59 µs per window** in the median pair. All 12 pairs were faster. The saved time is small relative to [whole generation rounds](maya-rounds142.md). The target Xeon, Radeon VII and end-to-end sessions still need measurement.

![Time change per window across 12 alternating pairs](img/maya-mask208.svg)

## What changes

For each layer, rank131 visits all six router picks per row to build a table of 384 membership flags for scoring. When a RAM expert needs a destination, the original code scans the picks again for every candidate slot. It must protect any resident used anywhere in this window. The trial keeps the existing table alive through the synchronous reservation call. It does one indexed lookup per eligible slot. The pointer never reaches the asynchronous reader or device.

Only a single sequence on one device with 2–16 rows, the rank table, recent cache and a 384-expert trunk layer qualifies. The table includes hits, duplicates and experts assigned to either processor. A list of misses alone would leave active residents unprotected. Empty or out-of-range slots retain the original behavior. The guards for swaps, borrowed storage, direct reads, pending fills and previous reservations run before this lookup. Selection, tie breaks, memory budget and bytes to transfer stay fixed.

## Replay evidence

The [runner](../tools/maya_mask208.py) applies and reverses the patch, extracts both destination functions and both scoring paths, and reuses the [warm planner fixture](../tools/maya_vote138.cpp). In check mode it compares the return value, owner, queue index and sequence after **every reservation**. A separate Python replay checks the ordered pull list and the set of occupied experts after each layer. The fixture models successful completion at the end of each visit.

| CPU check | Eligible layer visits | Original ID comparisons | Indexed lookups | Protected candidates |
|---|---:|---:|---:|---:|
| Synthetic | 2,160 | 2,715,379 | 90,986 | 61,742 |
| [Reserved half](maya-policy.md#reserved-half), original row order | 67,360 | 57,152,823 | 3,005,406 | 1,268,842 |

Public and pinned lab sources reproduced the same counts. The public source passed AddressSanitizer and UndefinedBehaviorSanitizer. Each process also checked 8,192 synthetic slot configurations. The runner exercises multi-device, multi-sequence, draft-layer and missing-table fallbacks and rejects nonliteral enable flags. No private routes or coefficient tables are included.

The [24 measured passes](data/maya-mask208-host.csv) used Apple Clang 15 with `-O3`, two warm-up pairs and alternating order in one process. Each pass started from the same empty dynamic slots and covered 1,815 windows, 6,255 rows and 72,600 layer visits. Every pass produced 588,460 distinct host misses, 175,811 planned pulls, 168,422 admissions and 420,595 CPU picks. Timings cover ranking, host planning and simulated completion, excluding setup, the reservation oracle, counter instrumentation and all device work.

| Per window | Original median | Reuse median | Median paired change |
|---|---:|---:|---:|
| Elapsed | 95.63 µs | 82.90 µs | −13.59 µs (−13.93%) |
| Thread CPU | 95.33 µs | 82.47 µs | −13.84 µs (−14.25%) |

The relative changes are medians of within-pair ratios. The [Linux x86-64 build](data/maya-mask208-linux.csv) added 1,312 bytes. The incremental link and a full rebuild produced the same executable hash. All 33 gfx906 images matched the control bit for bit.

## Reproduce

Use the [pinned repositories](maya-pilot.md#prepare-offline) and the [Linux build instructions](maya-linux.md) with `--mask208`. The first two commands use only public aggregates. The synthetic replay requires a C++20 compiler and the pinned Maya checkout.

```sh
python3 -B tools/maya_mask208_test.py
python3 -B tools/maya_mask208.py
python3 -B tools/maya_mask208.py --maya "$maya"
python3 -B tools/maya_mask208.py --maya "$maya" --sanitize
```

With the original local route archive and NumPy, add `--trace "$ROUTE71"` to the synthetic replay. For timings use `--trace "$ROUTE71" --timing` without sanitizers. Only aggregate values leave the replay.

## Device checks and rollback

Prepare `--trial mask208` in a separate tree. Run fresh processes with `DS4_TEST_MASK208=0`, `1`, `0`. First set `DS4_TEST_MASK208_AUDIT=1`. Each eligible lookup compares both methods and aborts on a disagreement. Require a clean exit and check each log with `python3 -B tools/maya_mask208.py --audit-log "$log" --active 1`, substituting `0` for controls. The audit requires the first check and every 65,536th checkpoint up to the last report. A trailing partial interval is unreported.

Unset the audit before timing. Check identical routing and destinations at fixed prefixes. Report A1 and B1 separately with tool and file checks, sustained decode, TTFT, wall time, GPU Wh and total system joules per correct task. Measure concurrency separately. Disable the switch and restart or restore the original executable for full rollback.
