# Can down weights move while the GPU computes gate and up?

**Experiment 192 · DeepSeek V4.1 Flash 1214 on Radeon VII.** Start with four to six positions in one verification window. That group tolerates about twice as much extra launch and event time per layer as two to three positions. A 5% penalty on the transfer interval would erase the estimated gain in both groups. This is a sensitivity calculation on recorded timings. No new GPU run has taken place.

![Estimated share of sampled A1 and B1 layer time saved at different transfer costs](img/maya-overlap192.svg)

## What was measured

[Experiment 114](report-maya-gfx906.md) recorded one trunk layer every third window, rotating across 40 layers. The [agent](data/maya-stages-114-a1-solo.csv) completed four turns and the [coding task](data/maya-stages-114-b1-solo.csv) completed five turns with 15 passing tests. Both used the older fixed planner with instrumentation. These sessions are separate from the [rank131 measurements](maya-rounds142.md). Multiple positions come from a single session.

The [reader](../tools/maya_stages.py) removes 54 A1 and 23 B1 prefill samples. Each task's denominator includes all its remaining sampled layer intervals, including widths outside the test. The windows are sparse observations. Their sum does not represent session duration.

| Session | Decode samples | Width 2–6 | Transfer, ms at 2–6 | Grouping and experts, ms at 2–6 | Total sampled time, ms at all widths |
|---|---:|---:|---:|---:|---:|
| A1 agent | 852 | 797 | 1,617.98 | 278.91 | 3,045.60 |
| B1 coding | 1,368 | 1,251 | 2,360.50 | 420.66 | 4,968.76 |

The [instrumentation](../tools/maya-sample114.patch) includes time waiting for the host to publish the transfer. Grouping and experts include the down projection. Neither interval can be hidden in full. Even if the shorter of the two were entirely hidden on every width 2–6 sample, their paired durations cap the saving at 9.12% of A1 and 8.39% of B1 **sampled layer time**. No tok/s projection follows from this bound.

## What was modeled

The same selected experts and destinations would cross PCIe in a different order. Gate and up weights total 4,608,000 bytes. Depending on the layer, [down weighs](maya-fetch-hip.md) 2,304,000 or 3,041,280 bytes. It is first consumed after grouping, input quantization, gate/up and hidden quantization. A second stream could copy down during those operations.

The [calculation](../tools/maya_overlap192.py) credits 75% of the smaller of half the expert interval and the down byte fraction of the transfer interval. It grants that credit only when the observed final CPU wait is at most 20 µs. A short wait does not prove that the CPU would finish early enough. The host handshake may also overstate the transferable time. The model charges 20 µs of extra work for **every** eligible visit, even one receiving no overlap credit. Its contention term is a percentage of the entire original transfer interval. These are assumptions for a test.

| Task | Positions | Samples | Short waits | Extra time that cancels gain at zero contention | Transfer penalty that cancels gain at 20 µs overhead | Smaller overlap and higher overhead |
|---|---|---:|---:|---:|---:|---:|
| A1 | 2–3 | 446 | 267 | 59.5 µs | 2.90% | −0.20% |
| A1 | 4–6 | 351 | 222 | 115.9 µs | 3.33% | +0.13% |
| B1 | 2–3 | 773 | 485 | 62.3 µs | 3.17% | −0.20% |
| B1 | 4–6 | 478 | 303 | 112.3 µs | 3.32% | +0.09% |

The last column assumes one third of the expert work can start early, 50% overlap efficiency, 40 µs overhead and no contention. The [full table](data/maya-overlap192.csv) also varies the final-wait cutoff. The 7–16 group contains only six A1 samples and 49 B1 samples. Keep it separate.

## Hardware decision

The [optional two-stream implementation](maya-split193.md) tests the four-to-six-position case and counts completed mapped transfers.

Keep the original single-position path. For a first four-to-six-position pilot, retain the exact expert IDs, CPU assignment, bytes and destination of each transfer. Verify that every gate and up read sees complete data and that the down projection waits for the entire transfer. The host must keep the original buffers until the last reader finishes. Reject a timeout, stale landing, changed result or increased joint time including the final CPU wait. Separately test A1 and B1 with the observer removed, including first token, elapsed task time and energy. Keep the original build available for rollback.

```sh
python3 -B tools/maya_overlap192.py
python3 -B tools/maya_overlap192.py --csv | cmp - docs/data/maya-overlap192.csv
python3 -B tools/charts.py --check
```
