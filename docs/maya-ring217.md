# Can spare prompt memory reduce expert stalls?

**Experiments 217 and 218 · DeepSeek V4.1 Flash 1214 Maya-XS.** The most promising use of idle prompt storage in this replay was to accept more experts into the regular cache. Saving evicted experts avoided more PCIe traffic, but left the CPU responsible for exactly the same work. The replay covers one mixed sequence. Live A1 agent and B1 coding performance, quality, first-token latency and energy remain unmeasured for these proposals.

![Savings in planned transfer bytes and modeled split cost, with CPU work and extra swap traffic](img/maya-ring217.svg)

## Accounting for both sides of the split

Both archived Rank131 sessions reported 52 prompt slots in four batches of 13. At a 7,649,280-byte stride that is 379.34 MiB. The [starting allocation](maya-even161.md) uses 767 dynamic slots across 40 trunk layers plus a static expert and a swap spare per layer. The two proposals leave the 40 spares alone. They assume that the prompt buffers are available between prompt operations.

The final 1,815 windows contain 6,255 rows, including prompt and verification work. The [control](maya-policy.md) has 588,460 distinct host misses across all layer visits. Of 175,811 planned pulls, 168,422 land in the primary cache. The rest use temporary staging. The model counts 420,595 CPU expert-row assignments and 1,258.915 GB of PCIe payload. GB uses decimal units.

| Use of prompt space at widths 2–6 | PCIe payload | CPU assignments | Extra HBM for saves and swaps | Reduction in modeled split cost |
|---|---:|---:|---:|---:|
| Original Rank131 | 1,258.915 GB | 420,595 | 0 GB | — |
| Save the first eviction | 1,231.963 GB | 420,595 | 941.51 GB | 0.119% |
| Save the last eviction | 1,214.594 GB | 420,595 | 958.88 GB | 0.185% |
| Keep the higher score | 1,202.374 GB | 420,595 | 468.83 GB | 0.235% |
| 40 direct slots | 1,236.487 GB | 413,017 | 0 GB | 1.606% |
| 52 direct slots | 1,229.014 GB | 410,783 | 0 GB | 2.114% |

**217 · Save evictions.** Give each layer one extra tag. On a replacement, save the first or last displaced expert. The score rule saves the last only if its current Rank131 score beats the saved copy or the tag is empty. A hit counts only when the planner already chose that expert for a pull into an occupied primary slot. Exchange it with that slot's victim. Keep the primary state, assignments and transfer order identical. The score rule makes 20,947 saves and 7,915 exchanges. A simple implementation adds two blob transfers in HBM per save and three per exchange, beyond the original destination write. The 56.54 GB saved on PCIe come with a substantial HBM cost.

**218 · Direct placement.** Use the borrowed space as regular landing slots. Give each layer one slot, then optionally a second to the 12 layers with larger IQ2_XXS blobs. A replacement inherits the victim's physical slot. Retire only the borrowed copies when returning the storage. The 52-slot variant retires 3,634 copies and needs 171,700 pulls. It can change CPU versus GPU assignments, rounding and subsequent routes. Zero extra swap bytes refers only to the save and exchange mechanism in 217.

The [Plan105 cost](../tools/maya_value187.py) sums `max(CPU, PCIe) + GPU` over layer visits, using the original warm coefficients for each format. For 217 a hit removes one link transfer and its setup if last. The CPU and GPU terms stay fixed. For 218 the planner recomputes the split. The control sums to 130,419,564 modeled microseconds and direct placement with 52 slots to 127,663,124. This excludes contention, event waits, swap kernels, cache management, prompt staging, the draft model and other layers of the application. No conversion to tokens per second is justified.

## Sensitivity to the prompt boundary

Each interval starts cold with prediction trained only on its prefix. The final interval has been used in earlier experiments. These intervals share a capture and do not establish generalization.

| Prefix in windows | Evaluation windows | 52 direct slots at widths 2–6, PCIe reduction | Fewer CPU assignments | Split cost reduction |
|---:|---:|---:|---:|---:|
| 605 | 605 | 1.647% | 3,250 | 1.492% |
| 1,210 | 605 | 2.455% | 3,398 | 2.251% |
| 1,815 | 1,815 | 2.375% | 9,812 | 2.114% |

In `guarded` mode every width outside 2–6 clears the borrowed tags before that visit. The main cache keeps its history. In `continuous` mode storage stays available across all widths. On the final interval the latter saves 2.553% of modeled split cost for 52 direct slots and 0.273% for score-based swaps. Width is a proxy. The trace cannot show that the ring was free, and a prompt may reuse it even between two narrow windows.

## Reproduce and qualify

The [startup follow-up](maya-room219.md) tests the smaller ring separately. It finds limited potential savings and a change in prompt summation order.

The [aggregate counters](data/maya-ring217.csv) group by interval, mode, policy, width and format. Visits and rows count each layer separately. The [checker](../tools/maya_ring217.py) validates input coverage, bounds and agreement with the [original blocks](data/maya-policy-blocks.csv). The [tests](../tools/maya_ring217_test.py) compare 1,024 small histories with an explicit array of physical slots. The optional private replay checks every aggregate and all 40 control layers on the final interval.

```sh
python3 -B tools/maya_ring217_test.py
python3 -B tools/maya_ring217.py
python3 -B tools/maya_ring217.py --csv | cmp - docs/data/maya-ring217.csv
# Optional original capture and NumPy
python3 -B tools/maya_ring217.py --trace "$trace"
```

No engine changes are enabled. Prefer testing an isolated process with a smaller, permanently separate prompt allocation first. Verify the resulting expert distribution, batch size and [ring event safety](maya-events213.md). A shared buffer would require proof of exclusive ownership, completion on all streams and invalidation before reuse. Without that proof leave borrowing off. Compare independent controls around each trial, verify generated tokens, tools, answers and exact files, then check sustained per-session decode, prompt time, TTFT, wall time and energy per correct task. Stop on any quality failure. Return to the original process configuration between trials.
