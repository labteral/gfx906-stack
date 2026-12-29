# Computing resident experts while transfers run

**Experiment 209 · DeepSeek V4.1 Flash 1214 Maya-XS · Offline, 29 December 2026.** The [opt-in patch](../tools/maya-resident209.patch) lets a single Radeon VII begin computing experts already in VRAM while other weights travel from RAM. It covers windows of four to six positions. The hardware has yet to run the new code. The amount of potential overlap and the cost of the second group of launches both matter.

## How often can both paths run?

A layer visit contains one group for each distinct expert, even if several positions choose that expert. A pick is one position's use of an expert. The [held-out rank131 replay](data/maya-exact209.csv) mixes prompt processing and generation. It starts with 767 empty dynamic slots and 40 fixed experts. As in the [placement study](maya-policy.md), all RAM weights are warm and transfers succeed by the end of the visit.

| Positions | Visits with both origins / total | Resident groups / GPU groups in mixed visits | Resident picks / GPU picks in mixed visits |
|---|---:|---:|---:|
| 4 | 8,780 / 8,800 | 68,142 / 93,815 | 110,872 / 149,130 |
| 5 | 4,478 / 4,480 | 39,391 / 56,250 | 67,936 / 94,563 |
| 6 | 9,400 / 9,400 | 91,621 / 132,659 | 173,381 / 242,167 |
| **4–6** | **22,658 / 22,680** | **199,154 / 282,724** | **352,189 / 485,860** |

In these mixed visits, 70.44% of GPU groups and 72.49% of GPU picks could start with weights already on the card. The 197,600 CPU picks stay with the host. A GPU group can serve several picks, and group costs differ. These counts alone say little about latency.

## How much layer time is at stake?

![Upper limits on hiding transfers, by task and width](img/maya-resident209.svg)

The [earlier instrumented sessions](report-maya-gfx906.md#sampled-hip-stage-timing) recorded a different placement policy. Each session used one client. The [time bounds](data/maya-bounds209.csv) exclude prefill. For each eligible sample take the smaller of transfer time and **all** GPU expert time. Sum those minima and divide by all sampled decode layer time, including ineligible widths. The expanded bound adds the entire router and shared expert interval to the work available for overlap. This overstates the opportunity because routing must finish first.

| Session | Samples of width 4–6 / all decode | Experts only | Expanded |
|---|---:|---:|---:|
| A1 agent | 351 / 852 | 5.42% | 8.41% |
| B1 coding | 478 / 1,368 | 4.42% | 6.86% |

These counterfactuals assume all of that work is independent, transfers keep their original rate, and the extra launches, events and any newly exposed CPU wait cost zero. The chart also shows what the same calculation allows at widths 2–6. The patch excludes widths two and three. The two datasets cannot be multiplied together to forecast throughput, time to first token or energy.

## One combine in the original order

1. After routing, the side stream waits for the current layer's event. It clears an arrival plan and runs the existing PCIe fetch. The second plan grows from eight to 128 pointers, adding 960 bytes of device storage per enabled lane. Fetch retains the original reader flags, destinations and failure handling.
2. On the main stream, the shared expert runs as before. The first grouping reads the original plan, which contains only resident pointers. The first pass quantizes the input, computes resident gate/up and down, and leaves each unweighted partial at its original position and pick index. It skips the CPU wait and combine.
3. The main stream waits for all arrivals. A second grouping reuses the same scratch after the resident down launch. It sees only arriving pointers. This pass reuses the input quantization. Both passes quantize only their live intermediate rows. One thread per arriving row installs its pointer into the original plan. Down writes the other partials.
4. The original final kernel accumulates all six weighted partials in pick order, then the CPU subtotal and the shared result. No second weighted subtotal is introduced.

The pilot requires one device and one sequence, fixed planning, the rank table, one reader, mapped transfers, separate nonblocking stream, no graphs, no helper, a regular six-pick trunk layer, IQ1_S gate/up, IQ1_S or IQ2_XXS down and Q8_K activations. It excludes direct reads, a previous reader timeout and the [sequence rollover boundary](maya-flags178.md). A separate pair of events belongs to each layer. Before reuse, the host waits for that layer's previous arrival, ordered after its route. [HIP event recording rules](https://rocm.docs.amd.com/projects/HIP/en/docs-7.2.4/reference/hip_runtime_api/modules/event_management.html) make rerecording an outstanding event unsafe. The additional wait is part of the cost to measure.

An incomplete launch marks the engine for reload and drains both streams. The pilot checks both IQ dispatch results and the GGUF and grouping error counters. A failed drain also requires device synchronization and aborts the disposable process if synchronization fails. Reject any failed run.

## Evidence and reproduction

The [CPU simulator](../tools/maya_resident209.cpp) exercises extracted grouping, Q8_K rounding, pointer merge and final combination code. Across 48 synthetic windows it checked 952 active rows and 1,228,800 combined FP32 values bit for bit. Reversing the sum changed 281,020 values. The test uses synthetic intermediate and partial values. It cannot verify the dot products, concurrent stream visibility or physical overlap. It also checks event reuse across eight passes over 40 layers with pending records, cross-entry alias detection, invalid slot masks, launch-error counters and cleanup. AddressSanitizer and UndefinedBehaviorSanitizer passed.

The [Linux link check](data/maya-resident209-linux.csv) found 32 unchanged gfx906 images. All 79 existing GGUF kernels retained their instructions and constants after accounting for 12 verified address displacements. The extra Q8_K kernel has 2,368 bytes of code, 10 vector and 22 scalar registers, 64 bytes of shared memory and zero reported spills. The fetch kernel stayed identical.

Use the [pinned repositories](maya-pilot.md#prepare-offline) and the [Linux link check](maya-linux.md) with `--resident209`. The first two commands use public data. To verify the exact joint counts add `--trace "$ROUTE71"` to the first command with NumPy and the local route archive. The default checks the [ready queue](data/maya-ready169.csv) and [reuse histograms](data/maya-reuse.csv), including independent bounds on the joint counts.

```sh
python3 -B tools/maya_resident209_counts.py
python3 -B tools/maya_resident209_test.py
python3 -B tools/maya_resident209.py --maya "$maya"
python3 -B tools/maya_resident209.py --maya "$maya" --sanitize
```

## Device validation and rollback

Prepare `--trial resident209` in a disposable tree. Use fresh processes with `DS4_TEST_RESIDENT209=0`, `1`, `0`. First set `DS4_TEST_RESIDENT209_AUDIT=1`. The trial reads the two disjoint plans and the union, checks pointer ownership and logs aggregate counts on teardown. Check a clean exit and each log with `python3 -B tools/maya_resident209.py --log "$log"`, adding `--control` for controls. Require actual mixed visits. Reject mismatches, timeouts, copy failures, missing final replies or changed file bytes.

At fixed prefixes verify the split, matrix contents, activations, unweighted partials and final logits against the control. Use a separate timeline with the audit disabled to check real overlap. The audit synchronizes and could conceal timing problems. Time the entire interval through CPU wait and combine. Report A1 and B1 independently with all tool and file checks, sustained decode, TTFT, wall time, GPU Wh and total system joules per correct task. Measure concurrency separately. Disable the switch and restart or restore the original binary for complete rollback.
