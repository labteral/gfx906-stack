# Experiment 145 · Sharing expert indices within a wave

The persistent IQ1_S gate/up kernel can share the indices of an expert's inputs within each group of 64 lanes. The compiled four-entry kernel has **one block barrier site instead of two**, eight fewer shared-memory read sites and six fewer wait sites. It needs 16 additional scalar registers. Every wave now fetches its own indices. Hardware speed, power and agent quality remain open questions.

[Opt-in patch](../tools/maya-lane145.patch) · [Compiler data](data/maya-lane145.csv) · [Full HIP check](../tools/maya_lane145.py) · [CPU simulation](../tools/maya_lane145_math.cpp)

![Compiler counts at three capacities](img/maya-lane145.svg)

## What actually changes

The original block has 256 threads. It loads a common 8 KiB table for decoding IQ1_S weights. At each pass over the group, the first few threads write entry IDs and input row indices to shared memory (LDS). Two barriers protect the arrays from reuse and publish their contents to the other threads. The first barrier also protects the table.

The alternative keeps one block barrier after the table load. During each pass, the first active lanes of each physical wave read up to four IDs. A `v_readlane_b32` instruction broadcasts each ID across both 32-lane logical groups in the wave. The kernel derives the input row locally. Inactive slots contribute zero IDs and remain outside the math. With a sparse plan and no group array the kernel derives the IDs from the position and keeps input row zero. The same row loop computes the gate and up outputs.

For a block processing several batches, the new barrier runs once when it first loads the table. The original runs two barriers per batch. A valid but empty group may still load the table. Blocks that skip every group also skip the table. The change leaves the expert routing, weights, memory budget and projection arithmetic alone.

| Capacity | Code bytes | LDS bytes | LDS write sites | Global load sites | Dot sites | Spills |
|---|---:|---:|---:|---:|---:|---:|
| 4 | 6,440 → 6,404 | 8,224 → 8,192 | 3 → 1 | 24 → 24 | 64 → 64 | 0 → 0 |
| 3 | 5,316 → 5,264 | 8,220 → 8,192 | 3 → 1 | 21 → 21 | 48 → 48 | 0 → 0 |
| 2 | 4,240 → 4,208 | 8,208 → 8,192 | 3 → 1 | 18 → 18 | 32 → 32 | 0 → 0 |

These are static counts in the linked image. One global load site can run in all four waves. In grouped input the simulated number of reads of a given entry rose from one to four. Cache behavior, occupancy and elapsed wait time need a device measurement. The shorter capacities require [experiment 143](maya-ne143.md). Capacity describes how many entries of one expert fit per pass, independently of the number of simultaneous clients.

## Checks and limits

Clang 23.1.8 built the complete `ds4_iq.cu` translation unit for Linux x86-64 and `gfx906:sramecc+:xnack-` in five configurations. An early version renamed shared arrays and altered code in eight unrelated kernels with the switch off. The final patch preserves the names and declaration order. The unmodified and disabled host objects, including the embedded GPU image, now match byte for byte with a fixed compilation ID.

| Compiled pair | Changed kernels | Other kernels with identical instructions, descriptors and metadata |
|---|---:|---:|
| Public rank 131 and its wave variant | 1 | 1,444 |
| Short-window build and its wave variant | 3 | 1,472 |

Both patch orders reproduce the same combined source and reverse cleanly. The checker verifies the HSA target, device symbols, literal source lanes, host registration and launch references. The four-entry kernel gives the same results with and without the short-window patch.

The [C++20 CPU check](../tools/maya_lane145_math.py) extracts the actual gate/up code and runs 256 coroutines per block on generated data. Each wave advances independently until a block barrier or exit. The check verifies the shared table, the source lane's participation, the ID that it published, the input row, and partial dot products before the lane reduction. It covers the 5,120 × 2,304 shape, groups of length 0 through 4 and 9, partial passes, sparse plans and fallback paths.

| Fixture | Blocks | Block synchronizations | Matching FP32 values |
|---|---:|---:|---:|
| Grouped | 201 | 14,976 → 201 | 8,404,992 |
| Empty groups and sparse plans | 25 | 120 → 19 | 30,720 |
| Fallbacks | 61 | 472 → 472 | 233,472 |

The 8,669,184 bitwise comparisons passed with Clang and with address and undefined-behavior sanitizers. The artificial grid deliberately exercises repeated iterations. Those counts cannot predict the savings in a live session. Device memory ordering, the final reduction, activation, task behavior and energy still require hardware checks.

## Reproduce and reverse

Use the [pinned Maya revision](https://github.com/mw00/project-maya/tree/51748ca0ee993e970e7dd15f06bbac624531e102) in a local Git repository. The checks export to temporary directories. The compiler comparison uses the [nine pinned inputs](../tools/maya_hip_inputs.csv) and a Clang distribution with AMDGPU support and the LLVM offload utilities. Use `--fetch` in place of `--inputs "$inputs"` to download those files into the temporary build.

```sh
python3 -B tools/maya_lane145.py
python3 -B tools/maya_lane145_math.py --maya "$maya"
CXX="$clang" python3 -B tools/maya_lane145_math.py --maya "$maya" --sanitize
python3 -B tools/maya_lane145.py --maya "$maya" --clang "$clang" --inputs "$inputs"
```

For a device trial, compare the ordinary four-entry build first. Apply only the wave patch on a fresh public rank 131 tree. Compile the HIP source with `-DDS4_TEST_LANE145=1` for the candidate. Keep the same persistent IQ1_S selector in both controls and the trial. Confirm an actual launch of that kernel. A runtime variable alone has no effect. Revert to the exact control binary or reverse the patch and rebuild without the definition.

Use identical prefixes and verify token and file bytes before comparing [round times](maya-rounds142.md). Bracket each trial with controls. Run A1 and B1 separately with their full tool checks and record TTFT, time to text or a tool call, task time, GPU Wh and joules per token. Test the combination with 143 only after measuring each candidate alone.
