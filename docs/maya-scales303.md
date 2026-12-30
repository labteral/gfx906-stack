# DeepSeek XS · How much can we spend on faster scale decoding?

**30 December 2026 · Offline CPU study.** Keep the [70-byte paired reader](maya-read286.md#pairing-adjacent-outputs) first in the test queue. Expanding its scales reduces modeled loop work in both compilers. It also leaves fewer experts in fast CPU format at the same RAM limit. With 12 GB and a hypothetical 1.5× control, the 76-byte format needs **4.26% more throughput across eligible projections** to break even. At 2× it needs **9.86%**. The second requirement exceeds the gain suggested by the isolated loop.

![Needed improvement over 70-byte copies at four RAM limits](img/maya-scales303.svg)

## What changes in the CPU kernel

Each IQ1_S block covers 256 weights. The [fixture patch](../tools/maya-scales303.patch) keeps 64 bytes of codes. The control stores eight signed scales in four bytes plus the original two-byte FP16 factor. The 74-byte version stores one signed byte per scale and the original factor. The 76-byte version also converts the factor to FP32 during setup. Both versions use a signed byte-to-word expansion in the paired loop and the single-row tail. GPU weights, routing, quantization and accumulation order stay fixed.

| CPU build | Block | Loads per iteration | Micro-ops | Cycles for 2 × 9 blocks | Cycles for 2 × 20 blocks |
|---|---:|---:|---:|---:|---:|
| Linux Clang 23 | 70 B | 23 | 138 | 376 | 793 |
| Linux Clang 23 | 74 B | 22 | 133 | 361 | 763 |
| Linux Clang 23 | 76 B | 22 | 130 | 353 | 745 |
| MinGW GCC 16 | 70 B | 26 | 141 | 391 | 820 |
| MinGW GCC 16 | 74 B | 25 | 136 | 374 | 792 |
| MinGW GCC 16 | 76 B | 25 | 134 | 366 | 768 |

[Compiler records and loop hashes](data/maya-scales303.csv) cover the Linux CPU translation unit and a GCC fixture with two target settings. Both GCC settings agree. LLVM MCA models Broadwell with and without assumed memory disambiguation. Both settings agree and the inner loops have zero stores. The 793 to 745 change means **6.05% fewer cycles** or **6.44% higher rate** for that loop at equal clock speed. Row setup, final sums, memory stalls and worker synchronization are outside the model. There is no hardware timing here.

## Equal RAM budgets

The [shared bandwidth model](maya-cap304.md) also charges CPU and GPU payloads against the same channels and tests a per-visit copy limit.

The [CPU selection replay](maya-copies231.md) learns from past CPU use, freezes a plan and then counts eligible groups in the next interval. Placement is recalculated independently for each format under the same payload cap in decimal GB. Each projection needs 46,080 blocks. A full IQ1_S expert has three eligible projections. A mixed expert has two because its down projection uses IQ2_XXS. All original weights remain available for other paths.

The final interval has 373,987 singleton CPU groups across 70,920 layer visits of width 1–6. Width counts positions in **one historical sequence** containing prompt and verification work. The trace has no A1 or B1 labels. It cannot establish quality, concurrent capacity, tok/s, TTFT, wall time or energy.

| At 12 GB | Experts | Groups covered | Extra logical reads vs original | Required gain if 70 B runs at 1.25× | At 1.5× | At 2× |
|---|---:|---:|---:|---:|---:|---:|
| 70 B | 1,379 | 106,775 | 263.74 GB | Control | Control | Control |
| 74 B | 1,305 | 102,052 | 302.27 GB | 1.29% | 2.79% | 6.27% |
| 76 B | 1,274 | 100,010 | 320.12 GB | 1.98% | 4.26% | 9.86% |

Each covered projection reads one block per 256 weights. Extra logical reads count the difference from 50 bytes per original block across all covered projections. Actual DRAM traffic depends on caching. The 76-byte case at 12 GB adds **56.37 GB** of logical reads over 70 bytes despite covering fewer groups.

For each visit the model caps saved time at the CPU delay still visible after overlapping transfers. With eligible work `W`, exposed delay `G` and assumed projection rate `r` relative to original weights, the saving is `min(G, W × (1 − 1/r))`. The [calculator](../tools/maya_scale_budget303.py) solves for the rate matching the 70-byte sum across visits, using exact fractions at the points where transfers become limiting. For 76 bytes at 12 GB and 1.5×, the two earlier intervals require 4.28% and 4.39% over the control. The final interval requires 4.26%. In that scenario at least about 68% of eligible projection time would have to follow the 793 to 745 cycle estimate, assuming every other cost stays constant.

The [36 scenarios](data/maya-scales303-budget.csv) separate the percentage of modeled split time saved at equal rates (`saving_pct`) from the additional projection throughput required to match the control (`needed_pct`). Recompute them from the public [visit counts](data/maya-scales303-hits.csv), [placement totals](data/maya-scales303-slots.csv) and [70-byte reference](data/maya-copies231.csv). The counts omit individual routes.

## Reproduce and decide

```sh
set -eu
python3 -B tools/maya_scales303_test.py
python3 -B tools/maya_scale_budget303.py | cmp - docs/data/maya-scales303-budget.csv
```

Use the [pinned checkouts, compiler and packages](maya-read286.md#reproduce-offline). Point `$mingw` at x86-64 MinGW GCC 16.2.0. Add `--link-inputs` if the six link packages are separate. The first command needs only the pinned Maya checkout and a C++20 compiler with sanitizer support. On x86-64 add `--native` to require AVX2, FMA and F16C execution.

```sh
set -eu
python3 -B tools/maya_scales303.py --maya "$maya" --sanitize
python3 -B tools/maya_scales303.py --maya "$maya" --llama "$llama" --inputs "$inputs" \
    --clang "$clangxx" --gcc "$mingw" > "$work/scales303.csv"
cmp "$work/scales303.csv" docs/data/maya-scales303.csv
```

Both encoders matched for all 63,488 finite FP16 factors, including signed zeros and subnormals. The row fixture checked exact output bits, odd tails, guards and fallback cases under emulation on Apple silicon with address and undefined behavior sanitizers. The disabled patch reproduced the control Linux object and GCC assembly. The script reverses the overlays in temporary copies.

These formats are fixture-only. A 70-byte allocation or mask is incompatible with the larger records. Keep the engine unchanged. First time complete CPU calls for the 70-byte control, including a working set larger than cache. Revisit expansion only if the measured cost split supports the required gain. Any engine trial needs its own sized allocation, memory pressure check, control repeat and separate [A1 and B1 validation](maya-pilot.md#measure-and-roll-back) with TTFT, task time and joules per token.
