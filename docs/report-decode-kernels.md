---
title: "gfx906 decode, phase 6: multi-column IQ4_XS GEMV, expert-kernel analysis"
date: "2026-12-21"
lang: en
---

# Summary

Radeon VII (gfx906), worktree `strata2/` (branch `sdf-p6`) from `phase5-integ` (`2233c5fab`). One commit
(`patches2/0001`), bitwise, with a switch:

| Change | Microbenchmark | Engine (IQ2_S, all in VRAM, 3 interleaved reps, median [range]) | Parity |
|---|---|---|---|
| `iq4xs_mc_kernel`: IQ4_XS GEMV with the activations in LDS, 16 lanes a row, two blocks a CU (`STRATA_GFX906_IQ4XS_MC`, =0 off) | GDN qkv 2048 -> 8192 at 4 columns 46.3 -> 25.5 us (192 -> 350 GB/s); 1 col 26.6 -> 18.0; 6 cols 62.6 -> 38.9; GDN gate 2048 -> 4096 at 4 cols 25.7 -> 17.8 | 137.6 [137.3-137.8] -> **140.1 [140.1-140.5] tok/s (+1.8 %)** | window hashes `8d028ea4` (IQ2_S) and `b15bb384` (UD-IQ4_XS) unchanged; bench hashes equal at 1-8 columns |

Targets of this phase, and where they stand:

1. IQ4_XS multi-column GEMV >= 600 GB/s: **not reached**. 350 GB/s at 4 columns (1.8x the wave kernel), 494 GB/s
   at 1 column.
2. Grouped expert kernel >= 2x on IQ2_S: **not done**. Measured and analysed below. The data shows the grid-table
   reload is not the cost, so the kernel that was asked for would not deliver the 2x on its own.
3. `--batch` with weights reused across rows: **not started** (depends on 2).

# 1. IQ4_XS multi-column GEMV

Why the wave kernel was slow (rocprofv3 `--pmc`, qkv 2048 -> 8192, 4 columns): VALUBusy 32 %, MemUnitBusy 47 %,
4096 wavefronts. Every lane reloads its 4 columns' q8_1 blocks (8 dwords + ds each) for every row: the
activation loads outnumber the weight loads.

The new kernel:

- stages the columns' q8_1 in LDS once per block;
- gives 16 lanes to a row (each lane holds 4 of the wave kernel's 64 lane values per step);
- walks rows grid-stride with 120 blocks and prefetches the next row's first weights;
- keeps the wave kernel's per-lane arithmetic and rebuilds its 64-lane butterfly order, so the bits are the same.

What mattered, measured on the bench:

| Variant (4 columns, qkv) | us |
|---|---:|
| wave kernel | 46.3 |
| 8 lanes a row, one block per 32 rows | 35.4 |
| 16 lanes a row | 48.7 (152 VGPRs: one block a CU) |
| + grid 120 | 33.4 |
| + `__launch_bounds__(256, 2)` (<= 128 VGPRs) | **25.5** |
| `(256, 3)` (<= 84 VGPRs) | 53.6 (spills) |

Five columns still spill (49.8 us at n_in 2048, still better than 53.9; at n_in 4096 it is worse, so n_in 4096 only
takes it up to 4 columns).

What stops it short of 600 GB/s:

- the dp4a work per weight byte grows with the columns: 4 columns = 4 x 8 dp4a + 3 LDS reads per 32 weights;
- LDS bank conflicts reach about 10 % (the 32-byte q8_1 stride);
- VGPRs cap occupancy at 2 blocks a CU.

Next steps for this kernel:

- interleave the staged activations so the lanes of a row read consecutive 16-byte words;
- split each row's columns across two lane halves to halve the VGPRs and reach 3-4 blocks a CU;
- hold the 4-column sums as packed ints until the scale (fewer cvt / fma).

# 2. Grouped experts (analysis, no kernel yet)

`expdec_bench`, now built for the compiled q4_lite geometry (2048 / 512 / top 8), with `STRATA_EXP_MODE=8`
(the engine's gate/up `native_gu_fused_kernel` + `native_down_lds_kernel`). T = 4, 20 groups, 32 entries, cold
weights:

| gu/down format | all us | gate/up us | down us | GB/s | % of peak |
|---|---:|---:|---:|---:|---:|
| IQ2_XXS / IQ2_XXS | 86.4 | 48.6 | 36.6 | 188 | 18 % |
| IQ2_XS / IQ2_XS | 90.1 | 53.7 | 36.4 | 202 | 20 % |
| IQ2_S / IQ2_S | 95.2 | 56.4 | 38.4 | 212 | 21 % |
| IQ3_S / IQ3_S | 99.6 | 60.2 | 38.3 | 271 | 27 % |

Counters (IQ2_XXS):

| Kernel | VALUBusy | MemUnitBusy | LDS bank conflict | Wavefronts |
|---|---:|---:|---:|---:|
| gate/up | 41 % | 21 % | 12 % | 1280 |
| down | 35 % | 22 % | 8 % | 2560 |

Neither the ALU nor the memory unit is busy: the kernels are latency-bound with few waves in flight
(1280 waves = about 5 per SIMD for the whole call). The grid table each block stages (2-8 KB from L2) is small
next to the 34 KB of weights each gate/up block reads. Keeping it in persistent LDS would remove one L2 round trip
per block, worth perhaps 5-10 %, not 2x.

A design that targets the latency instead (not implemented):

- a persistent per-layer expert kernel, about 2 blocks a CU, that walks (group, row-tile) work items;
- the next tile's weight loads issued before the current tile's dot products (software pipeline), the grid table
  staged once per block;
- more rows per wave (16-lane row groups as in `iq4xs_mc_kernel`) so each wave has several independent load
  streams;
- the per-row arithmetic and reduction order kept, for bitwise parity.

The same structure serves `--batch` (point 3): a tile holds every row that routes to the expert, so the weights
are read once per window instead of once per group of rows.

# Files

- `patches2/0001-gfx906-MMVQ-IQ4_XS-rows-with-the-activations-in-LDS-.patch` (branch `sdf-p6` of `strata2/`).
- `bin/strata.p6d` (engine with the commit), `bin/mmvq_bench.p6d`, `bin/expdec_bench.p6`.
- `bench/pmc_mmvq.sh` (rocprofv3 counters on any bench), logs in `bench/logs/` (`s9.out`, `s9q.out`, `exp1.out`,
  `exp2.out`).
