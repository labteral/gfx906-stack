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

- `patches2/0001` (IQ4_XS MC kernel) and `patches2/0002` (expdec_bench output hash), branch `sdf-p6` of `strata2/`.
- `bin/strata.p6d` (engine with the commit), `bin/mmvq_bench.p6d`, `bin/expdec_bench.p6`.
- `bench/pmc_mmvq.sh` (rocprofv3 counters on any bench), logs in `bench/logs/` (`s9.out`, `s9q.out`, `exp1.out`,
  `exp2.out`).

# 3. Expert gate/up kernel: five bitwise variants, all slower (phase 7)

Measured with `expdec_bench` (q4_lite geometry, `STRATA_EXP_MODE=8`, cold weights, 200 reps x 5 rounds). The bench
now prints an FNV hash of every output (`patches2/0002`): every variant below gives the same hashes as the default
kernel (bitwise). Gate/up time, in us, at T = 1 (8 groups) and T = 4 (20 groups, 32 entries):

| Variant | IQ2_XXS T1 / T4 | IQ2_XS T1 / T4 | IQ2_S T1 / T4 | IQ3_S T1 / T4 |
|---|---|---|---|---|
| default `native_gu_fused_kernel` | 23.6 / 48.6 | 25.9 / 53.8 | 27.7 / 56.6 | 30.8 / 60.5 |
| MLP: every weight of a warp's 4 passes loaded and decoded first | 44.5 / 98.9 | 60.9 / 134.0 | 69.1 / 142.5 | 109.8 / 244.6 |
| PIPE: each pass's 16 rows copied to LDS with 16-byte loads, two passes ahead | 44.0 / 92.0 | 46.6 / 98.5 | 54.7 / 112.4 | 58.5 / 118.2 |
| NT512: 16 warps a block, 2 passes each | 26.7 / 59.3 | 30.0 / 63.4 | 35.3 / 71.2 | 37.0 / 73.0 |
| PF: every lane touches its 16 weight lines before the table / activation staging | 28.0 / 57.2 | 31.0 / 63.2 | 33.3 / 68.3 | 38.2 / 75.9 |
| B2: `get_int_b2` as one unaligned dword load | 23.9 / 48.7 | 30.8 / 61.6 | 27.9 / 56.8 | 30.9 / 61.0 |

In-kernel clocks (`clock64()` of thread 0, blocks (0, g), a `-DSTRATA_GU_STAMPS` diagnostic build, T = 1):

- a gate/up block lives about 25 000 cycles:
  - table + activation staging: ~5 000;
  - the 4 passes: ~17 500 (~4 400 per pass of 2 items x 2 rows per lane);
  - SwiGLU + q8_1 epilogue: ~1 300.
- With 84 VGPRs a SIMD holds 3 of these waves.

What the results say:

- Memory latency is not what limits the kernel. Prefetching the lines into L2 (PF) or into LDS (PIPE) costs more
  than it saves, and more waves (NT512) cut occupancy and slow it down.
- The time is in each lane's per-item instruction chain: small loads, grid lookups from LDS, SWAR sign handling,
  dp4a per column. Every added instruction or register makes it slower.
- A >= 2x kernel therefore needs fewer instructions per weight byte, not latency hiding. Proposed for the next
  attempt:
  - a lane decodes a whole 32-weight sub-block from 16-byte loads;
  - the grid lookup is shared across the 4 columns, as `iq4xs_mc_kernel` does for IQ4_XS;
  - at most ~64 VGPRs (4 waves a SIMD).
- This is a per-format rewrite (IQ2_XXS / IQ2_XS / IQ2_S / IQ3_S / IQ3_XXS gate/up and down) with bitwise parity
  checked through the new bench hashes. It was not reached in this phase, and neither was the `--batch` reuse that
  depends on it.

The default kernels are unchanged. None of the variants was committed; their code is described here and in
`NOTES-resume.md`.

# 4. Gate/up rewritten with a 64-lane wave per row (phase 8, base `phase6-integ`)

`gu_wave_kernel` (patch script `bench/gu_wave_patch.py`, not committed):

- lane l owns call l (one 32-weight sub-block) of every row;
- its entries' q8_1 blocks are read from global memory into registers once per chunk and serve all 64 rows, so
  nothing is staged in LDS but the codebook;
- each wave takes 16 rows;
- the (row, entry) sums go through one transposed 64-lane butterfly that rebuilds the default warp's order
  ((0 + a_k) + a_{k+32}, then xor 16 .. 1);
- `__launch_bounds__(256, 2)`.

Gate/up us, default -> wave (T=1 / T=4, `expdec_bench`, `STRATA_EXP_MODE=8`):

| Format | T=1 | T=4 |
|---|---|---|
| IQ2_XXS | 23.9 -> 29.0 | 48.6 -> 54.7 |
| IQ2_S | 27.8 -> 32.0 | 56.4 -> 60.9 |
| IQ2_XS | 25.8 -> 30.6 | 53.7 -> 59.8 |
| IQ3_S | 30.4 -> 33.5 | 60.8 -> 62.0 |
| IQ3_XXS | 25.5 -> 36.5 | 51.4 -> 58.4 |

Bitwise parity was not checked: the `phase6-integ` `expdec_bench` has no output hash (`patches2/0002` is not in it).
No format reached 1.5x, so per the instructions none goes to the engine.

This is the sixth layout of the IQ2 / IQ3 gate/up that runs no faster than the default kernel. Five of them cut either
the instructions per weight or the latency in front of the loads, and none of those changes moved the time. The
earlier in-kernel clocks (~2.4 us per pass of 16 rows, about one pass per new run of rows of the expert blob) fit a
per-page cost better than a per-instruction one: GPU TLB misses on the expert pool (16 MB of weights per call spread over
20 blobs in a 100 MB pool). This was not measured. The first step of the next attempt is a plain streaming-read kernel
over the same blob layout (`expdec_bench`'s pool):

- contiguous 16 MB versus 20 scattered 0.8 MB blobs;
- 4 KB versus 2 MB fragments (`amdgpu.vm_fragment_size`, read-only check of the host);

to tell whether the expert kernels can go faster at all before rewriting them per format.

# 5. Expert pool: page / TLB hypothesis rejected (`bench/poolbench.hip`)

VM driver parameters (`/sys/module/amdgpu/parameters`): `vm_fragment_size=-1`, `vm_block_size=-1`, `vm_size=-1`,
`vm_update_mode=-1`, `noretry=-1`, `mtype_local=0`; all at the driver defaults. Kernel 7.0.0-48, command line without amdgpu
options.

Streaming-read rooflines on the expert-pool layout. Experts are 811 008 B (IQ2_XXS gate+up+down at 2048 / 512), the pool
has 125 slots (cold reads, L2 8 MB), G = 8 (T=1) or 20 (T=4) experts a call, median over 195 calls:

| Layout | Access | G=8 scattered | G=8 contiguous | G=20 scattered | G=20 contiguous |
|---|---|---|---|---|---|
| packed slots (`hipMalloc`) | whole experts, 16-byte loads | 16.7 us, 389 GB/s | 14.4 us, 449 GB/s | 24.1 us, 672 GB/s | 24.8 us, 653 GB/s |
| packed slots | the gate/up kernel's own row / lane loads only | 16.3 us, 265 GB/s | 15.7 us, 276 GB/s | 23.0 us, 469 GB/s | 23.5 us, 459 GB/s |
| 2 MB-aligned slots | whole experts | 16.1 us | 16.0 us | 29.3 us | 31.8 us |
| `hipExtMallocWithFlags(hipDeviceMallocContiguous)` | whole experts | 15.4 us | 14.4 us | 25.9 us | 25.1 us |

What this shows:

- Scattered and contiguous experts read at the same speed, and 2 MB alignment or a contiguous allocation changes
  nothing. Pages and the TLB are not the limit, and no driver parameter or reboot is needed.
- With exactly the gate/up kernel's loads and no arithmetic, the gate/up reads take 16 us (T=1) and 23 us (T=4). The
  kernel takes 23.9 / 48.6 us. So the gate/up kernel spends about 8 us (T=1) and 25 us (T=4) beyond its own loads,
  and a whole expert streams at 650-670 GB/s when 20 are read together.
- Room left: about 1.5x at T=1 and 2x at T=4 for gate/up.

The six rewrites so far did not get into that gap. The data says the gap is the dot-product work and synchronisation
after the loads (the activation staging, the per-row LDS codebook lookups and the epilogue), not the weight reads.

# 6. Last attempt at the gate/up kernel (phase 9, base `phase6-integ` + the FNV hash) - closed

The hash commit is now on `sdf-p7` (`813bc3780`, cherry-pick of `patches2/0002`), so every variant below was
checked bitwise against the default kernel (same FNV hash at T = 1..4). Gate/up us:

| Variant | IQ2_XXS T1 / T4 | IQ2_S T1 / T4 |
|---|---|---|
| default `native_gu_fused_kernel` | 23.6 / 48.6 | 27.3 / 56.5 |
| W2: 64-lane wave a row, activations in registers (no LDS staging), raw weight words of all 8 rows of a wave loaded first, one barrier per chunk | 150 / 344 (128 VGPRs, 528 B scratch) | 149 / 345 |
| W2 + raw words by shifts (no address taken) | 150 / 343 | 149 / 345 |
| W2 + a ring of 4 rows of raw words | 36.9 / 75.8 | 71.5 / 158.4 |
| default kernel with `__launch_bounds__(256, 3)` | 23.6 / 49.4 | 27.9 / 57.7 |
| default kernel with `__launch_bounds__(256, 4)` (<= 64 VGPRs) | 26.2 / 50.8 | 29.8 / 62.1 |

None reaches 1.2x, so per the instructions the work on this kernel stops here.

Across the nine layouts tried (sections 3, 4 and 6), each of these alone made no difference:

- removing the activation staging and its LDS reads;
- fewer barriers;
- loading the weights earlier (into registers, LDS or L2);
- more waves, or more occupancy at fewer VGPRs;
- one wavefront per row.

Neither did the expert pool's paging (section 5). The default kernel, with 8 rows a warp, 2 calls a lane and the
activations in LDS, is the fastest of the layouts measured.

What is left, not tried:

- the instruction-level view (SQ thread trace / ATT is not available on gfx906 with this rocprofiler; a
  `--save-temps` ISA read of `native_gu_fused_kernel<16>` against the variants would be the next step);
- fusing the SwiGLU + q8_1 epilogue into the down kernel (it is 1 300 of 25 000 cycles of a block: at most ~5 %).

The patch scripts of the variants are in `bench/` (`gu_wave_patch.py`; `gu_w2.py` and the MINB knob are described
here). `iq_kernels.cu` on `sdf-p7` is unchanged from `phase6-integ`.
