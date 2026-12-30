# Qwen4 wide projections on Radeon VII

**30 December 2026 · Offline results.** The [optional overlay](../tools/qwen4-lds243.patch) for Strata v0.2.31 through patch 0067 changes how four wavefronts exchange the last partial sums of a tile. The strongest candidate is the BF16 path. At 17–64 positions its three kernels use 76–79 vector registers per thread, down from 121–126. Both loads and arithmetic still cover the same data. The impact on time, quality and energy requires a Radeon run.

![Compiled register and read counts for 17 to 64 positions](img/qwen4-lds243.svg)

[Compiler table and digests](data/qwen4-lds243.csv) · [Source and code checks](../tools/qwen4_lds243.py) · [CPU replay](../tools/qwen4_lds243.cpp)

## What changes

The [packed weight alignment check](qwen4-load244.md) covers a separate issue in the same source file. Each overlay has its own control.

A window contains positions in **one conversation**. The default lower bound is nine. A tile holds 64 weight rows and either 16 or 32 positions. A 256-thread block divides the dot product into four quarters. Waves 1, 2 and 3 write their partial sums into local data share (LDS). Wave 0 reads them and evaluates `(a + b) + (c + d)`. Every reader needs only the matching lane from each producer.

The original scratch array follows the output matrix. At a fixed row index within a lane, the first eight lanes start 512 bytes apart for 16 positions and 1,024 bytes apart for 32. The new array follows the lane number. Neighbors start 8 or 16 bytes apart, respectively. Clang can read each lane's two or four floats as a vector. An empty assembly statement makes the compiler consume each pair of rows before moving more loads across it. This bounds live values and emits no hardware synchronization instruction. Both workgroup barriers stay in place.

The [Vega ISA reference, page 16](https://docs.amd.com/api/khub/documents/7wRUzLpZ~JcaXrupC32ZVA/content#page=16) describes 32 four-byte banks. For the first eight lanes the original vector starts all have the same word index modulo 32. The new starts have eight distinct indices. That is address arithmetic. Actual bank conflicts, occupancy and latency remain unmeasured.

## What the compiler emitted

Counts below come from the **final exchange only**, after the first workgroup barrier. Each cell lists the original and trial counts in that order. The down kernel also serves the router. A second tile covers positions 33–64.

| Positions | Projection | LDS read instructions | Vector registers per thread | LDS bytes per block |
|---|---|---:|---:|---:|
| 9–16 | BF16 | 27 to 12 | 62 to 61 | 20,480 |
| 9–16 | HC down | 24 to 12 | 64 to 63 | 20,480 |
| 9–16 | HC up | 24 to 12 | 69 to 63 | 20,480 |
| 9–16 | All five quantized paths | 24 to 12 | One extra each | 25,088–27,136 |
| 17–64 | BF16 | 48 to 24 | 126 to 76 | 24,576 |
| 17–64 | HC down | 48 to 24 | 126 to 77 | 24,576 |
| 17–64 | HC up | 48 to 24 | 121 to 79 | 24,576 |
| 17–64 | Q4_K | 48 to 24 | 127 to 128 | 30,720 |
| 17–64 | Q6_K and IQ4_XS | 48 to 24 | 128 to 128 | 31,232 and 29,184 |
| 17–64 | Q5_K and Q8_0 | 48 unchanged | 128 unchanged | 30,720 and 29,184 |

Each producer lane writes 64 or 128 bytes and each reader lane loads 192 or 384 bytes, unchanged. At the larger width the trial replaces 48 pairs of 32-bit reads with 24 `ds_read_b128` instructions. The control already spills seven vector registers in Q5_K and five in Q8_0 at this width. Enabling the vector exchange there increased spills in exploratory builds, so both keep the original code. At 9–16 positions Q6_K also needs four extra scalar registers per wave.

The two trials change six and eight of the 19 compiled kernels, respectively. Every changed kernel retains the original LDS allocation with zero private storage and zero spills. The checker compares all other kernels against the original and verifies the entire compiled-out HIP object byte for byte.

## Reproduce and reverse

The host check reconstructs `gfx906_wide.cu` from the public patches and verifies its blob and exact reversal. It runs the extracted exchange and dense stores with synthetic partial sums. A producer-first CPU schedule checks addressing and the reduction order. It cannot reproduce concurrent execution, a GPU memory race or the preceding matrix products.

Each of the three modes checked **1,124,736 FP32 outputs**, 2,589,696 scratch locations and 9,697,920 untouched output positions. Every width from 9 to 64 is covered, including partial tiles and masked rows. An alternative left-associated sum changes 374,912 control results. Use Clang with C++20 and vector extensions. The last command requires the [pinned Strata sources, LLVM 23.1.8 and ROCm 7.2.4 inputs](qwen4-hip.md#reproduce-locally).

```sh
python3 -B tools/qwen4_lds243.py
python3 -B tools/qwen4_lds243.py --sanitize
python3 -B tools/qwen4_lds243.py --strata "$strata" --inputs "$inputs" --clang "$clangxx"
```

After migration, use isolated builds and apply the overlay after 0067. Set `-DSTRATA_TEST_LDS243=1` for BF16 or `=2` for quantized tiles on the wide translation unit. Leave the definition absent for the control. Run original, one candidate, then original under the same prefix, sampling, clocks, context and placements. Confirm which widths and kernels actually execute. A session with no covered calls provides no evidence about this change. Compare verifier hashes, proposals, accepted tokens, answers, exact file bytes and tool arguments before ranking decode, first-token latency, task time and GPU joules per correct task. Report any concurrent run separately.

Keep the two experiments separate from other overlays. To reverse, return to the original build or reverse the patch and rebuild. This overlay leaves the existing typed weight and activation loads untouched.
