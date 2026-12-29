# Qwen4 staged expert launches on gfx906

[Experiment 154](../tools/qwen4_staged154.patch) changes one host-side grid bound in Strata's verifier. The target is [Qwen4-35B-A3B UD-IQ4_XS](report-qwen4-gfx906.md) with some experts in RAM. The gate/up projection uses IQ4_XS and the down projection uses Q4_K. This test is independent of the [vocabulary head](qwen4-head.md), the fully resident IQ2_S model and concurrent serving.

## Where the empty work comes from

Each position selects eight experts. Strata reserves space for all eight entries even if some experts are already on the GPU. The host can admit at most 16 distinct transfers into its staging area, or eight in each half of a split capture. Previously the two staged kernels still launched for every possible entry. Excess blocks exit before doing any arithmetic.

In experimental mode 8 the staged gate/up grid has 16 tiles per group and down has 32. The candidate uses `min(8 × positions, staging slots)` groups for both. Positions count rows in the current part of a verification window, not clients.

| Positions in part | Staging slots | Old groups | New groups | Gate/up + down blocks before | After |
|---:|---:|---:|---:|---:|---:|
| 1 | 16 | 8 | 8 | 384 | 384 |
| 2 | 16 | 16 | 16 | 768 | 768 |
| 3 | 16 | 24 | 16 | 1,152 | 768 |
| 4 | 16 | 32 | 16 | 1,536 | 768 |
| 4 in one half | 8 | 32 | 8 | 1,536 | 384 |

The table is a launch calculation. Early returns already made some of these blocks cheap. Time, memory traffic, quality and energy still require measurements on a Radeon VII.

## Why the work still fits

The [pinned series](../engines/strata/patches) ends at 0067 for this experiment. Source paths below are relative to the patched `engine/` tree.

* `include/strata/core/verify.hpp` sets `kStagingBlobs` to 16. In `src/core/verify.cpp`, `set_plan_slot` assigns a full pool or half to each part.
* In `src/core/expert_source.cpp`, both ordinary and adaptive transfers check the capacity before incrementing the number of fetches. The host writes that number to `counts[2]`.
* In `src/kernels/cuda/iq_kernels.cu` both kernels check the group count before processing a tile. Entry indices can include earlier resident hits. Reducing the **entry** capacity would change scratch addressing. The patch changes only the bound for **groups**. Entry capacity, absolute offsets, resident grids, synchronization and arithmetic stay fixed.
* The switch applies only to the 40-layer native model, 2,048 inputs, 512 intermediate channels, 256 experts, eight picks and the specified format pair. Batch, tree, peer, device planner, alternative transfer modes and unsupported shapes keep their original launch bounds.

## Offline evidence

The [CPU test](../tools/qwen4_staged154.cpp) executes the extracted planning and dispatch logic with synthetic memory providers. It compares all active group ranges and scratch offsets, exercises both Q4S build branches and checks the unmodified fallbacks. Every compiled width limit from the set 8, 12, 16, 32 and 64 was tested. The 9,071 plans included 3,453 mixed hit/miss plans. The sweep covered 34,021 groups spanning multiple chunks. The normal and address/undefined behavior sanitizer runs passed.

The [build check](../tools/qwen4_staged154.py) also compiled both full Linux x86-64 verifier objects and both HIP expert translation units with LLVM/LLD 23.1.8. The grouped call signatures matched and all 9,892,864 bytes of the gfx906 code object matched. The test verified byte-exact patch reversal.

```sh
python3 -B tools/qwen4_staged154.py --strata "$strata"
python3 -B tools/qwen4_staged154.py --strata "$strata" --inputs "$inputs" \
    --clang clang++ --sanitize
```

Use a local repository containing the [pinned Strata revision](../engines/strata/UPSTREAM) and the [cached HIP inputs](qwen4-hip.md#reproduce-locally) for the second command. The first uses only a host compiler.

## Hardware trial and rollback

Apply the patch after 0067 in an isolated build. Select partial residency, `--pcie-mode kernel` and `STRATA_EXP_MODE=8` for all three processes. Leave `STRATA_GROUPED_V1` unset. Set `STRATA_GFX906_STAGED154=1` before graph capture only in the middle process. Restart between runs. Check grid dimensions on actual misses and compare fixed-prefix outputs, task correctness, single-session decode, time to first token, task time, GPU Wh and joules per output token. Record residency and request widths. A run with all experts resident cannot establish a benefit.

Unset the test variable and restart for the original bounds. Reverse the standalone patch and rebuild to remove it. The packaged series stays unchanged.
