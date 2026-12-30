# Can four-slot expert kernels keep another block?

**Offline experiments 296 and 297 · DeepSeek V4.1 Flash 1214 Maya-XS · Radeon VII · 30 December 2026.** For 60 compute units, the ROCm 7.2.4 calculation gives **240 to 300 blocks for down** and **180 to 240 for gate and up**. Each build changes one kernel. The extra blocks could hide memory latency, but they prepare more tables and each dot loop does more work. GPU timing, energy, actual occupancy and task quality are still open.

![Down and gate/up kernels compared separately by loop work, modeled blocks per compute unit and total first fills](img/maya-grid296.svg)

## Down projection

[HIP patch](../tools/maya-grid296.patch) · [Linked kernels](data/maya-grid296.csv) · [Loop paths](data/maya-grid296-paths.csv) · [All grid estimates](data/maya-grid296-work.csv) · [Linux digests](data/maya-grid296-linux.csv)

Use [code294](maya-down293.md#two-ternary-values-in-one-byte) as the matched control. Both builds store two ternary values per selector byte in an 8 KiB table. Both prepare the same input addresses and process the active entries in the same order. Only the four-slot persistent down kernel changes. It handles groups in windows of two, three or four positions when the [paired dispatch](maya-pick271.md) is active.

| Four-slot IQ1_S down | code294 | grid296 |
|---|---:|---:|
| Vector registers reported / reserved | 57 / 60 | 48 / 48 |
| Scalar registers reported | 64 | 63 |
| Shared bytes per block | 8,272 | 8,272 |
| Blocks per compute unit, modeled | 4 | 5 |
| Instructions per wave pass, one to four live entries | 87 / 117 / 147 / 174 | 90 / 120 / 150 / 177 |
| Row setup, first wave / each follower | 55 / 34 | 57 / 36 |
| Setup wait sites, first wave / each follower | 2 / 1 | 3 / 2 |
| Loop instructions per 32 rows, weighted | 3,596.45 | 3,704.45 |
| Items per table fill, modeled | 5.448 | 4.358 |

The [patch](../tools/maya-grid296.patch) moves the first table load above the persistent loop for blocks with work. This shortens the lifetime of the two source addresses. The first entry ID is uniform after the second barrier. A wave reads it into a scalar register once. The [HIP launch bound](https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_cpp_language_extensions.html#min-warps-per-execution-unit) asks the compiler for five waves per SIMD only for this specialization. Applying the bound alone caused spills in preliminary builds.

With four waves and nine passes, the extra three instructions cost **108 per item** in the dot loop. Setup adds another eight per item. One mixed prompt and verification replay had **36,260 layer visits, 296,321 groups and 47,411,360 items** for this kernel. At the modeled grid sizes, table fills rise from 8,702,400 to 10,878,000. The difference is 2,175,600 reads of an 8 KiB table across all visits. Cache reuse determines the HBM traffic. A block that only encounters holes in a sparse plan can now prepare an unused table. Blocks outside the live range still skip it.

The chart counts the dot loop alone. The [earlier equal-grid estimates](maya-down293.md#how-much-work-changes) also include setup and a separate first-use branch. In the new build the compiler interleaves initialization and table loads. The replay has no separate A1, B1 or concurrent-client measurements.

## Gate and up

[HIP patch](../tools/maya-cap297.patch) · [Linked kernels](data/maya-cap297.csv) · [Loop paths](data/maya-cap297-paths.csv) · [All grid estimates](data/maya-grid296-work.csv) · [Linux digests](data/maya-cap297-linux.csv)

The independent `cap297` build starts from [gate295](maya-perm292.md#paired-codes-in-gate-and-up-projections). Both projections have the same row stride. The kernel obtains the second row address by adding the signed displacement between the two matrix starts to the first row address. It also loads the table before the persistent loop and asks for four waves per SIMD in this specialization. The five- and six-slot kernels stay unchanged.

| Four-slot IQ1_S gate and up | gate295 | cap297 |
|---|---:|---:|
| Vector registers reported / reserved | 71 / 72 | 64 / 64 |
| Scalar registers reported | 85 | 82 |
| Shared bytes per block | 8,272 | 8,272 |
| Spills | 0 | 0 |
| Blocks per compute unit, modeled | 3 | 4 |
| Static instructions in the kernel | 1,117 | 1,108 |
| Instructions per wave pass, one to four live entries | 146 / 187 / 228 / 266 | 150 / 191 / 232 / 270 |
| Wait sites per pass, one to four live entries | 3 / 5 / 7 / 9 | 3 / 5 / 7 / 9 |
| Row setup, first wave / each follower | 58 / 35 | 58 / 35 |
| Loop instructions per 8 row pairs, weighted | 3,280.45 | 3,360.45 |
| Items per table fill, modeled | 12.872 | 9.654 |

The shorter binary sequence costs **80 more instructions per item** in the repeated loop, four per wave for four waves and five passes. The mixed replay contains **51,800 layer visits, 416,743 groups and 120,021,984 items** in this case. A larger grid raises estimated fills from 9,324,000 to 12,432,000. The trade-off depends on how much time the waves spend waiting for data. Check both choices independently against their own controls.

With the earlier fill, a block assigned only empty plan entries can read 8 KiB and write its table without reaching a barrier. The simulator checks that table after all lanes exit. Blocks past the last assigned tile still skip it. The two extra tests put the up matrix first and point both roles to the same address. All **5,603,328 FP32 partials** in those tests matched bit for bit before the lane reduction. The complete run checked 690 block tables and 15 switch or target fallbacks under ASan and UBSan.

## How the cap is estimated

The [counter](../tools/maya_grid296.py) reads the linked resource and path tables. It follows the [ROCm 7.2.4 occupancy calculation](https://github.com/ROCm/rocm-systems/blob/97f5574fe2fdc7bef44fb01545347912ee9f1779/projects/clr/hipamd/src/hip_platform.cpp#L394-L447) with the following assumptions.

* A [60-CU Radeon VII](report-prefill-gemm.md) uses four SIMDs per compute unit, wave64 and 64 KiB of shared memory per unit. The [gfx906 architecture table](https://rocm.docs.amd.com/en/latest/reference/gpu-specs.html) lists the same resources for MI50. The kernel uses 256 threads and zero dynamic shared bytes.
* ROCm reads [register counts from kernel metadata](https://github.com/ROCm/rocm-systems/blob/97f5574fe2fdc7bef44fb01545347912ee9f1779/projects/clr/rocclr/device/devkernel.cpp#L548-L556). On gfx906, [256 vector registers per SIMD in groups of four](https://github.com/ROCm/llvm-project/blob/f58b06dce1f9c15707c5f808fd002e18c2accf7e/llvm/lib/Target/AMDGPU/Utils/AMDGPUBaseInfo.cpp#L1249-L1294) and [800 scalar registers](https://github.com/ROCm/rocm-systems/blob/97f5574fe2fdc7bef44fb01545347912ee9f1779/projects/clr/rocclr/device/rocm/rocdevice.cpp#L1632-L1638) in groups of 16 limit waves. Cap the result at eight waves per SIMD and apply the shared memory limit. The tool also checks the vector allocation encoded in the descriptor. For the wide down table all three descriptors reserve 68 registers.
* Maya [queries the limit once per device and kernel](https://github.com/mw00/project-maya/blob/51748ca0ee993e970e7dd15f06bbac624531e102/src/ds4/ds4_iq.cu#L2238-L2258) and caps the launch by the requested item count. A failed or zero query can instead give one block per requested item. The estimates assume a successful query and one grouped launch per visit. In the private replay each selected visit had at least two live groups, enough to occupy every modeled block with 160 down or 288 gate/up items per group. Only pooled counts are published.

These assumptions give three blocks per compute unit for the four [earlier gate/up variants](maya-perm292.md). Only `cap297` reaches four on the four-slot path. In down, the 16 KiB table plus row storage limits residency to three blocks per compute unit. The 8 KiB pair builds retain four at capacities five and six. These are resource bounds. Scheduling, other streams, tail effects and actual time spent waiting require a device trace.

## Reproduce and roll back

The [HIP module check](gfx906-occupancy300.md) reproduces these four device images offline. After migration it can query the reported block limits on the test card before running the engine.

The [synthetic launch test](gfx906-probe308.md) adds the unmodified IQ module as a third reference and checks each projection without a model server.

Use the [source pins](maya-pilot.md#prepare-offline), [Linux inputs](maya-linux.md) and a fresh output directory. With a private route archive, add `--trace "$trace"` to the counter to verify the two-group floor independently.

```sh
set -e
python3 -B tools/maya_linux_test.py
python3 -B tools/maya_grid296.py | cmp - docs/data/maya-grid296-work.csv
CXX="$clang" python3 -B tools/maya_pick271_math.py --maya "$maya" --grid296 --sanitize
python3 -B tools/maya_linux.py --grid296 --maya "$maya" --llama "$llama" \
  --inputs "$inputs" --link-inputs "$link_inputs" --clang "$clang" > "$out/grid296.csv"
cmp "$out/grid296.csv" docs/data/maya-grid296-linux.csv
python3 -B tools/maya_prepare.py --trial grid296 --maya "$maya" --llama "$llama" --out "$out/grid296"
python3 -B tools/maya_prepare.py --verify "$out/grid296"
CXX="$clang" python3 -B tools/maya_lane145_math.py --maya "$maya" --cap297 --sanitize
python3 -B tools/maya_linux.py --cap297 --maya "$maya" --llama "$llama" \
  --inputs "$inputs" --link-inputs "$link_inputs" --clang "$clang" > "$out/cap297.csv"
cmp "$out/cap297.csv" docs/data/maya-cap297-linux.csv
python3 -B tools/maya_prepare.py --trial cap297 --maya "$maya" --llama "$llama" --out "$out/cap297"
python3 -B tools/maya_prepare.py --verify "$out/cap297"
```

Each Linux comparison verifies one changed kernel, 1,444 unchanged neighbors, the two table references 4,096 bytes apart, host code and the 32 other device images. The down simulator matched 3,624,960 live partials and 1,812,480 sums across 188 cases. It checked 52 additional grid cases and 331,264 first-entry reads, including repeated calls. It models the value read by each lane. Hardware synchronization and broadcasts still need testing.

After migration, check the exact kernel and observed grid for each build. Compare fixed-prefix outputs and placement before timing. Bracket `grid296` with `code294` runs and `cap297` with `gate295` runs. [Test A1 and B1 separately](maya-pilot.md#measure-and-roll-back) with exact tool results, file bytes and tests. Track tokens per round, decode rate, first-token latency, task time, GPU Wh and joules per correct task. Keep concurrent runs separate. To roll back, remove `DS4_TEST_GRID296=1` or `DS4_TEST_CAP297=1` from the respective trial and rebuild the paired control. Return to rank 131 to remove all experimental switches.
