# Preparing IQ1_S byte selectors once per persistent block

**Offline experiments 292 and 295 · DeepSeek V4.1 Flash 1214 Maya-XS · Radeon VII · 30 December 2026.** In each of 15 compiled gate/up paths, the 16 KiB table removes **24 instructions per wave per pass**. An 8 KiB table with paired codes removes **10**. With an assumed 120-block grid that saves **13.05%** and **5.54%** of the modeled instructions respectively against `perm276`. Speed, energy and model quality still require a device test.

![First fill and recurring instruction counts for three layouts and their control at 60, 120 and 180 blocks](img/maya-perm292.svg)

[HIP patch](../tools/maya-perm292.patch) · [Linked kernels](data/maya-perm292.csv) · [Branch paths](data/maya-perm292-paths.csv) · [Grid sizes](data/maya-perm292-work.csv) · [Counter](../tools/maya_perm292.py)

## What changes

The [control](maya-addr276.md) already stops at the last active entry, uses byte permutations and shares two input addresses. Each persistent block loads a grid of 2,048 four-byte entries once, at its first live item. The original loop reads every 256th word per thread. Both new builds read two runs of four adjacent entries per thread. Clang emits two 128-bit global loads per wave in the first-use branch. The input grid still occupies 8 KiB.

* **`perm292-fill`** keeps the packed words in shared memory. It isolates the effect of the new fill.
* **`gate295`** stores a code for each pair of ternary values in one byte. It keeps the original shared memory footprint.
* **`perm292`** splits the two nibble selectors of each byte during that fill. Each subsequent 64-bit shared read supplies both selectors. The sign still comes from the current weight block. This saves two masks and one shift for each of eight grid reads per pass. It doubles the grid space and bytes requested from shared memory.

| Build | Fill instructions per wave | One active input, one wave pass | Five passes, four waves per item¹ | VGPRs at 4 / 5 / 6 slots | Shared bytes per block |
|---|---:|---:|---:|---|---|
| `perm276` | 94 | 156 | 3,567.9 | 74 / 76 / 78 | 8,272 / 8,296 / 8,312 |
| `perm292-fill` | 8 | 156 | 3,567.9 | 74 / 76 / 78 | 8,272 / 8,296 / 8,312 |
| `gate295` | 48 | 146 | 3,367.9 | 71 / 73 / 75 | 8,272 / 8,296 / 8,312 |
| `perm292` | 34 | 132 | 3,087.9 | 79 / 81 / 83 | 16,464 / 16,488 / 16,504 |

¹ Weighted across all active group sizes. The one-input column is a subset. Shared setup of input addresses and group IDs costs another 175.7 instructions per item on average. No build spills registers. All retain both block barriers. Check actual residency, memory stalls and occupancy before choosing a layout.

## How much does the first fill matter?

The [ROCm 7.2.4 calculation](maya-grid296.md#how-the-cap-is-estimated) gives **180 blocks** on a 60-CU gfx906 for all four gate/up builds under the stated assumptions. The other scenarios show sensitivity to smaller launch sizes.

The separate [cap297 experiment](maya-grid296.md#gate-and-up) reduces the four-slot `gate295` kernel from 71 to 64 vector registers. Its modeled grid grows to 240 blocks. The comparison below keeps the original launch sizes fixed.

The [held replay](maya-group261.md) has 65,680 layer visits at widths two through six. Each visit had at least one group assigned to the GPU. Across the 605,668 groups, 365,896 have one active input. This is one mixed prompt and verification sequence. It provides no separate A1, B1 or concurrent-client timings. A width-one launch uses a different, unchanged kernel.

The [pinned kernel](https://github.com/mw00/project-maya/blob/51748ca0ee993e970e7dd15f06bbac624531e102/src/ds4/ds4_iq.cu#L1055-L1074) distributes 2,304 rows in sets of eight. Each group yields 288 items, enough to reach every block in each scenario. The [launcher](https://github.com/mw00/project-maya/blob/51748ca0ee993e970e7dd15f06bbac624531e102/src/ds4/ds4_iq.cu#L2238-L2258) queries occupancy. Actual grids can differ across builds. The model assumes one nonempty grouped launch per visit and equal grid sizes for each comparison.

| Assumed blocks per launch | Control | Vector fill only | Pair codes, 8 KiB | Separate selectors, 16 KiB |
|---:|---:|---:|---:|---:|
| 60 | 3,752.2 | 3,744.4 | 3,548.0 | 3,266.7 |
| 120 | 3,760.6 | 3,745.1 | 3,552.3 | 3,269.8 |
| 180 | 3,769.1 | 3,745.8 | 3,556.7 | 3,272.9 |

Each cell counts wave instructions per eight-row item. Add the first-use branch cost multiplied by four waves, grid size and visit count, then divide that component by 174,432,384 items. At 120 blocks the faster fill alone saves 0.41%. The 16 KiB layout saves 480 recurring instructions per item. These counts omit the common branch test, prologue, scheduling between items, reduction, activation, stores and other kernels. They do not predict elapsed time.

## Paired codes in gate and up projections

The [gate295 patch](../tools/maya-gate295.patch) uses the [same decoder](../tools/maya-code294.cuh) as the [down projection](maya-down293.md#two-ternary-values-in-one-byte). This trial changes only gate and up. It assembles the table index with a byte permutation and reconstructs both signed values from a single four-byte read. The integer scale accounts for the sign before floating-point conversion. The order of the dot products stays the same.

The matched control is `perm292-fill`. The fill costs 40 extra instructions per wave. At 120 blocks that adds 7.23 instructions per item, while the five passes save 200. The net count falls from **3,745.1 to 3,552.3** per item, a **5.15%** reduction. Full paths for four, five and six inputs fall from 276 / 317 / 358 to 266 / 307 / 348. Loop permutations rise from 16 to 24 and scalar registers from 76 / 78 / 80 to 85 / 87 / 89. Vector registers fall by three. Wait sites, vector loads, shared reads and barriers stay the same. The larger scalar register allocation can still affect occupancy.

The [Linux builds](data/maya-gate295-linux.csv) match the packed control when disabled. Enabling the trial changes three kernels. The IQ image uses 768 bytes of former padding, so the length in the bundle header and its digest change. The executable size and host code stay the same. The comparison checks all 1,442 other kernels after accounting for relocated table references. The CPU simulator matched all 206 tables and all the partials listed below. The shared decoder also passed 73,728 isolated products over every signed input byte. Dropping the scale correction failed 4,194,304 weight comparisons.

## Verification and rollback

Both [packed](data/maya-perm292-fill-linux.csv) and [expanded](data/maya-perm292-linux.csv) Linux builds used Clang 23.1.8. The disabled HIP object and executable matched `perm276` byte for byte. Only three of 1,445 kernels changed in the IQ image. The other 32 images and the host code outside the bundle and build ID matched. The comparison checks the encoded register fields separately from the reported register counts.

The [CPU simulator](../tools/maya_lane145_math.py) checked 421,888 grid reads in 206 blocks per trial, 8,388,608 signed codes, and bitwise FP32 inputs to the reductions (11,206,656 grouped, 20,480 sparse or empty, 272,384 fallback). Both passed AddressSanitizer and UndefinedBehaviorSanitizer. Five intentional faults in the masks, shift, selector pair, grid indexing or thread assignment were detected. The simulator ends before the device shuffle and activation.

Use the [source pins](maya-pilot.md#prepare-offline), [Linux inputs](maya-linux.md) and a fresh output directory. With a private route archive, add `--trace "$trace"` to the counter to verify nonempty visits. The default uses the public counts only.

```sh
set -e
python3 -B tools/maya_linux_test.py
python3 -B tools/maya_perm292.py | cmp - docs/data/maya-perm292-work.csv
for arm in perm292-fill gate295 perm292; do
  CXX="$clang" python3 -B tools/maya_lane145_math.py --maya "$maya" --"$arm" --sanitize
  python3 -B tools/maya_linux.py --"$arm" --maya "$maya" --llama "$llama" \
    --inputs "$inputs" --link-inputs "$link_inputs" --clang "$clang" > "$out/$arm.csv"
  cmp "$out/$arm.csv" "docs/data/maya-$arm-linux.csv"
  python3 -B tools/maya_prepare.py --trial "$arm" --maya "$maya" --llama "$llama" --out "$out/$arm"
  python3 -B tools/maya_prepare.py --verify "$out/$arm"
done
```

For `gate295` both builds enable `DS4_TEST_PERM255`, `DS4_TEST_STEP273`, `DS4_TEST_ADDR276` and `DS4_TEST_FILL292`. Only the trial defines `DS4_TEST_GATE295=1`. The down patch stays out of both builds.

After migration, confirm dispatch and grid size and compare exact outputs. Bracket `gate295` with `perm292-fill` controls and the two original layouts with `perm276` controls. [Run A1 and B1 separately](maya-pilot.md#measure-and-roll-back) with the same model, tools and checks. Record accepted tokens per round, decode rate, first-token latency, task time, GPU Wh and joules per token. Keep concurrent clients separate. Return to the paired control to disable the table change or to rank 131 to remove all experimental switches.
