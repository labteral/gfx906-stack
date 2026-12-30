# Preparing IQ1_S byte selectors once per persistent block

**Offline experiment 292 · DeepSeek V4.1 Flash 1214 Maya-XS · Radeon VII · 30 December 2026.** The 16 KiB table removes **24 instructions per wave per pass** in each of 15 compiled gate/up paths. In a replay with a hypothetical 120-block grid, the modeled instruction count falls **13.05%** for the selected work. Speed, energy and model quality still require a device test.

![First-use and recurring instruction costs for two grid layouts and the control, with three grid-size assumptions](img/maya-perm292.svg)

[HIP patch](../tools/maya-perm292.patch) · [Linked kernels](data/maya-perm292.csv) · [Branch paths](data/maya-perm292-paths.csv) · [Grid sizes](data/maya-perm292-work.csv) · [Counter](../tools/maya_perm292.py)

## What changes

The [control](maya-addr276.md) already stops at the last active entry, uses byte permutations and shares two input addresses. Each persistent block loads a grid of 2,048 four-byte entries once, at its first live item. The original loop reads every 256th word per thread. Both new builds read two runs of four adjacent entries per thread. Clang emits two 128-bit global loads per wave in the first-use branch. The input grid still occupies 8 KiB.

* **`perm292-fill`** keeps the packed words in shared memory. It isolates the effect of the new fill.
* **`perm292`** splits the two nibble selectors of each byte during that fill. Each subsequent 64-bit shared read supplies both selectors. The sign still comes from the current weight block. This saves two masks and one shift for each of eight grid reads per pass. It doubles the grid space and bytes requested from shared memory.

| Build | Fill instructions per wave | One active input, one wave pass | Five passes, four waves per item¹ | VGPRs at 4 / 5 / 6 slots | Shared bytes per block |
|---|---:|---:|---:|---|---|
| `perm276` | 94 | 156 | 3,567.9 | 74 / 76 / 78 | 8,272 / 8,296 / 8,312 |
| `perm292-fill` | 8 | 156 | 3,567.9 | 74 / 76 / 78 | 8,272 / 8,296 / 8,312 |
| `perm292` | 34 | 132 | 3,087.9 | 79 / 81 / 83 | 16,464 / 16,488 / 16,504 |

¹ Weighted across all active group sizes. The one-input column is a subset. Shared setup of input addresses and group IDs costs another 175.7 instructions per item on average. No build spills registers. All retain both block barriers. Check actual residency, memory stalls and occupancy before choosing a layout.

## How much does the first fill matter?

The [held replay](maya-group261.md) has 65,680 layer visits at widths two through six. Each visit had at least one group assigned to the GPU. Across the 605,668 groups, 365,896 have one active input. This is one mixed prompt and verification sequence. It provides no separate A1, B1 or concurrent-client timings. A width-one launch uses a different, unchanged kernel.

The [pinned kernel](https://github.com/mw00/project-maya/blob/51748ca0ee993e970e7dd15f06bbac624531e102/src/ds4/ds4_iq.cu#L1055-L1074) distributes 2,304 rows in sets of eight. Each group yields 288 items, enough to reach every block in each scenario. The [launcher](https://github.com/mw00/project-maya/blob/51748ca0ee993e970e7dd15f06bbac624531e102/src/ds4/ds4_iq.cu#L2238-L2258) queries occupancy. Actual grids can differ across builds. The model assumes one nonempty grouped launch per visit and equal grid sizes for each comparison.

| Assumed blocks per launch | Control | Vector fill only | Prepared selectors | Reduction vs control |
|---:|---:|---:|---:|---:|
| 60 | 3,752.2 | 3,744.4 | 3,266.7 | 12.94% |
| 120 | 3,760.6 | 3,745.1 | 3,269.8 | 13.05% |
| 180 | 3,769.1 | 3,745.8 | 3,272.9 | 13.17% |

Each cell counts wave instructions per eight-row item. Add the first-use branch cost multiplied by four waves, grid size and visit count, then divide that component by 174,432,384 items. At 120 blocks the faster fill alone saves 0.41%. The 16 KiB layout saves 480 recurring instructions per item. These counts omit the common branch test, prologue, scheduling between items, reduction, activation, stores and other kernels. They do not predict elapsed time.

## Verification and rollback

Both [packed](data/maya-perm292-fill-linux.csv) and [expanded](data/maya-perm292-linux.csv) Linux builds used Clang 23.1.8. The disabled HIP object and executable matched `perm276` byte for byte. Only three of 1,445 kernels changed in the IQ image. The other 32 images and the host code outside the bundle and build ID matched. The comparison checks the encoded register fields separately from the reported register counts.

The [CPU simulator](../tools/maya_lane145_math.py) checked 421,888 grid reads in 206 blocks per trial, 8,388,608 signed codes, and bitwise FP32 inputs to the reductions (11,206,656 grouped, 20,480 sparse or empty, 272,384 fallback). Both passed AddressSanitizer and UndefinedBehaviorSanitizer. Five intentional faults in the masks, shift, selector pair, grid indexing or thread assignment were detected. The simulator ends before the device shuffle and activation.

Use the [source pins](maya-pilot.md#prepare-offline), [Linux inputs](maya-linux.md) and a fresh output directory. With a private route archive, add `--trace "$trace"` to the counter to verify nonempty visits. The default uses the public counts only.

```sh
set -e
python3 -B tools/maya_linux_test.py
python3 -B tools/maya_perm292.py | cmp - docs/data/maya-perm292-work.csv
for arm in perm292-fill perm292; do
  CXX="$clang" python3 -B tools/maya_lane145_math.py --maya "$maya" --"$arm" --sanitize
  python3 -B tools/maya_linux.py --"$arm" --maya "$maya" --llama "$llama" \
    --inputs "$inputs" --link-inputs "$link_inputs" --clang "$clang" > "$out/$arm.csv"
  cmp "$out/$arm.csv" "docs/data/maya-$arm-linux.csv"
  python3 -B tools/maya_prepare.py --trial "$arm" --maya "$maya" --llama "$llama" --out "$out/$arm"
  python3 -B tools/maya_prepare.py --verify "$out/$arm"
done
```

After migration, confirm dispatch and grid size, compare exact outputs, then time each layout between two `perm276` controls. [Run A1 and B1 separately](maya-pilot.md#measure-and-roll-back) with the same model, tools and checks. Record accepted tokens per round, decode rate, first-token latency, task time, GPU Wh and joules per token. Keep concurrent clients separate. Return to the paired control to disable the table change or to rank 131 to remove all experimental switches.
