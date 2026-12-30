# Preparing the IQ1_S expert output on Radeon VII

**Offline experiments 293 and 294 · DeepSeek V4.1 Flash 1214 Maya-XS · 30 December 2026.** The first 8 KiB table cuts the modeled instruction count by **20.7%** at 120 blocks per launch. Pair codes raise that saving to **24.1%** in the same space. The 16 KiB table saves **29.1%** and reserves more registers. Test the two smaller versions first. All three await Radeon timing and live quality checks.

![Modeled instruction counts and wait sites with compiler register counts and shared bytes for four builds](img/maya-down293.svg)

[HIP patch](../tools/maya-down293.patch) · [Linked kernels](data/maya-down293.csv) · [All paths](data/maya-down293-paths.csv) · [Grid sizes](data/maya-down293-work.csv) · [Counter](../tools/maya_down293.py)

## What changes

The [control](maya-stop272.md) already stops at the last active slot. All three trials keep that exit, prepare the Q8 data and scale addresses once per active slot and use the existing barriers to share them. The 256 threads also load two runs of four grid entries each on first use. Eight byte permutations decode each IQ1_S subblock. The sign still comes from the current weight block. Each slot still executes eight signed dot products and a single update to the selected FP32 accumulator. The two alternating sums merge in the original order.

| Build | First fill per wave | One active slot at capacity 4 / 5 / 6 | Full group at capacity 4 / 5 / 6 | Encoded VGPR allocation per thread |
|---|---:|---|---|---|
| `stop272` | 94 | 121 / 112 / 112 | 220 / 245 / 279 | 48 / 60 / 64 |
| `down293-8k` | 8 | 92 / 92 / 93 | 179 / 209 / 240 | 60 / 64 / 64 |
| `code294` | 48 | 87 / 87 / 87 | 174 / 204 / 234 | 60 / 60 / 64 |
| `down293` | 34 | 80 / 80 / 80 | 167 / 197 / 227 | 68 / 68 / 68 |

The middle columns count instructions on a single wave per pass. The first 8 KiB trial extracts the two selectors from a packed word inside the loop. The 16 KiB trial splits them once during the fill. Each of four 64-bit reads then supplies a pair of selectors. This doubles the bytes requested for the grid reads. The linked descriptor reserves 17 groups of four vector registers in all three wide kernels even though the compiler reports 61, 63 and 66 used. None of these trials spills. All use two barriers and one 128-bit shared read per active slot to fetch the two addresses.

## Two ternary values in one byte

[Experiment 294](../tools/maya-code294.patch) starts with `down293-8k`. During the first fill, each byte holds two digits `a` and `b` between 0 and 2. The [device helper](../tools/maya-code294.cuh) maps `a + 3b` to one of nine selector codes. Two byte permutations read the same code with different palettes to reconstruct both values. Four further permutations assemble the indices for each 32-weight subblock.

The center pair uses code 255. In the [Vega instruction reference, opcode 493](https://docs.amd.com/api/khub/documents/7wRUzLpZ~JcaXrupC32ZVA/content#page=174), selectors 13 and above give a byte of all ones. This supplies the signed value −1 even when the code is inverted to 248. For a digit `t`, the negative offset gives `8(t − 1) − 1`. Inverting the low three selector bits replaces both digits with `2 − t`. Negating the integer scale then gives `8(t − 1) + 1` before floating-point conversion. This preserves a zero dot product as well. The model weights, FP16 scale, routing and reduction order stay fixed.

The extra 40 first-use instructions per wave cost 12.8 instructions per item at 120 blocks. The loop saves 187.9 and setup saves 0.2. The result is **4.3% less modeled work than `down293-8k`**. Both have 152.3 wait sites per item. The pair decoder uses eight more scalar registers per wave according to the compiler, with the same encoded scalar allocation. Its four extra permutations per pass can still cost time.

The [CPU test](../tools/maya_code294_math.hpp) checks all 6,561 input words, 73,728 isolated products covering both sides of each pair, both signs, all eight scales and every signed byte, then 8,388,608 effective weights against ggml. Ignoring the scale inversion fails 4,194,304 comparisons. The 188 ordered-sum cases also passed with sanitizers. The [linked build](data/maya-code294-linux.csv) matched `down293-8k` when disabled, including the host object. Enabling it changed the same three kernels and added one page to the executable.

The [gate and up comparison](maya-perm292.md#paired-codes-in-gate-and-up-projections) uses the same helper with a separate control. Run the two experiments independently to isolate each projection.

## How much work changes

The [occupancy comparison](maya-grid296.md) applies the ROCm 7.2.4 grid calculation to each build. It also checks a four-slot kernel with 48 vector registers and a different first fill. The equal-grid scenarios below isolate the earlier table changes.

The [held mix](data/maya-pick271-work.csv) contains **430,835** GPU groups and **661,938** active slots in the 28 layers with IQ1_S down weights at window widths two through six. One slot is active in 264,085 groups. These are positions in a single mixed prompt and verification sequence. They do not measure separate A1 or B1 sessions or concurrent clients. The [gate and up trial](maya-perm292.md) covers a different set of layers and has a different control. Its percentages cannot be added to these.

Each group has 160 items of 32 output rows. Each item takes four waves through nine passes over 2,304 columns. Count the grouped path from the first barrier to the loop header separately for the wave that publishes addresses and its three followers. All nine passes reach the same exit test. Add first-use work once per wave per block across 45,976 nonempty layer visits. Divide by 68,933,600 items. The optional private replay checks the nonempty assumption. The public aggregates reproduce the estimates below.

| Assumed blocks per launch | Control | Staged 8 KiB | Pair codes 8 KiB | Staged 16 KiB |
|---:|---:|---:|---:|---:|
| 60 | 5,112.6 | 4,067.1 | 3,885.4 | 3,631.2 |
| 120 | 5,127.6 | 4,068.4 | 3,893.1 | 3,636.6 |
| 160 | 5,137.7 | 4,069.3 | 3,898.2 | 3,640.3 |

The three grids fit even one active group. Maya selects the actual persistent grid using device occupancy. It can differ between arms. Counts include the fill, the specified setup path and the dot loop. They omit the common fill test, prologue, scheduling between items, final reductions, stores, other kernels and CPU work. A wait site may find its inputs ready. Counts alone give no speed or energy estimate.

## Reproduce and roll back

Use the [pinned sources](maya-pilot.md#prepare-offline), [link inputs and compiler](maya-linux.md) and a fresh output directory. Both original trials apply `maya-stop272.patch` first and enable `DS4_TEST_STOP272=1` on both sides. Enable exactly one of `DS4_TEST_DOWN293_8K=1` and `DS4_TEST_DOWN293=1` on the trial side. The [8 KiB](data/maya-down293-8k-linux.csv) and [16 KiB](data/maya-down293-linux.csv) builds each changed three of the 1,445 kernels in the IQ image. The other 32 images matched. The disabled object and executable matched `stop272` byte for byte. The executable shrank by one 4,096-byte page in both trials, changing offsets in the linked file. Removing the HIP bundle from the two input objects yielded identical host bytes.

For experiment 293 the [CPU simulator](../tools/maya_pick271_math.py) ran the actual loop with serialized lanes under AddressSanitizer and UndefinedBehaviorSanitizer. Each trial matched both ordered partials and the merged sums across 188 cases, including IQ2_XXS fallbacks. It exercised 20,533,248 byte permutations and 904,192 row publications in the simulation. Substituting the first row for other slots broke the comparisons. Device synchronization, model quality and energy still need hardware checks.

```sh
python3 -B tools/maya_down293.py | cmp - docs/data/maya-down293-work.csv
for arm in down293-8k code294 down293; do
  CXX="$clang" python3 -B tools/maya_pick271_math.py --maya "$maya" --"$arm" --sanitize
  python3 -B tools/maya_linux.py --"$arm" --maya "$maya" --llama "$llama" \
    --inputs "$inputs" --link-inputs "$link_inputs" --clang "$clang" > "$out/$arm.csv"
  cmp "$out/$arm.csv" "docs/data/maya-$arm-linux.csv"
  python3 -B tools/maya_prepare.py --trial "$arm" --maya "$maya" --llama "$llama" --out "$out/$arm"
  python3 -B tools/maya_prepare.py --verify "$out/$arm"
done
```

For `code294` the preparation tool adds the helper and enables `DS4_TEST_DOWN293_8K=1` on both sides. Only the trial defines `DS4_TEST_CODE294=1`. After migration, confirm dispatch, grid dimensions, active waves and exact outputs. Bracket `code294` with `down293-8k` controls and both original trials with `stop272` controls. [Measure A1 and B1 separately](maya-pilot.md#measure-and-roll-back) with the same prompts, tools, file checks and tests. Track accepted tokens per round, decode rate, first-token latency, task time, GPU Wh and joules per token. Keep concurrent-client results separate. Restore the paired control to undo each change and rank 131 to remove all experimental switches.
