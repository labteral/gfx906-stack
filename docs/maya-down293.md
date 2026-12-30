# Preparing the IQ1_S expert output on Radeon VII

**Offline experiment 293 · DeepSeek V4.1 Flash 1214 Maya-XS · 30 December 2026.** The 8 KiB table cuts the modeled instruction count by **20.7%** at 120 blocks per launch. Expanding it to 16 KiB raises that saving to **29.1%**. The wider version reserves more registers and shared memory. Test the smaller one first. Neither has a Radeon timing or a live quality result.

![Modeled instruction counts and wait sites with compiler register counts and shared bytes for the three builds](img/maya-down293.svg)

[HIP patch](../tools/maya-down293.patch) · [Linked kernels](data/maya-down293.csv) · [All paths](data/maya-down293-paths.csv) · [Grid sizes](data/maya-down293-work.csv) · [Counter](../tools/maya_down293.py)

## What changes

The [control](maya-stop272.md) already stops at the last active slot. Both trials keep that exit, prepare the Q8 data and scale addresses once per active slot and use the existing barriers to share them. The 256 threads also load two runs of four grid entries each on first use. Eight byte permutations decode each IQ1_S subblock. The sign still comes from the current weight block. Each slot still executes eight signed dot products and a single update to the selected FP32 accumulator. The two alternating sums merge in the original order.

| Build | First fill per wave | One active slot at capacity 4 / 5 / 6 | Full group at capacity 4 / 5 / 6 | Encoded VGPR allocation per thread |
|---|---:|---|---|---|
| `stop272` | 94 | 121 / 112 / 112 | 220 / 245 / 279 | 48 / 60 / 64 |
| `down293-8k` | 8 | 92 / 92 / 93 | 179 / 209 / 240 | 60 / 64 / 64 |
| `down293` | 34 | 80 / 80 / 80 | 167 / 197 / 227 | 68 / 68 / 68 |

The middle columns count instructions on a single wave per pass. The 8 KiB trial extracts the two selectors from a packed word inside the loop. The 16 KiB trial splits them once during the fill. Each of four 64-bit reads then supplies a pair of selectors. This doubles the bytes requested for the grid reads. The linked descriptor reserves 17 groups of four vector registers in all three wide kernels even though the compiler reports 61, 63 and 66 used. Neither build spills. Both use two barriers and one 128-bit shared read per active slot to fetch the two addresses.

## How much work changes

The [held mix](data/maya-pick271-work.csv) contains **430,835** GPU groups and **661,938** active slots in the 28 layers with IQ1_S down weights at window widths two through six. One slot is active in 264,085 groups. These are positions in a single mixed prompt and verification sequence. They do not measure separate A1 or B1 sessions or concurrent clients. The [gate and up trial](maya-perm292.md) covers a different set of layers and has a different control. Its percentages cannot be added to these.

Each group has 160 items of 32 output rows. Each item takes four waves through nine passes over 2,304 columns. Count the grouped path from the first barrier to the loop header separately for the wave that publishes addresses and its three followers. All nine passes reach the same exit test. Add first-use work once per wave per block across 45,976 nonempty layer visits. Divide by 68,933,600 items. The optional private replay checks the nonempty assumption. The public aggregates reproduce the estimates below.

| Assumed blocks per launch | Control | 8 KiB | 16 KiB | 8 KiB reduction | 16 KiB reduction |
|---:|---:|---:|---:|---:|---:|
| 60 | 5,112.6 | 4,067.1 | 3,631.2 | 20.45% | 28.98% |
| 120 | 5,127.6 | 4,068.4 | 3,636.6 | 20.66% | 29.08% |
| 160 | 5,137.7 | 4,069.3 | 3,640.3 | 20.80% | 29.15% |

The three grids fit even one active group. Maya selects the actual persistent grid using device occupancy. It can differ between arms. Counts include the fill, the specified setup path and the dot loop. They omit the common fill test, prologue, scheduling between items, final reductions, stores, other kernels and CPU work. A wait site may find its inputs ready. Counts alone give no speed or energy estimate.

## Reproduce and roll back

Use the [pinned sources](maya-pilot.md#prepare-offline), [link inputs and compiler](maya-linux.md) and a fresh output directory. Both trials apply `maya-stop272.patch` first and enable `DS4_TEST_STOP272=1` on both sides. Enable exactly one of `DS4_TEST_DOWN293_8K=1` and `DS4_TEST_DOWN293=1` on the trial side. The [8 KiB](data/maya-down293-8k-linux.csv) and [16 KiB](data/maya-down293-linux.csv) builds each changed three of the 1,445 kernels in the IQ image. The other 32 images matched. The disabled object and executable matched `stop272` byte for byte. The executable shrank by one 4,096-byte page in both trials, changing offsets in the linked file. Removing the HIP bundle from the two input objects yielded identical host bytes.

The [CPU simulator](../tools/maya_pick271_math.py) ran the actual loop with serialized lanes under AddressSanitizer and UndefinedBehaviorSanitizer. Each trial matched both ordered partials and the merged sums across 188 cases, including IQ2_XXS fallbacks. It exercised 20,533,248 byte permutations and 904,192 row publications in the simulation. Substituting the first row for other slots broke the comparisons. Device synchronization, model quality and energy still need hardware checks.

```sh
python3 -B tools/maya_down293.py | cmp - docs/data/maya-down293-work.csv
for arm in down293-8k down293; do
  CXX="$clang" python3 -B tools/maya_pick271_math.py --maya "$maya" --"$arm" --sanitize
  python3 -B tools/maya_linux.py --"$arm" --maya "$maya" --llama "$llama" \
    --inputs "$inputs" --link-inputs "$link_inputs" --clang "$clang" > "$out/$arm.csv"
  cmp "$out/$arm.csv" "docs/data/maya-$arm-linux.csv"
  python3 -B tools/maya_prepare.py --trial "$arm" --maya "$maya" --llama "$llama" --out "$out/$arm"
  python3 -B tools/maya_prepare.py --verify "$out/$arm"
done
```

After migration, confirm dispatch, grid dimensions, active waves and exact outputs. Bracket each trial with `stop272` controls. [Measure A1 and B1 separately](maya-pilot.md#measure-and-roll-back) with the same prompts, tools, file checks and tests. Track accepted tokens per round, decode rate, first-token latency, task time, GPU Wh and joules per token. Keep concurrent-client results separate. Restore `stop272` to undo this change and rank 131 to remove all experimental switches.
