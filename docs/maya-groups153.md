# Active groups in the IQ2_XXS down projection

**Offline experiment 153, 29 December 2026.** Twelve of the 40 DeepSeek V4.1 Flash 1214 trunk layers use IQ2_XXS weights for the last expert projection. The original paired launch schedules one set of blocks for every possible selection. Each block checks the group count on the device and returns early for unused groups. The [candidate](../tools/maya-groups153.patch) uses the engine's existing persistent loop to distribute tiles of active groups over a smaller grid. The separate IQ1_S path already supports this loop.

![Modeled activation rows and expert groups](img/maya-slots.svg)

The [rank131 replay](data/maya-slots.csv) has 235 held windows of width six. Across the 12 relevant layers the GPU would handle 38,416 groups over 2,820 layer visits. That averages **13.62 active groups out of a maximum of 36**. The archive mixes prompt and decode and the model assumes the grouped path. These counts cannot predict speed. The empty blocks in the original already avoid loading expert weights.

## Which launch changes?

The public [pilot](maya-pilot.md) enables the candidate only for the paired four-row IQ2_XXS down kernel with 256 threads, the 5,120 × 2,304 shape, grouped input and a grid capacity of 12 to 48 in multiples of six. In this model those limits correspond to widths 2–8. The original expert grouping, occupancy query, per-group entry capacity and arithmetic are retained. The projection uses 160 tiles of 32 output rows per group.

The HIP build and process must both set `DS4_TEST_GROUPS153=1`. The process also needs the ordinary persistent and paired paths enabled. A missing occupancy value, a cap at least as large as the original grid, an ungrouped launch, another target list or an unsupported shape uses the previous launch. The `groups153 selected` marker reports the first selected launch at each capacity. The runtime flag is cached. Use a new process for each arm.

## Compiler trade-off

[All 12 linked kernel records](data/maya-groups153.csv) · [Compiler checks](../tools/maya_groups153.py)

The first version retained dynamic matrix dimensions. The second version made the already checked dimensions visible inside the new kernel. The fixed version removed 12 scalar registers compared with the dynamic version at every capacity. It still uses more scalar and vector registers than the original.

| Capacity | Vector registers, full / dynamic / fixed | Scalar registers, full / dynamic / fixed | Wait sites, full / dynamic / fixed |
|---:|---:|---:|---:|
| 4 | 47 / 55 / 53 | 44 / 70 / 58 | 43 / 45 / 42 |
| 5 | 48 / 56 / 56 | 46 / 72 / 60 | 50 / 52 / 49 |
| 6 | 51 / 58 / 57 | 48 / 74 / 62 | 61 / 62 / 60 |
| 8 | 57 / 63 / 63 | 52 / 78 / 66 | 77 / 79 / 76 |

Both builds retained all 1,445 original kernel symbols and added only four paired persistent IQ2_XXS kernels. The four matched full-grid bodies and resources stayed identical after normalization of a verified constant-table address. Neither schedule spilled registers. A smaller grid can increase contention or leave compute units idle. Keep this trial secondary until the [layer diagnostic](maya-sample150.md) shows that the down projection contributes enough time to matter.

## Reproduce

Use the Git repository and package directory from the [offline build instructions](maya-linux.md). The last command requires LLVM with the AMDGPU target and the pinned headers and bitcode.

```sh
python3 -B tools/maya_groups153.py --maya "$maya"
CXX="$clang" python3 -B tools/maya_groups153_math.py --maya "$maya" --sanitize
python3 -B tools/maya_groups153.py --maya "$maya" --inputs "$inputs" --clang "$clang" > groups.csv
cmp groups.csv docs/data/maya-groups153.csv
```

The [host selector check](../tools/maya_groups153.cpp) covers 250,880 cases including 56 eligible launches with the switch active. The [CPU arithmetic harness](../tools/maya_groups153_math.cpp) checks 450 grid configurations and 544,000 logical tile visits. All 1,333,760 sampled values matched bit for bit before the final reduction, including a separate scalar check on 83,360 values. Idle blocks, empty group sets, changes of width on a single thread and unused entries with sentinels are included. GPU barriers, reductions and performance remain unverified.

Use `--trial groups153` for the native test. Verify the selection marker and 5,120 output rows per active entry with identical prefixes. Compare A1 and B1 separately with controls on either side. Track first payload, first text or tool, total time and energy. Start a fresh control process with the trial flag off to revert. The original binary removes the optional code entirely.
