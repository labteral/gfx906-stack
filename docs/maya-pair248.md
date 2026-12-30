# Pairing Q8 halves while keeping the original IQ1_S weights

**Test this reader first on the Xeon if Maya selects fused correction.** Both memory assumptions in the Broadwell simulation favor it for the two XS row lengths. It needs no additional expert copies, masks or PCIe transfers. The model omits activation preparation and real memory stalls. Throughput on a Xeon, agent quality, time to first token, task time and energy are all unmeasured.

![Broadwell estimates for the two memory assumptions, including the regression under separate rounding](img/maya-pair248.svg)

## What changes

The [reader](../tools/maya_pair248.hpp) leaves the 50-byte weight block and the 2,048-entry grid intact. In each Q8 activation it places the first 16 bytes of adjacent 32-byte chunks together, then the second halves. A register holds one scale per half of the vector. One byte shuffle and four dword broadcasts supply all eight chunks. Two lane permutations return the partial sums to their original eight FP32 lanes before the multiply-add. The integer reduction fits in a signed word even for the Q8 endpoint, since `8 × 2 × 15 × 128 = 30,720`. The signed-byte operation retains Maya's behavior at −128.

This trades shuffle work in each weight block for a one-time permutation per row range. Each call prepares up to 20 activation records of 288 bytes per worker (5,760 bytes of scratch, versus 320 for the previous pair sums). Gate and up each prepare their own input. The [interleaved readers](maya-tile236.md#one-activation-for-gate-and-up) share that step but also store separate copies of selected matrices. Keep those pilots separate.

## Comparing the loops

The [fixed-route cost comparison](maya-replace249.md#how-much-extra-work-fits) gives an initial target for the Xeon. A 3.40% rate gain across all eligible projections would match or exceed the modeled 4 GB replacement policy in all three intervals at widths 1–6. This assumes a 25% gain on the selected replacement projections and zero conversion time.

The [schedule table](data/maya-pair248.csv) adds `two_pass_9` and `two_pass_20` to the [existing dot-loop analysis](maya-iq1-mca.md). Each new column measures simulated cycles for the **whole row's two loops**. This includes the grid index pass, the intervening instructions and the dot loop. The `alias_*` columns repeat that schedule with conservative load/store ordering. The original loop writes the indices before reading them, so the two memory assumptions are useful sensitivity checks. Neither reproduces actual store forwarding. The model excludes the Q8 permutation, row setup and finish, synchronization and cache misses.

| Compiler flags | Blocks | Fused, no alias | Fused, conservative | Separate, no alias | Separate, conservative |
|---|---:|---:|---:|---:|---:|
| Broadwell | 9 | 507 → 472 | 616 → 575 | 514 → 481 | 739 → **833** |
| Broadwell | 20 | 1,079 → 994 | 1,320 → 1,236 | 1,095 → 1,014 | 1,608 → **1,834** |
| Function targets | 9 | 502 → 467 | 777 → 572 | 508 → 475 | 816 → 718 |
| Function targets | 20 | 1,069 → 990 | 1,701 → 1,232 | 1,086 → 1,009 | 1,795 → 1,565 |

The Broadwell fused dot loop drops from 173 to 158 micro-ops and from 79 to 78 load sites. Its gap from the final byte-pair multiply to packed FMA completion rises from 15 to 25 cycles. A faster instruction schedule can still lose on a real processor. These results use GCC 16.2.0 targeting x86-64 Windows and LLVM MCA 23.1.8 modeling Broadwell. Linux register allocation can differ. The two regressions in bold keep modes 0 and 2 on the original code. The pilot never forces a different rounding mode.

## Exactness and rollback

The [Maya overlay](../tools/maya-pair248.patch) leaves startup and calibration on the original implementation. It enables the paired calls after lane setup and planning on the supported single-device XS configuration. Only one-position IQ1_S projections with Q8_K input, the original 450- or 1,000-byte strides and a fused correction (mode 1 or 3) qualify. MTP layers, multiple positions and mixed IQ2_XXS down projections use the existing paths. A single position means one input to an expert. One user session can still include multi-position expert calls.

| Offline check | Result |
|---|---|
| [Single-token inputs](data/maya-iq1-single.csv) | The general reader matched 79,556 FP32 values. The guarded version selected 18,944 outputs covering 243,712 blocks. The rest used the original dispatcher. |
| [Integrated CPU fixture](../tools/maya_planes233.cpp) | Per eligible mode, 7,490 paired and 960 fallback outputs matched bitwise, including partial rows, clamp and SiLU. 22 invalid setups were rejected. The IQ2_XXS fallback checks dispatch only. |
| [Linux link](data/maya-pair248-linux.csv) | 57,167,592 bytes. Rebuilt the model and CPU units, reused 94 units against an identical control. All 33 device images were unchanged, with 4,172 descriptors. |

The CPU fixtures passed scalar emulation, address and undefined behavior sanitizers and x86-64 cross-compilation. Fifteen workers passed the untimed comparison. These checks use synthetic inputs. The linked binary has not run on the Radeon VII.

Use the [pinned sources](maya-pilot.md#prepare-offline), an empty output directory and the [MCA toolchain](maya-iq1-mca.md#limits-and-replay).

```sh
set -e
python3 -B tools/maya_iq1_single.py --maya "$maya" --pair248 --sanitize > "$out/rows.csv"
cmp "$out/rows.csv" docs/data/maya-iq1-single.csv
python3 -B tools/maya_iq1_bench.py --maya "$maya" --pair248 --workers 15 --sanitize
python3 -B tools/maya_planes233.py --maya "$maya" --trial pair248 --sanitize
python3 -B tools/maya_iq1_mca.py --maya "$maya" --pair248 > "$out/mca.csv"
cmp "$out/mca.csv" docs/data/maya-pair248.csv
python3 -B tools/maya_prepare.py --trial pair248 --maya "$maya" --llama "$llama" --out "$out/pilot"
python3 -B tools/maya_prepare.py --verify "$out/pilot"
```

After migration, run the [native worker comparison](maya-iq1-bench.md#after-migration) with `--pair248` for one and 15 workers. Charge the Q8 permutation on each call. Check the 9- and 20-block shapes with hot and rotating buffers. Advance only after repeatable improvement and exact native outputs.

For the [single-binary pilot](maya-pilot.md#measure-and-roll-back) set `DS4_TEST_PAIR248` to `0`, `1`, `0` in fresh processes. Hold the predictor, initial profile and CPU settings fixed. Use `maya_startup155.py --compare "$before" "$trial" "$after" --trial pair248`. Require readiness after the streaming setup and both projection markers in the middle process with the same FMA mode. These markers establish use after setup. They cannot establish how many calls were in decode. Compare A1 and B1 separately with every turn and tool checked, then compare decode, first payload, task duration and Wh per completed task. Set the switch to `0` for the matched control or discard the isolated tree and return to the original build.
