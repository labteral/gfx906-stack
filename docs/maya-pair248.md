# Pairing Q8 halves while keeping the original IQ1_S weights

**Test `stage251` first on the Xeon if Maya selects fused correction, then isolate `index259`.** The first pairing (`pair248`) lost ground under conservative memory ordering in the Linux build. Both revisions improve the modeled schedule for both XS row lengths under both memory assumptions. None needs additional expert copies, masks or PCIe transfers. Throughput on a Xeon, agent quality, time to first token, task time and energy remain unmeasured for these changes.

![Linux schedule estimates under two memory assumptions and the separate contribution of each change](img/maya-stage251.svg)

The [next comparison](maya-share253.md) keeps the revised dot loop and prepares each Q8 input once for all CPU jobs that use it. It adds 414 KiB per model. The replay counts repeated work and the host test checks publication across workers.

## What changes

The [reader](../tools/maya_pair248.hpp) leaves the 50-byte weight block and the 2,048-entry grid intact. In each Q8 activation it places the first 16 bytes of adjacent 32-byte chunks together, then the second halves. A register holds one scale per half of the vector. One byte shuffle and four dword broadcasts supply all eight chunks. Two lane permutations return the partial sums to their original eight FP32 lanes before the multiply-add. The integer reduction fits in a signed word even for the Q8 endpoint, since `8 × 2 × 15 × 128 = 30,720`. The signed-byte operation retains Maya's behavior at −128.

This trades shuffle work in each weight block for a one-time permutation per row range. Each call prepares up to 20 activation records of 288 bytes per worker (5,760 bytes of scratch, versus 320 for the previous pair sums). Gate and up each prepare their own input. The [interleaved readers](maya-tile236.md#one-activation-for-gate-and-up) share that step but also store separate copies of selected matrices. Keep those pilots separate.

## Linux build

The [Linux replay](../tools/maya_stage251.py) compiles the full `ds4_iq_cpu.cpp` translation unit with the [link recipe](maya-linux.md). In the first pairing, Clang turns one scale shuffle into four indexed permutations. It also writes and rereads a 16-byte temporary on the stack inside each dot iteration. This matters when the model makes later loads wait for earlier stores.

The [revision](../tools/maya-stage251.patch) computes the independent correction earlier and keeps the shuffled scales in a vector register with an empty compiler constraint. It adds no instruction or memory fence. Each floating-point accumulator receives the same operations in the same order. The middle two variants below isolate the individual changes at compile time. Only the original, first pairing and combined revision have full Linux link checks.

| Fused correction | Dot µops | Dot loads / stores | 9 blocks, no alias / conservative | 20 blocks, no alias / conservative |
|---|---:|---:|---:|---:|
| Original | 178 | 80 / 0 | 497 / 607 | 1,057 / 1,311 |
| First pairing | 169 | 77 / 1 | 496 / 835 | 1,046 / 1,836 |
| Early correction alone | 168 | 78 / 0 | 482 / 595 | 1,021 / 1,277 |
| Single shuffle alone | 160 | 76 / 0 | 462 / 575 | 968 / 1,224 |
| Both changes (`stage251`) | 160 | 76 / 0 | 453 / 562 | 959 / 1,211 |
| Both + [direct indices](data/maya-index259.csv) (`index259`) | 160 | 76 / 0 | **448 / 536** | **949 / 1,152** |

The [table](data/maya-stage251.csv) gives micro-ops and memory instructions **per dot iteration**, and simulated cycles for both loops **per row**. LLVM MCA 23.1.8 on the Broadwell model runs the 20-instruction index loop 9 or 20 times, five instructions connecting the loops once, then the fused dot loop the same number of times. The control follows its taken correction branch. The two memory models differ in whether loads can bypass earlier stores. Neither reproduces real store forwarding, cache misses, branch prediction, input preparation, row setup or final reduction. The revised 20-block schedule costs 7.6–9.3% fewer cycles than the original in this model. A full projection can still be slower.

Reproduce the table with the [Linux inputs](maya-linux.md) and Clang 23.1.8. Put `llvm-mca` beside `clang++`. Each assembly listing must reassemble byte for byte to the directly compiled object. The original loop instructions and constants must match across builds after normalizing function numbers. Every source overlay is reversed and the whole source inventory checked.

```sh
set -e
python3 -B tools/maya_stage251.py --maya "$maya" --llama "$llama" \
  --inputs "$inputs" --clang "$clang" > "$out/stage251.csv"
cmp "$out/stage251.csv" docs/data/maya-stage251.csv
```

## Direct grid indices

The [native Linux AVX2 run](https://github.com/labteral/gfx906-stack/actions/runs/52740386460) also passed the direct-index dispatch checks for FMA modes 1 and 3. The [whole-call comparisons](maya-share253.md#isolating-index-calculation) cover both local and shared Q8 inputs.

The [next patch](../tools/maya-index259.patch) keeps the 16 KiB grid, the original 50-byte blocks and the Q8 arrangement from `stage251`. Three high bits complete each eight-bit value. Their offsets in a 16-bit word are 0, 3, 6 and 9. The byte shuffle starts the fourth field at the upper byte, so its offset becomes 1. Multiplication by 256, 32, 4 and 128 moves each field to bit 8. Masking with `0x700` discards the surrounding bits, including the scale and sign.

Clang drops two right shifts and replaces a load plus a permutation with a memory broadcast. The index loop falls from 20 instructions to 17. The replay requires the five connecting instructions and the dot loop to match the previous revision. The [cycle estimates](data/maya-index259.csv) fall by 1.1% and 4.6% for nine blocks, 1.0% and 4.9% for 20 blocks, in no-alias and conservative order. The translation unit was reassembled and the [Linux link](data/maya-index259-linux.csv) retained all 33 HIP images byte for byte.

The [row check](../tools/maya_iq1_single.cpp) tests every combination of 65,536 high words and 256 low bytes at each of 32 positions, including fields crossing the byte boundary. All 536,870,912 indices matched the scalar calculation in emulation. Changing one multiplier from 128 to 64 in a temporary build failed the check before any results were emitted. The output and dispatch checks below also passed under AddressSanitizer and UndefinedBehaviorSanitizer. These are CPU checks on synthetic inputs. The earlier [compressed-grid timings](report-maya-gfx906.md#cpu-and-pcie-probes-2026-12-26) still argue against changing the lookup table.

Use the same pinned inputs as above. The link and schedule commands assume all 15 packages are in `$inputs`. Pass `--link-inputs` as well if the six link packages are separate.

```sh
set -e
python3 -B tools/maya_stage251.py --index259 --maya "$maya" --llama "$llama" \
  --inputs "$inputs" --clang "$clang" > "$out/index259.csv"
cmp "$out/index259.csv" docs/data/maya-index259.csv
python3 -B tools/maya_linux.py --index259 --maya "$maya" --llama "$llama" \
  --inputs "$inputs" --clang "$clang" > "$out/index259-linux.csv"
cmp "$out/index259-linux.csv" docs/data/maya-index259-linux.csv
python3 -B tools/maya_iq1_single.py --maya "$maya" --index259 > "$out/index259-rows.csv"
cmp "$out/index259-rows.csv" docs/data/maya-iq1-single.csv
python3 -B tools/maya_iq1_bench.py --maya "$maya" --index259 --check --workers 15
python3 -B tools/maya_planes233.py --maya "$maya" --trial index259
python3 -B tools/maya_prepare.py --trial index259 --maya "$maya" --llama "$llama" --out "$out/pilot259"
python3 -B tools/maya_prepare.py --verify "$out/pilot259"
```

After migration use the [whole CPU call fixture](maya-share253.md#isolating-index-calculation) first. Its `--run-native index259` comparison isolates the index change against `stage251` with local Q8 preparation. For the agent pilot, compare the original dispatcher and direct indices with `DS4_TEST_INDEX259=0`, `1`, `0` in separate processes using the same build. Require `index259 ready` and both projection markers only in the middle process. Zero restores the original path. The two comparisons answer different questions.

## Grid loads after index259

**Keep the existing grid loads for the Xeon test.** The shortest dot loop in [comparison 279](data/maya-load279.csv) has 100 instructions per block, but its eight gathers increase simulated work to 174 micro-operations. The following estimates include the index pass, the connecting code and the fused dot loop. Each pair of cycle counts gives the no-alias estimate first and conservative memory ordering second.

| How four 64-bit entries reach a vector | Dot instructions | Dot µops | Cycles for 9 blocks | Cycles for 20 blocks |
|---|---:|---:|---:|---:|
| Current scalar loads and unpack | 156 | 160 | 448 / 536 | 949 / 1,152 |
| Load the second half with `vmovhps` | 140 | 160 | 468 / 548 | 990 / 1,186 |
| Gather four full entries with `vpgatherdq` | 100 | 174 | 554 / 655 | 1,190 / 1,413 |
| Broadcast each entry and blend | 155 | 159 | 450 / 537 | 951 / 1,153 |
| Blend one group and unpack the other | 156 | 160 | 449 / 536 | 949 / 1,151 |

These are Broadwell scheduling estimates from LLVM 23.1.8. The mixed version trades one cycle in opposite directions between two cases. All alternatives keep the original 16 KiB grid and 17-instruction index pass. The gather reads multiple addresses per instruction. Its lower count of instructions marked as loads does not imply less memory traffic.

The [script](../tools/maya_stage251.py) substitutes the reads in a temporary header, compiles the full translation unit and compares the object with the reassembled output. It checks loop boundaries, strides, load instructions, FMA order and reversal. The first three rows reproduce [the earlier controls](data/maya-index259.csv) including both hashes. None of the four alternatives was run or qualified for numerical accuracy. There is no runtime switch or change to the pilot.

```sh
python3 -B tools/maya_stage251.py --loads279 --maya "$maya" --llama "$llama" \
  --inputs "$inputs" --clang "$clang" > "$out/load279.csv"
cmp "$out/load279.csv" docs/data/maya-load279.csv
python3 -B tools/maya_stage251_test.py
```

## Comparing the loops

The earlier comparison below uses an isolated fixture compiled for Windows with GCC. Use the Linux build above to prioritize the Xeon tests.

![Earlier GCC schedule estimates for fused and separately rounded correction](img/maya-pair248.svg)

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
| [Revised Linux link](data/maya-stage251-linux.csv) | 57,167,544 bytes. Same control and two rebuilt units. All 33 device images and 4,172 descriptors retained. |

The CPU fixtures passed scalar emulation, address and undefined behavior sanitizers and x86-64 cross-compilation. Fifteen workers passed the untimed comparison. The first pairing also passed [native AVX2 checks on Linux](https://github.com/labteral/gfx906-stack/actions/runs/52715915185). These checks use synthetic inputs. The linked binary has not run on the Radeon VII.

The [startup fixture](../tools/maya_planes233.cpp) now runs the HIP branch of `one_gpu_path()` and the real `own_nt()` gate with simulated Broadwell features. With no `DS4_IQ1S_ROWS` override or a value of `0`, both one and four positions bypass the reader even when AVX2 is available. The [pilot plan](maya-pilot.md#measure-and-roll-back) pins `DS4_IQ1S_ROWS=1` in the control and trial. The actual row self-test and FMA selection still have to pass on the target machine.

Use the [pinned sources](maya-pilot.md#prepare-offline), an empty output directory and the [MCA toolchain](maya-iq1-mca.md#limits-and-replay).

```sh
set -e
python3 -B tools/maya_iq1_single.py --maya "$maya" --stage251 --sanitize > "$out/rows.csv"
cmp "$out/rows.csv" docs/data/maya-iq1-single.csv
python3 -B tools/maya_iq1_bench.py --maya "$maya" --stage251 --workers 15 --sanitize
python3 -B tools/maya_planes233.py --maya "$maya" --trial stage251 --sanitize
# The earlier GCC table is specific to the first pairing.
python3 -B tools/maya_iq1_mca.py --maya "$maya" --pair248 > "$out/mca.csv"
cmp "$out/mca.csv" docs/data/maya-pair248.csv
python3 -B tools/maya_prepare.py --trial stage251 --maya "$maya" --llama "$llama" --out "$out/pilot"
python3 -B tools/maya_prepare.py --verify "$out/pilot"
```

After migration, run the [native worker comparison](maya-iq1-bench.md#after-migration) with `--stage251` for one and 15 workers. Charge the Q8 permutation on each call. Check the 9- and 20-block shapes with hot and rotating buffers. Advance only after repeatable improvement and exact native outputs.

For the [single-binary pilot](maya-pilot.md#measure-and-roll-back) set `DS4_TEST_STAGE251` to `0`, `1`, `0` in fresh processes. Hold the predictor, initial profile and CPU settings fixed. Use `maya_startup155.py --compare "$before" "$trial" "$after" --trial stage251`. Require readiness after the streaming setup and both projection markers in the middle process with the same FMA mode. These markers establish use after setup. They cannot establish how many calls were in decode. Compare A1 and B1 separately with every turn and tool checked, then compare decode, first payload, task duration and Wh per completed task. Set the switch to `0` for the matched control or discard the isolated tree and return to the original build.

To reproduce the first pairing separately, replace `stage251` with `pair248` in the fixture, preparation and log commands, and use `DS4_TEST_PAIR248` as its only runtime switch.
