# Linking the DeepSeek CLI for Linux without a test GPU

**Offline experiment 151, 29 December 2026.** The [link check](../tools/maya_linux.py) builds the Linux x86-64 `maya-ds4` command with embedded Radeon VII device code. It inspects the final executables, writes a numeric report with SHA-256 digests and removes the temporary builds. It never runs the executables or installs packages.

| Build | File bytes | Kernel descriptors | Device images changed from control |
|---|---:|---:|---:|
| Public rank131 with [round counters](maya-rounds142.md) | 57,162,040 | 4,172 | 0 of 33 |
| [Wave index exchange](maya-lane145.md) | 57,162,040 | 4,172 | 1 of 33 |
| [IQ1_S byte permutations](maya-perm255.md) · [digests](data/maya-perm255-linux.csv) | 57,162,040 | 4,172 | 1 of 33 |
| [IQ1_S grid fill and selectors](maya-perm292.md) · [packed](data/maya-perm292-fill-linux.csv) · [expanded](data/maya-perm292-linux.csv) | 57,162,040 | 4,172 | 1 of 33 |
| [IQ1_S down rows and selectors](maya-down293.md) · [packed](data/maya-down293-8k-linux.csv) · [expanded](data/maya-down293-linux.csv) | 57,157,944 | 4,172 | 1 of 33 |
| [IQ1_S ternary pairs](maya-down293.md#two-ternary-values-in-one-byte) · [digests](data/maya-code294-linux.csv) | 57,162,040 | 4,172 | 1 of 33 |
| [IQ1_S gate and up pairs](maya-perm292.md#paired-codes-in-gate-and-up-projections) · [digests](data/maya-gate295-linux.csv) | 57,162,040 | 4,172 | 1 of 33 |
| [Four-slot down grid](maya-grid296.md) · [digests](data/maya-grid296-linux.csv) | 57,162,040 | 4,172 | 1 of 33 |
| [Four-slot gate and up grid](maya-grid296.md#gate-and-up) · [digests](data/maya-cap297-linux.csv) | 57,162,040 | 4,172 | 1 of 33 |
| [IQ2_XXS sign selection](maya-sign269.md) · [digests](data/maya-sign269-linux.csv) | 57,162,040 | 4,172 | 1 of 33 |
| [IQ1_S and IQ2_XXS reductions](maya-fold258.md) · [gate/up](data/maya-gate258-linux.csv) · [down](data/maya-down258-linux.csv) · [combined](data/maya-fold258-linux.csv) | 57,162,040 each | 4,172 | 1 of 33 each |
| [Stage observer with distinct CPU experts](maya-sample150.md) | 57,168,928 | 4,172 | 0 of 33 |
| [Two loads per sparse key segment](maya-attn199.md) · [digests](data/maya-attn199-linux.csv) | 57,162,040 | 4,172 | 1 of 33 |
| [Specialized attention output](maya-shape200.md) · [digests](data/maya-shape200-linux.csv) | 57,171,288 | 4,173 | 1 of 33 |
| [Rotation and rounding in registers](maya-shape200.md#rotation-and-rounding-in-registers) · [digests](data/maya-hot202-linux.csv) | 57,171,288 | 4,173 | 1 of 33 |
| [Sharing KV rows across two heads](maya-dual203.md) · [digests](data/maya-dual203-linux.csv) | 57,171,976 | 4,173 | 1 of 33 |
| [Workers sum CPU contributions](maya-sum204.md) · [digests](data/maya-sum204-linux.csv) | 57,171,176 | 4,172 | 0 of 33 |
| [Combined draft readback](maya-pack206.md) · [digests](data/maya-pack206-linux.csv) | 57,165,240 | 4,172 | 0 of 33 |
| [Expert membership reuse](maya-mask208.md) · [digests](data/maya-mask208-linux.csv) | 57,163,352 | 4,172 | 0 of 33 |
| [Resident expert overlap](maya-resident209.md) · [digests](data/maya-resident209-linux.csv) | 57,178,880 | 4,173 | 1 of 33 |
| [Prefill event reuse](maya-events213.md#prefill-ring) · [digests](data/maya-ring213-linux.csv) | 57,164,376 | 4,172 | 0 of 33 |
| [Model teardown](maya-events213.md#model-teardown) · [digests](data/maya-lifetime214-linux.csv) | 57,163,672 | 4,172 | 0 of 33 |
| [Active Q8_K rows](maya-live152.md) · [digests](data/maya-wave222-linux.csv) | 57,167,640 | 4,173 | 1 of 33 |
| [One wave per activation block](maya-live152.md#one-wave-per-block-of-256-values) · [digests](data/maya-wave222-linux.csv) | 57,163,544 | 4,173 | 1 of 33 |
| [Maya-XS prompt storage](maya-buffers.md#maya-xs-prompt-storage) · [digests](data/maya-buffers-linux.csv) | 57,162,888 | 4,172 | 0 of 33 |
| [Partial allocation cleanup](maya-buffers.md#partial-allocation-failure) · [digests](data/maya-buffers-linux.csv) | 57,162,264 | 4,172 | 0 of 33 |
| [MXFP4 row coverage](maya-buffers.md#mxfp4-row-coverage) · [digests](data/maya-buffers-linux.csv) | 57,162,200 | 4,172 | 0 of 33 |
| [Fetch polling clocks](maya-sample150.md#separating-two-waits-inside-fetch) · [digests](data/maya-ticks226-linux.csv) | 57,175,840 | 4,172 | 1 of 33 |
| [Peer pause](maya-flags178.md#what-peers-do-while-they-wait) · [digests](data/maya-nap227-linux.csv) | 57,162,040 | 4,172 | 1 of 33 |
| [Banked flags](maya-flags178.md#what-peers-do-while-they-wait) · [digests](data/maya-bank228-linux.csv) | 57,162,040 | 4,172 | 1 of 33 |
| [CPU and transfer timings](maya-balance229.md#measure-the-two-lanes-together) · [digests](data/maya-cost230-linux.csv) | 57,165,784 | 4,172 | 0 of 33 |
| [Paired Q8 halves](maya-pair248.md) · [digests](data/maya-pair248-linux.csv) | 57,167,592 | 4,172 | 0 of 33 |
| [Paired Q8 halves with one scale shuffle](maya-pair248.md#linux-build) · [digests](data/maya-stage251-linux.csv) | 57,167,544 | 4,172 | 0 of 33 |
| [Sharing Q8 inputs across CPU jobs](maya-share253.md) · [digests](data/maya-share253-linux.csv) | 57,170,624 | 4,172 | 0 of 33 |
| [Direct IQ1_S indices](maya-pair248.md#direct-grid-indices) · [digests](data/maya-index259-linux.csv) | 57,167,528 | 4,172 | 0 of 33 |
| [IQ2_XXS, fixed control](maya-signs263.md) · [digests](data/maya-signs263-linux.csv) | 57,167,416 | 4,172 | 0 of 33 |
| [IQ2_XXS, automatic control](maya-signs263.md#automatic-control-in-the-engine) · [digests](data/maya-signs265-linux.csv) | 57,169,424 | 4,172 | 0 of 33 |
| [Static CPU copies](maya-copies231.md#isolated-maya-pilot) · [digests](data/maya-planes233-linux.csv) | 57,176,832 | 4,172 | 0 of 33 |
| [Interleaved gate/up, 70 bytes](maya-tile236.md#one-activation-for-gate-and-up) · [digests](data/maya-tile238-linux.csv) | 57,179,984 | 4,172 | 0 of 33 |
| [Interleaved gate/up, 64 bytes](maya-tile236.md#one-activation-for-gate-and-up) · [digests](data/maya-line247-linux.csv) | 57,195,288 | 4,172 | 0 of 33 |
| [Interleaved gate/up, 62 bytes](maya-tile236.md#one-activation-for-gate-and-up) · [digests](data/maya-pack239-linux.csv) | 57,180,032 | 4,172 | 0 of 33 |
| [Interleaved gate/up, 58 bytes](maya-tile236.md#one-activation-for-gate-and-up) · [digests](data/maya-trit282-linux.csv) | 57,187,384 | 4,172 | 0 of 33 |
| [Table conversion, 70 bytes](maya-tile236.md#preparing-the-copies-with-a-table) · [digests](data/maya-tile242-linux.csv) | 57,198,160 | 4,172 | 0 of 33 |
| [Table conversion, 62 bytes](maya-tile236.md#preparing-the-copies-with-a-table) · [digests](data/maya-pack242-linux.csv) | 57,198,304 | 4,172 | 0 of 33 |

[Full digests](data/maya-linux.csv) · [Source list and per-file flags](../tools/maya_linux_units.csv) · [Inspection tests](../tools/maya_linux_test.py)

The [three standalone transfer probes](maya-restore284.md) use the same pinned packages to link small HIP executables outside the Maya CLI. Their [separate report](data/maya-restore284.csv) covers just the original and inverse copy kernels.

The [previous observer](https://github.com/labteral/gfx906-stack/blob/2a4d4188b3728bdfd95a25dedc082ef8cb560ea2/docs/data/maya-linux.csv) counted CPU assignments only. Experiment 176 also counts distinct experts on the host. The rebuilt control and wave executables retained their earlier digests.

The wave build changes one persistent four-entry IQ1_S gate/up kernel. The other 1,444 kernels in that image retained their instructions, descriptors and metadata. Outside the IQ image and the 20-byte GNU build identifier, the executable matched the control byte for byte. The observer changes host code and preserves all 33 device images. Its events can still change timing.

## Reproduce

Use the [two pinned Git objects](maya-pilot.md), Python 3.10 or later, Git, `ar`, a Clang toolchain with AMDGPU support and the sibling LLVM inspection tools. Place `ld.lld` and the Clang offload tools on the search path. The reference build used Homebrew LLVM 23.1.8 on an arm64 Mac.

The [nine input files](../tools/maya_hip_inputs.csv) supply headers, compiler support and device bitcode. [Six additional Debian and AMD packages](../tools/maya_linux_inputs.csv) supply the startup objects and link libraries. Store all 15 under their manifest filenames in one directory or pass `--link-inputs` for the six extra files. Use `--fetch` in place of `--inputs "$inputs"` to download the pinned inputs to temporary storage. The script verifies sizes and digests before extraction. It selects regular files without running package scripts.

```sh
python3 -B tools/maya_linux_test.py
python3 -B tools/maya_linux.py --maya "$maya" --llama "$llama" \
  --inputs "$inputs" --clang "$clang" --observer > linux-check.csv
cmp linux-check.csv docs/data/maya-linux.csv
```

Omit `--observer` to build just the first two rows. Hashes depend on the exact compiler, linker and inputs. Two earlier builds in different directories agreed on 95 of 96 control objects. The remaining object, `ds4_model.cu`, embedded the local compilation time twice in the lane calibration key. The check now sets `SOURCE_DATE_EPOCH` to the upstream Maya commit time in the temporary build environment. The two recompilations of that object matched. The native pilot keeps its own calibration key.

Use `--perm255` for the separate [IQ1_S gate/up experiment](maya-perm255.md). The disabled object must match the pinned build. The linked comparison checks all four changed symbols, the other 1,441 kernels in the same image and the surrounding executable. The smaller device image leaves more padding in its bundle.

Use `--perm292-fill` and `--perm292` separately for the [two grid layouts](maya-perm292.md). Each uses the `perm276` byte decoder with the early exit and staged addresses as its control. The checked scope covers the three persistent grouped kernels and all first-use loads.

Use `--down293-8k` and `--down293` separately for [expert output rows](maya-down293.md). Each uses `stop272` as its control. Both shrink the executable by one page. Compare the host objects after removing the HIP bundle, the other 32 images and the 1,442 unaffected IQ kernels.

Use `--code294` to compare [paired trits](maya-down293.md#two-ternary-values-in-one-byte) with `down293-8k`. Both use the same amount of shared memory. The extra code adds one page back to the executable.

Use `--gate295` to compare [the same encoding in gate and up](maya-perm292.md#paired-codes-in-gate-and-up-projections) with `perm292-fill`. The 8 KiB table size is fixed and down is unchanged in both builds.

Use `--grid296` for the [four-slot launch bound](maya-grid296.md). Its `code294` control must match the published binary. The verifier checks the two separate addresses for the halves of the same table.

Use `--cap297` separately for the [four-slot gate/up kernel](maya-grid296.md#gate-and-up). Its `gate295` control must match the published binary. The verifier checks the early table fill, both wave setup paths and all four live counts.

Use `--sign269` for the [IQ2_XXS down projection](maya-sign269.md). The check covers the same image boundaries and verifies the four loops containing the dot products. The scalar register allocation changes at capacity six.

Use `--gate258` or `--down258` to check each [IQ expert reduction](maya-fold258.md) separately, then `--fold258` for both. The individual kernels must match the combined build after resolving table addresses. The original launch descriptors and resource counts stay fixed.

The separate [single-projection build](maya-scope158.md) uses `--scope158` in place of `--observer`. It produces one shared executable for both projection tests and their controls. Its [digest](data/maya-scope158.csv) includes 33 images and 4,237 descriptors. The check matches the original and packed IQ entry points and verifies local decode handles in the host object.

For the [aligned output layout](maya-row162.md), select `--row162`. For [aligned query rows](maya-row165.md), select `--row165`. The two row formats and block layout use three different private tags so the inspector can reject an incorrect reader even when descriptor counts match.

The [by-value sampler](maya-point167.md) uses `--point167`. Its [two CLI builds](data/maya-point167-linux.csv) share 94 of 96 objects. Exactly one device image changes. All four original sampler kernels retain their code and resource counts. The new kernel takes a 20-byte argument for the five proposals.

The [sampler check](maya-bonus166.md) uses `--bonus166` in place of `--observer`. The [two linked files](data/maya-bonus166-linux.csv) share 95 of 96 objects. The checker compares all device image digests, including the image in the recompiled model object. The runtime control and trial will share the second executable.

The [ready queue](maya-queue169.md) uses `--queue169`. Its [Linux build](data/maya-queue169-linux.csv) adds 5,552 bytes of host code and data to the file. The inspector verifies both runtime switches and the audit marker. All 33 device images match the control.

The independent [output pairing test](maya-pair179.md) uses `--pair179`. Its [Linux build](data/maya-pair179-linux.csv) adds 4,304 bytes with the same 33 device images.

The [mapped reader bypass](maya-inline174.md) uses `--inline174`. Its [Linux build](data/maya-inline174-linux.csv) changes only the host side of the model object. The trial and runtime control use one executable.

The independent [deferred acknowledgment test](maya-ack177.md) uses `--ack177`. Its [Linux build](data/maya-ack177-linux.csv) changes the host selector and one device kernel. All other device code images and four neighboring functions match the original.

Use `--flags178` for the separate [device flag correction](maya-flags178.md). [Both builds](data/maya-flags178-linux.csv) share the same kernel argument layout. The trial allocates space for both outcomes. Use the complete executable for each arm.

Use `--nap227` or `--bank228` to append one independent variant after `flags178`. The last two rows are the matched pair. Each variant changes only the fetch kernel in one device image. For the banked variant the offline link reused the earlier control objects and rebuilt `ds4_model.cu` for both arms. The linked control and two-channel reference matched the published binaries byte for byte. The public command compiles all 96 control units before replacing that one unit per arm.

The [next-layer observer](maya-next184.md) uses `--next184`. The [Linux build](data/maya-next184-linux.csv) reuses the existing device kernels. Extra launches in the treatment arm still have a cost.

The [automatic edit pilot](maya-rewrite186.md) uses `--rewrite186`. The [Linux build](data/maya-rewrite186-linux.csv) changes the two C++ units that include the suffix drafter. All 33 device images remain identical.

Use `--wave222` to link the control and [both activation quantizers](maya-live152.md#one-wave-per-block-of-256-values). The build compiles 96 control units and recompiles `ds4_gguf.cu` once per candidate. Each candidate adds one kernel. The other 32 images match byte for byte. All 79 original GGUF kernel bodies match after accounting for 12 verified table displacements. The new kernels match the [standalone instruction digests](data/maya-wave222.csv). Use `--live152` to stop after the first candidate.

Use `--buffers` for the [three host changes](maya-buffers.md). Each starts from the same 96 control objects and replaces one or two independently rebuilt units. The check rejects a missing host marker, a second trial in the same binary or any difference in the 33 device images. Use `--light223`, `--scratch224` or `--limit225` to isolate one comparison.

Use `--ticks226` for the [clock observer](maya-sample150.md#separating-two-waits-inside-fetch). It rebuilds `ds4_main.cpp`, `ds4_model.cu` and `ds4_gguf.cu` after the 96 control units. Only the image containing fetch changes. The other four kernel bodies in that image and the fetch argument layout match the control.

Use `--cost230` for the [paired host timings](maya-balance229.md#measure-the-two-lanes-together). Only `ds4_model.cu` needs rebuilding after the control. The check requires identical device images and verifies the observer switch and record formats in the second file only.

Use `--planes233` for [static IQ1_S host copies](maya-copies231.md#isolated-maya-pilot), or `--tile238`, `--line247`, `--pack239` and `--trit282` separately for [shared activation preparation](maya-tile236.md#one-activation-for-gate-and-up). Each rebuilds `ds4_model.cu` and `ds4_iq_cpu.cpp`. The checker verifies that each trial contains just its own mask header and dispatch markers, with identical device images across the pair.

Use `--tile242` or `--pack242` to add [table-assisted initialization](maya-tile236.md#preparing-the-copies-with-a-table) to the corresponding reader. These builds retain the mask and dispatch identifiers of 238 and 239 respectively. The checker additionally requires the new startup switch and timing marker.

Use `--stage251` for the [revised original-weight reader](maya-pair248.md#linux-build) or `--pair248` for its predecessor. The model and CPU units must both be rebuilt. The trial must contain the matching readiness and selection markers and neither executable may require a copy mask.

Use `--share253` for the [shared Q8 input pilot](maya-share253.md). The trial contains both the `stage251` control and `share253` markers for a runtime comparison. The cross-link checks it against the original executable.

Use `--signs263` or `--iq2v263` for the two-table control. For [automatic selection](maya-signs263.md#automatic-control-in-the-engine), use `--signs265`, `--iq2v265` or `--width265`. The three automatic options produced the same executable. Each build checks that the disabled CPU object matches the original, every device image is unchanged and the expected runtime switches and dispatch message are present.

## What the check covers

- The control compiles 16 CLI units and 80 dependencies from pinned Maya and ggml sources. The wave variant recompiles only `ds4_iq.cu`. The observer independently recompiles both HIP sources and the C++ command that include the changed GGUF header.
- LLVM links a position-independent Linux executable against the actual AMD HIP runtime and hipBLAS libraries from ROCm 7.2.4 and the Debian runtime files. The check verifies the interpreter, direct library dependencies, stack flags, relocation protection, CLI entry point and feature markers. Embedded build directories and runtime search paths fail the check.
- Each embedded image must be an AMDGPU shared object targeting `gfx906:sramecc+:xnack-` with no unresolved device symbols. The parser checks bundle boundaries, padding, device headers and descriptor counts. The host comparison includes all bytes outside the two explicit exclusions.
- This is a fixed list of sources with the upstream fallback for optional hipBLASLt. The recipe bypasses native CMake discovery. It does not prove that a machine has the correct shared library dependencies, CPU dispatch, GPU feature flags or enough memory to run the model.

**No runnable release is attached.** No model, private coefficients, routing data or server configuration enter the build. Use the [native pilot](maya-pilot.md) on an isolated test system for execution and rollback. Validate A1 and B1 separately before reporting speed, correctness, TTFT, task time or energy.
