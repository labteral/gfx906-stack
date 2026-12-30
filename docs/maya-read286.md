# DeepSeek XS · Earlier scale correction in the CPU reader

**30 December · Offline comparison.** Try the 70-byte reader first on the target CPU if the input is already transposed. Its 20-block fused loop improves in both builds. The 58-byte loop needs a compiler check. Its modeled cycle count falls 9.1% with Linux Clang and rises 5.8% in the GCC fixture. The compilers, ABI and enclosing code differ. Compare each change against its own control. All three pilots are off by default.

![Modeled cycles per block for the control and earlier correction in each build](img/maya-read286.svg)

## What changes

The [patch](../tools/maya-read286.patch) duplicates each scale byte into both halves of a 16-bit word before an arithmetic right shift by 11. The top four bits supply the signed nibble. Setting the low bit to one discards the remaining neighbor bit. The earlier decoder sign-extended the byte and shifted by three. [All 65,536 adjacent byte pairs](../tools/maya_read286_test.py) give the same odd scales at both nibble offsets.

The scalar correction finishes before the two half dots in the source. The 58-byte case also uses an empty compiler constraint to keep the three decoded sign vectors together. Each accumulator retains its own order, including the choice of fused or separately rounded correction. The [copy format, selection and shared input](maya-tile236.md#one-activation-for-gate-and-up) stay fixed.

## Estimated cycles per loop

The [Linux replay](../tools/maya_read286.py) builds the actual `ds4_iq_cpu.cpp` with Clang 23.1.8, reassembles the emitted code and checks the object byte for byte. Compiling with the patch disabled reproduces the original assembly and object. LLVM MCA models Broadwell with independent memory accesses and again with conservative ordering. The table shows total cycles across 9 or 20 iterations, control to candidate.

| Bytes | Fused 9 | Fused 20 | Separate 9 | Separate 20 | Fused loads / stores per block |
|---:|---:|---:|---:|---:|---:|
| 58 | 352 → 326 | 738 → 671 | 355 → 334 | 740 → 695 | 25 / 1 → 24 / 0 |
| 62 | 328 → 327 | 687 → 682 | 341 → 341 | 711 → 718 | 22 / 0 → 20 / 0 |
| 64 | 315 → 297 | 678 → 627 | 306 → 293 | 641 → 605 | 16 / 1 → 12 / 0 |
| 70 | 251 → 224 | 526 → 456 | 251 → 232 | 521 → 474 | 14 / 0 → 14 / 0 |

The table uses `-noalias=true`. In the [conservative run](data/maya-read286.csv), removing a store changes the 58-byte fused result from 1,156 to 671 cycles over 20 iterations. The model can serialize unrelated loads behind the store. For 70 bytes the separate 9-block case worsens from 434 to 441 cycles in that run. **62 bytes stays a compile-only probe** because of the separate 20-block regression above.

The [GCC fixture](maya-iq1-mca.md) uses MinGW GCC 16.2.0 and the same LLVM scheduler. Its [58](data/maya-trit281-read286.csv), [62](data/maya-pack237-read286.csv), [64](data/maya-line246-read286.csv) and [70-byte](data/maya-tile236-read286.csv) results include both target settings. The chart uses `-march=broadwell` and divides the 20-iteration estimates by 20. Both studies exclude activation preparation, final reduction, worker scheduling and real cache misses. They provide no generation, power or latency measurements.

## Reproduce offline

Use the [pinned Linux inputs](maya-linux.md#reproduce), placing all 15 packages in `$inputs` or adding `--link-inputs` for a separate link directory. Set `$clangxx` to the pinned Clang executable with `llvm-mca` beside it. The [GCC replay](../tools/maya_iq1_mca.py) also needs the cross compiler and a local C++ compiler. Use a fresh private directory for `$work`.

```sh
set -eu
python3 -B tools/maya_read286.py --maya "$maya" --llama "$llama" \
    --inputs "$inputs" --clang "$clangxx" > "$work/read286.csv"
cmp "$work/read286.csv" docs/data/maya-read286.csv
for layout in trit281 pack237 line246 tile236; do
    python3 -B tools/maya_iq1_mca.py --maya "$maya" --"$layout" --read286 \
        --mca "$mca" > "$work/$layout.csv"
    cmp "$work/$layout.csv" "docs/data/maya-$layout-read286.csv"
done
for kind in tile286 line286 trit286; do
    python3 -B tools/maya_planes233.py --trial "$kind" --maya "$maya" --sanitize
    python3 -B tools/maya_linux.py --"$kind" --maya "$maya" --llama "$llama" \
        --inputs "$inputs" --clang "$clangxx" > "$work/$kind-linux.csv"
    cmp "$work/$kind-linux.csv" "docs/data/maya-$kind-linux.csv"
done
```

The [dispatch fixture](../tools/maya_planes233.cpp) passed in emulation with address and undefined behavior sanitizers for each pilot. It rejected 37 invalid setups and checked 30,296 copied outputs, 3,584 fallbacks and 135,520 bytes per layout. Each [70](data/maya-tile286-linux.csv), [64](data/maya-line286-linux.csv) and [58-byte link](data/maya-trit286-linux.csv) reproduced the prior control binary. All 33 device images were unchanged, with 4,172 descriptors. No executable ran on the Radeon VII.

## Complete CPU calls

**Experiment 287.** The [linked check](../tools/maya_calls287.py) compares original rows, the prior packed reader and the earlier correction. The [fixture](../tools/maya_calls287.cpp) uses synthetic weights. Maya's lookup bypasses static copies when an entry carries a store pointer. To exercise copies, the fixture puts the weights in synthetic resident slots and clears those pointers. It also checks the bypass explicitly in both executables.

On Apple silicon all three layouts matched the original over [16 common input patterns](maya-fan270.md) and both down formats. Each path compared **38,031,360 bytes** of Q8 scratch, hidden values, outputs, padding and guards per layout. IQ1_S used AVX2 emulation. Q8_K conversion and IQ2_XXS used the linked native CPU kernels. All six executables also cross-linked for Linux x86-64.

The separate matrix checks which experts qualify. Each bank represents a distinct synthetic layer. The byte counts include a repeat of the final bank. The 58-byte matrix also passed with AddressSanitizer and UndefinedBehaviorSanitizer.

| Input pattern | Down | Workers | Banks | Copies built | Selected | Bytes checked per path |
|---|---|---:|---:|---:|---:|---:|
| Two experts sharing an input plus one other expert | IQ1_S | 15 | 4 | 12 | 12 | 2,641,920 |
| Two single-position groups and two larger groups | IQ1_S | 4 | 1 | 4 | 2 | 1,357,824 |
| Eight experts, only the first copied | IQ2_XXS | 4 | 1 | 1 | 1 | 1,558,528 |
| One expert | IQ2_XXS | 1 | 1 | 1 | 1 | 856,064 |

With the store pointers restored, the second case selects zero copies even though all four were built. IQ2_XXS uses the original down path in every arm. The [controller tests](../tools/maya_calls287_test.py) reject changed masks, executable hashes, reader selection, rounding mode, energy range and output bytes.

```sh
set -e
for reader in tile286 line286 trit286; do
    python3 -B tools/maya_calls287.py --maya "$maya" --llama "$llama" --reader "$reader" --matrix
    python3 -B tools/maya_calls287.py --maya "$maya" --llama "$llama" --reader "$reader" --common
done
```

On the idle target CPU, repeat the checks with `--require-native`. Then isolate the cost of the new decoder with both packed readers enabled. Use a fresh directory for the results.

```sh
python3 -B tools/maya_calls287.py --maya "$maya" --llama "$llama" --reader tile286 \
    --run-native decoder --layout fan-21 --policy first --workers 15 --banks 4 \
    --schedule serial --down IQ1_S --passes 64 > "$work/decoder.csv"
```

Use `--run-native copy` for original rows versus the prior reader, and `--run-native combined` for original rows versus the new reader. Keep the same mask within each comparison. Test `--policy all` separately. The [nine control brackets and optional package counter](maya-share253.md) cover whole CPU calls after warmup. The report records both binary hashes and the mask hash. Packing, model startup and GPU work are excluded. Compare [conversion time](maya-tile236.md#preparing-the-copies-with-a-table) and real task time separately.

## Native test and rollback

Select one pair. Use `tile286` against `tile238`, `line286` against `line247` or `trit286` against `trit282`. Start at 1 GB. Check memory pressure before testing 4 GB. Keep the trace and mask local.

```sh
kind=tile286
gb=1
python3 -B tools/maya_prepare.py --trial "$kind" --maya "$maya" --llama "$llama" --out "$out"
python3 -B tools/maya_prepare.py --verify "$out"
python3 -B tools/maya_planes233.py --trial "$kind" --trace "$trace" --gb "$gb" --private-out "$mask"
```

Follow the [isolated Linux build](maya-pilot.md#build-on-a-linux-test-host). Record the actual C++ compiler and flags for both executables. Only the trial C++ build sets `DS4_TEST_READ286=1`. In **all three fresh processes**, use `--verbose`, the plan's row settings, `DS4_TEST_PLANES233=1` and `DS4_TEST_PLANES233_FILE="$mask"`. Verify the same mask digest before each run. Keep the initial profile fixed. Use the control executable, the trial, then the original control again.

```sh
python3 -B tools/maya_startup155.py --fixed "$fixed" --reader-plan "$out" \
    --trial "${kind}-${gb}gb" --compare "$before" "$candidate" "$after"
```

The checker verifies plan-specific build IDs, layout, counts and both projection markers. It cannot certify output quality. First check exact outputs and whole CPU calls at the [observed shapes](maya-fan270.md). Then score each single session separately with the [task controls](maya-pilot.md#measure-and-roll-back). A1 requires four correct turns with verified tools. B1 requires five turns, exact files and passing tests. Compare fresh inputs, decode speed, TTFT, wall time and joules per token. Keep concurrent work separate. Return to the control executable to undo 286. To remove the copies as well, use the original baseline with `DS4_TEST_PLANES233=0`.
