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

The [native x86 dispatch check](https://github.com/labteral/gfx906-stack/actions/runs/52805118037) also passed the 37 setup rejections and 33,880 outputs per layout. The [linked x86 run](https://github.com/labteral/gfx906-stack/actions/runs/52807700733) passed the four cases in the table for all three readers. These checks cover synthetic inputs on a CI host.

## Pairing adjacent outputs

The [scale storage comparison](maya-scales303.md) tests spending four or six more bytes per block to simplify this loop under the same RAM limits.

**Experiment 290 · 30 December.** The [paired reader](../tools/maya-duo290.patch) uses the same 70-byte copies as `tile286`. One Q8 input feeds two adjacent rows. Gate and up weights alternate in memory, so each pair produces both projections for one neuron. Down pairs two adjacent output neurons. The lookup, weight bytes and copy budget stay fixed. Only selected single-position IQ1_S calls with fused block correction (modes 1 and 3) qualify. Odd tails and separately rounded corrections keep the single-row loop.

![Estimated cycles to compute two outputs, with and without pairing, in the two builds](img/maya-duo290.svg)

The two signed scale vectors occupy separate 128-bit halves. One multiply-add handles both sets of Q8 sums. The two corrections share a packed FMA while each row keeps its original dot accumulation order. The reader processes the first 128 activation bytes for both rows before the second half. Empty compiler constraints shorten live ranges. GCC also uses local Broadwell scheduling for this reader. The required instruction set stays the same.

| Build | Blocks per row | Modeled cycles for two outputs, single then paired | Change | Load instructions per two blocks | µops per two blocks |
|---|---:|---:|---:|---:|---:|
| Linux Clang 23 | 9 | 414 → 376 | −9.2% | 28 → 23 | 162 → 138 |
| Linux Clang 23 | 20 | 876 → 793 | −9.5% | 28 → 23 | 162 → 138 |
| MinGW GCC 16 | 9 | 419 → 391 | −6.7% | 32 → 26 | 164 → 141 |
| MinGW GCC 16 | 20 | 882 → 820 | −7.0% | 32 → 26 | 164 → 141 |

The [raw estimates](data/maya-duo290.csv) give instruction counts per loop iteration and cycles for **equal work**. LLVM MCA runs the single-row body continuously for 18 or 40 iterations and the paired body for 9 or 20. Both pay for one pipeline fill. Doubling a one-row estimate above would charge the control twice for startup. Both memory ordering settings agree and the inner loops have zero stores. Both GCC target settings agree. Row setup, final sums, cache misses and worker scheduling are outside the model. The relative change applies only to that loop.

The [replay](../tools/maya_duo290.py) checks the Linux object against the earlier control and verifies reversal. The [Linux link](data/maya-duo290-linux.csv) reproduced `tile286` and kept all 33 HIP images and 4,172 descriptors unchanged. On Apple silicon all 32 common cases matched (38,031,360 bytes per path). The four selection cases matched another 6,414,336 bytes per path with sanitizers enabled. IQ1_S used AVX2 emulation. Deliberately substituting the first row's scale nibbles, FP16 factor, second weight half or final correction for the second row's value failed the checks in four separate runs.

Use the inputs from [Reproduce offline](#reproduce-offline) and a fresh output directory. Set `$mingw` to the x86-64 MinGW GCC 16.2.0 C++ compiler. The first command alone needs only the pinned Maya checkout and a local C++20 compiler with sanitizer support.

```sh
set -e
python3 -B tools/maya_duo290.py --maya "$maya" --sanitize
python3 -B tools/maya_duo290.py --maya "$maya" --llama "$llama" --inputs "$inputs" \
    --clang "$clangxx" --gcc "$mingw" > "$work/duo290.csv"
cmp "$work/duo290.csv" docs/data/maya-duo290.csv
python3 -B tools/maya_linux.py --duo290 --maya "$maya" --llama "$llama" \
    --inputs "$inputs" --clang "$clangxx" > "$work/duo290-linux.csv"
cmp "$work/duo290-linux.csv" docs/data/maya-duo290-linux.csv
python3 -B tools/maya_planes233.py --trial duo290 --maya "$maya" --sanitize
python3 -B tools/maya_calls287.py --reader duo290 --maya "$maya" --llama "$llama" --matrix
python3 -B tools/maya_calls287.py --reader duo290 --maya "$maya" --llama "$llama" --common
```

On the target use `--reader duo290 --run-native decoder` in the [complete CPU call comparison](#complete-cpu-calls). For the engine procedure below set `kind=duo290`. Both C++ builds enable `DS4_TEST_READ286=1`. Only the trial enables `DS4_TEST_DUO290=1`. Verify both build IDs because both logs report `tile238`. Return to the `tile286` control executable to undo pairing.

## Native test and rollback

Select one pair. Use `tile286` against `tile238`, `line286` against `line247`, `trit286` against `trit282` or `duo290` against `tile286`. Start at 1 GB. Check memory pressure before testing 4 GB. Keep the trace and mask local.

```sh
kind=tile286
gb=1
python3 -B tools/maya_prepare.py --trial "$kind" --maya "$maya" --llama "$llama" --out "$out"
python3 -B tools/maya_prepare.py --verify "$out"
python3 -B tools/maya_planes233.py --trial "$kind" --trace "$trace" --gb "$gb" --private-out "$mask"
```

Follow the [isolated Linux build](maya-pilot.md#build-on-a-linux-test-host). Record the actual C++ compiler and flags for both executables. For the three 286 trials only the trial C++ build sets `DS4_TEST_READ286=1`. For 290 use the flags above. In **all three fresh processes**, use `--verbose`, the plan's row settings, `DS4_TEST_PLANES233=1` and `DS4_TEST_PLANES233_FILE="$mask"`. Verify the same mask digest before each run. Keep the initial profile fixed. Use the control executable, the trial, then the original control again.

```sh
python3 -B tools/maya_startup155.py --fixed "$fixed" --reader-plan "$out" \
    --trial "${kind}-${gb}gb" --compare "$before" "$candidate" "$after"
```

The checker verifies plan-specific build IDs, layout, counts and both projection markers. It cannot certify output quality. First check exact outputs and whole CPU calls at the [observed shapes](maya-fan270.md). Then score each single session separately with the [task controls](maya-pilot.md#measure-and-roll-back). A1 requires four correct turns with verified tools. B1 requires five turns, exact files and passing tests. Compare fresh inputs, decode speed, TTFT, wall time and joules per token. Keep concurrent work separate. Return to the control executable to undo 286. To remove the copies as well, use the original baseline with `DS4_TEST_PLANES233=0`.
