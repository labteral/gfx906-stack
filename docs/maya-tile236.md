# Maya XS · Fewer scale shuffles or smaller CPU copies

**Offline AVX2 study, 30 December.** The transposed 70-byte reader has the shortest modeled loop on both row lengths. The [64-byte reader](#one-cache-line-per-block) covers 8,695 more CPU groups at 12 GB in the final replay interval. The [58-byte reader](#eight-ternary-weights-in-13-bits) adds a further 9,693 groups at a higher decoding cost. It also reads fewer extra bytes than any other copy here. The [replacement analysis](maya-replace249.md) explains why measuring a reader that uses the original weights takes priority.

![Broadwell loop estimates and CPU copy coverage at 12 GB](img/maya-tile236.svg)

The upper panel uses the GCC fixture. The [Linux Clang comparison](maya-read286.md) tests a different order for the scale correction while keeping each layout fixed. The 58-byte result changes direction between builds.

This is one sequence of mixed prompt and verification work. Width is the number of positions, and each eligible CPU group uses one position. There is no new measurement of A1, B1, concurrent serving, TTFT, task time, power or tok/s. [Measured task results](../README.md) remain unchanged. The [row and worker fixtures](../tools/maya_tile236.hpp) also have [separate Maya pilots](#one-activation-for-gate-and-up). The [earlier pilot](maya-copies231.md#isolated-maya-pilot) still uses layout 232.

## Work per 256 weights

[As before](maya-iq1-mca.md), GCC 16.2.0 generates the complete loop for Broadwell and LLVM 23.1.8 schedules it. The two cycle columns show simulated cycles per block for the 9-block down and 20-block gate/up shapes. Separate correction rounds the scalar multiply before the add. The vector accumulation order is the same in both modes.

| Reader | Correction | Bytes | Instructions | µops | Loads / stores | 9 blocks | 20 blocks |
|---|---|---:|---:|---:|---:|---:|---:|
| Original | Fused | 50 | 153 | 173 | 79 / 0 | 48.89 | 46.75 |
| Two-bit 232 | Fused | 70 | 89 | 96 | 18 / 0 | 30.78 | 27.60 |
| Transposed 236 | Fused | 70 | 77 | 82 | 16 / 0 | 25.89 | 23.55 |
| One line 246 | Fused | 64 | 88 | 95 | 17 / 0 | 31.00 | 28.25 |
| Compact 237 | Fused | 62 | 95 | 109 | 25 / 0 | 37.22 | 35.45 |
| Ternary 281 | Fused | 58 | 99 | 115 | 27 / 0 | 35.67 | 34.20 |
| Original | Separate | 50 | 155 | 177 | 80 / 1 | 49.67 | 47.70 |
| Two-bit 232 | Separate | 70 | 91 | 100 | 19 / 1 | 31.00 | 27.95 |
| Transposed 236 | Separate | 70 | 79 | 86 | 17 / 1 | 26.67 | 24.15 |
| One line 246 | Separate | 64 | 90 | 99 | 18 / 1 | 31.11 | 28.40 |
| Compact 237 | Separate | 62 | 97 | 113 | 26 / 1 | 37.11 | 35.20 |
| Ternary 281 | Separate | 58 | 101 | 119 | 28 / 1 | 37.00 | 34.65 |

The original, [232](data/maya-planes232.csv), [236](data/maya-tile236.csv) and [237](data/maya-pack237.csv) comparisons include both compiler target settings. Each original row matches the prior results. Stack traffic and the conservative alias simulation are in those tables. In particular, 237 spills in the second target configuration. The fused 20-block estimate for 236 drops 14.67% from 232. None of these estimates includes preparing the activation, converting the weights, DRAM contention, lost cache locality or scheduling 15 workers.

## Where the savings come from

The previous reader broadcast eight scales separately. In each half of a Q8 block, the new reader transposes four 32-byte chunks once per row range. Input byte `32*c + 4*g + t` moves to `32*t + 4*g + c`. Each integer lane `g` still receives the same 32 products across both halves, including signed-byte wrap at −128. Each half can now use one scale vector four times. The transpose runs outside the modeled loop and inside the worker benchmark. The thread-local buffer uses 288 bytes per block, or 5,760 bytes for the longer row.

The signed odd scale is stored as a four-bit signed integer `n` with value `2*n+1`. Sign extension, a right shift and setting the low bit recover the exact correction scale. Its absolute value feeds the pair products. Eight pairs at magnitude 15 still fit in a signed word. The original FP16 block scale and both scalar FMA decisions are preserved.

Layout 236 stores four signs per byte. Layout 237 uses seven bits per quartet. The sum of one entry in a 16-byte table and one in an eight-byte table, modulo 256, encodes all 81 possible quartets. Two different two-bit values give the same negative direction. The encoder exploits this redundancy and verifies coverage at compile time. The 32 pairs of four-bit indices occupy 28 leading bytes and four trailing bytes. The middle 24 bytes hold the remaining pairs of three-bit indices. Two overlapping 32-byte reads at offsets 0 and 24 stay inside the 56-byte sign record. Both readers keep six separate bytes of metadata. The 62-byte size describes storage. The overlap still requires two full vector loads.

## One cache line per block

Layout 246 stores 256 weights and all their scales in a single 64-byte aligned record. Each byte holds one seven-bit index. Fourteen groups of eight encodings suffice to represent all 81 combinations of four ternary weights. A 16-byte lookup table supplies the base of each group. The low three bits select an offset. This replaces the overlapping reads and unpacking required by 237.

The high bit of each byte is available for scale data. The first 32 bits hold eight signed nibbles. The next 16 hold the original FP16 factor. The remaining 16 are zero. Two AVX2 sign masks recover the scales directly from the loaded vectors. The builder checks the compact indices against the source grid and the fixture compares every byte of the table-based conversion against the scalar encoder.

The [cycle estimates](data/maya-line246.csv) put the fused 20-block loop 20.3% below 237 and 20.0% above 236. This suggests testing whether avoiding the second memory stream pays for the extra instructions. The alternate compiler target still generates a stack store and costs 29.05 cycles per block with the default memory model. That estimate rises to 55.04 if loads may alias stores. The native run needs to check which path the Xeon build actually emits.

## Eight ternary weights in 13 bits

The [281 reader](../tools/maya_trit281.hpp) stores 32 groups of eight ternary weights in 52 bytes, plus four bytes of signed scale nibbles and the original two-byte FP16 factor. Each group combines four signs from each half of the block. The encoder keeps all 3⁸ = 6,561 possibilities. It leaves the original IQ1_S files and the CPU accumulation order intact.

The first three signs of each half use a number from 0 to 26. The first number gets five bits. The second number `x` shares a byte with the two remaining signs. The eight nonzero pairs fit directly in the high three bits `h`. For the all-zero pair, set `h = floor((30 − x) / 4)` and store `x + 4h` in the low five bits. The result is always 27 through 30. The decoder detects this range, subtracts `4h` and requests a zero byte from the shuffle. Two overlapping 32-byte loads at offsets 0 and 26 stay within the record. Some unaligned loads will cross cache lines.

The [loop estimates](data/maya-trit281.csv) favor 281 over 237 on both row lengths with the Broadwell build. With only per-function target attributes the fused 20-block estimates reverse order at 33.90 cycles for 237 and 34.20 for 281. The 64- and 70-byte readers are still cheaper in both builds. A memory-constrained worker test is the reason to keep 281.

The [fixture](../tools/maya_planes232_test.hpp) checks every group value in every one of the 32 columns against the decoded signs. Two local fault injections changed a shift or let a shuffle pull in a scale byte. Each failed the check. The unmodified code passed. Use [282](#one-activation-for-gate-and-up) to prepare the optional Maya pilot for this reader.

## What fits in host RAM

[The same chronological replay](maya-copies231.md#how-the-choices-were-made) selects copies using prior CPU work after the GPU split. It keeps expert choices, transfers, VRAM and CPU assignments fixed. In the last interval, 373,987 of 379,806 CPU groups at widths 1 to 6 handled one position. Extra reads count the logical weight payload above the original 50 bytes per block, once per copied projection. The table gives this extra traffic in decimal GB across the final interval.

| Budget | 70 B groups | 64 B groups | 62 B groups | 58 B groups | 70 B extra GB | 64 B extra GB | 62 B extra GB | 58 B extra GB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 GB | 11,186 | 12,211 | 12,719 | 13,548 | 27.20 | 20.66 | 18.32 | 13.02 |
| 4 GB | 40,862 | 44,395 | 45,516 | 48,795 | 99.67 | 75.57 | 66.56 | 47.55 |
| 12 GB | 106,775 | 115,470 | 118,258 | 125,163 | 263.74 | 199.24 | 175.37 | 123.79 |
| 24 GB | 186,774 | 198,961 | 203,674 | 213,751 | 463.03 | 345.31 | 302.79 | 211.61 |

The [58-byte replay](data/maya-trit281-summary.csv) covers 33.47% of eligible groups with [1,161 full and 503 mixed copies](data/maya-trit281-slots.csv) in 11,997,480,960 bytes. A mixed copy serves gate and up only. Its IQ2_XXS down projection uses the original weights. Relative to the 62-byte copy this covers 6,905 more groups with 51.58 GB less extra payload. Applying the same hypothetical 1.25× rate to copied projections reduces the modeled cost of serving missing experts by 3.16%. The [public histogram](data/maya-trit281-copies.csv) reproduces these estimates without the capture.

The [64-byte replay](data/maya-line246-summary.csv) covers 30.88% of eligible groups at 12 GB, using [1,045 full and 467 mixed copies](data/maya-line246-slots.csv) in 11,999,969,280 bytes. A full copy weighs 8,847,360 bytes, requiring 41.73 GB/s to read once in 212 µs without cache hits. The [anonymous histogram](data/maya-line246-copies.csv) reproduces the estimates for all three chronological intervals. At an assumed 1.25× CPU rate, the cost of serving missing experts falls 2.92% in the final interval at 12 GB. This is only one part of token time.

The 12 GB compact selection uses 1,088 full and 468 mixed copies, totaling 11,999,232,000 bytes. The original weights remain available for GPU transfers, multiple positions and mixed IQ2_XXS down projections. A full compact copy needs 8,570,880 bytes. Reading it once in 212 µs would require 40.43 GB/s of payload from RAM if nothing were cached. The larger copy requires 45.65 GB/s at the same time. Neither figure is a measured memory rate.

The [62-byte aggregate](data/maya-pack237-summary.csv) and [70-byte aggregate](data/maya-copies231-summary.csv) retain the same hypothetical speed multipliers to isolate the placement effect. For example, at 1.25× on copied CPU work, the modeled cost of serving missing experts falls 3.00% and 2.73% respectively at 12 GB. The compact reader would have to achieve that assumed throughput despite the extra instructions. The loop estimates do not supply that rate. [Anonymous counts](data/maya-pack237-copies.csv) and [placements by size](data/maya-pack237-slots.csv) contain no route IDs.

## One activation for gate and up

The [238 overlay](../tools/maya-tile238.patch) interleaves whole gate and up rows for each copied expert. One call over rows `[2*r0, 2*r1)` prepares the Q8 activation and its sums once per range. The existing scratch buffer receives alternating gate and up values. The SiLU and clamping code consumes the original pairs in row order. The down projection stays contiguous. The [239 overlay](../tools/maya-pack239.patch) makes the same change with the 62-byte reader and its own selection. The [247 overlay](../tools/maya-line247.patch) uses the single-line layout and its 16 KiB startup table. It holds temporary scale metadata only while encoding a block. Each adds to the [233 setup](maya-copies231.md#isolated-maya-pilot), which retains the original weights for fallback.

The [282 overlay](../tools/maya-trit282.patch) builds the 58-byte records directly with [two small tables](#preparing-the-copies-with-a-table). It keeps the same interleaving. Both the shared row header and the ternary header are pinned in the plan and checked on reversal.

| Pilot | Reader | Full / mixed at 1 GB | Full / mixed at 4 GB | Mask header | Linked Linux bytes |
|---|---|---:|---:|---|---:|
| planes233 | Two-bit 232 | 78 / 38 | 308 / 158 | `XS233v1` | [57,176,832](data/maya-planes233-linux.csv) |
| tile238 | Transposed 236 | 78 / 38 | 308 / 158 | `XS238v1` | [57,179,984](data/maya-tile238-linux.csv) |
| line247 | One line 246 | 83 / 45 | 334 / 177 | `XS247v1` | [57,195,288](data/maya-line247-linux.csv) |
| pack239 | Compact 237 | 84 / 49 | 348 / 178 | `XS239v1` | [57,180,032](data/maya-pack239-linux.csv) |
| trit282 | Ternary 281 | 90 / 52 | 372 / 190 | `XS282v1` | [57,187,384](data/maya-trit282-linux.csv) |

Each header ends in a newline and precedes 15,360 private selection bytes. The 70- and 62-byte readers use 999,936,000 or 3,999,744,000 bytes of extra weight storage before allocation overhead. The single-line reader uses 999,751,680 or 3,999,006,720 bytes. The ternary reader uses 999,567,360 or 3,998,269,440 bytes, fitting 9 and 36 more experts than the 62-byte reader. The 70-byte pilots select identical experts with distinct headers. None of the larger replay budgets is enabled.

The four interleaved Linux cross-links rebuilt the CPU reader and the model unit, reusing 94 objects after verifying the complete control digest. All 33 device images were byte-identical to the control, with 4,172 descriptors. No executable ran on the card. The [host check](../tools/maya_planes233.cpp) matched **30,296 copied and 3,584 fallback outputs per new layout** in emulation, also with address and undefined behavior sanitizers. It separately compared **19,112** gate/up values before clamping across all four FMA modes, including a partial range ending at the last row. The mixed IQ2_XXS down test checks dispatch only. For 247 and 282 the fixture compares all 230,400 records of a full and a mixed copy (14,745,600 and 13,363,200 bytes respectively) with an independent traversal using the scalar encoder. It also checks alignment for 247. The 37 rejected setups for 282 include four foreign mask headers and one byte less than the required headroom.

The Linux native AVX2 runs for [282](https://github.com/labteral/gfx906-stack/actions/runs/52794800669), [247](https://github.com/labteral/gfx906-stack/actions/runs/52711143184) and [238 and 239](https://github.com/labteral/gfx906-stack/actions/runs/52698995697) also passed, with 30,296 copied outputs and 3,584 fallbacks each. For an alternative with no extra weight copies, see [paired Q8 halves](maya-pair248.md).

After qualifying the individual reader below, prepare one pilot at a time in a fresh directory. Use an unused private path for each mask. The private trace and the separate predictor coefficients must stay local.

```sh
kind=tile238  # or line247, pack239, trit282
gb=1          # or 4 after checking memory pressure
python3 -B tools/maya_planes233.py --trial "$kind" --maya "$maya" --sanitize
python3 -B tools/maya_prepare.py --trial "$kind" --maya "$maya" --llama "$llama" --out "$out"
python3 -B tools/maya_prepare.py --verify "$out"
python3 -B tools/maya_planes233.py --trial "$kind" --trace "$trace" --gb "$gb" --private-out "$mask"
```

Follow the [isolated build and controls](maya-pilot.md) after migration. Keep `DS4_IQ1S_ROWS=1 DS4_IQ_OWN=1 DS4_IQ_AVX2=1 DS4_FAST_IQ1S=0` and `DS4_TEST_PLANES233_FILE="$mask"` fixed. All four pilots inherit the same switch `DS4_TEST_PLANES233`. Use `0, 1, 0` in fresh processes with the same executable and pinned mask digest. A missing or incompatible mask can leave the original rows active. Check for the exact layout, counts, zero skips and both projection markers in the middle process only.

```sh
python3 -B tools/maya_startup155.py --fixed "$fixed" --trial "${kind}-${gb}gb" \
    --compare "$before" "$candidate" "$after"
```

Roll back by starting a fresh process with `DS4_TEST_PLANES233=0`. Return to the unpatched control executable for ordinary service. A dispatch event proves that at least one group ran. Check memory headroom, setup time, quality, latency and energy separately.

## Preparing the copies with a table

**Experiments 242 and 282 · Measured locally on Apple M1 Max, 30 December 2026.** With lookup tables, conversion of a full expert took 2.91 to 5.03 ms across three layouts. The 58-byte layout has the slowest scalar reference. Its large ratio measures the savings from avoiding a search for each pair of signs. This timer covers one synthetic expert with storage already allocated. It excludes file I/O, allocation, first-time table construction, model startup and generation. These timings apply only to this CPU.

![Single-thread conversion times for three formats on an Apple M1 Max](img/maya-build242.svg)

| Bytes per block | Expert | Bytes checked | Original median | Table median | Median paired ratio |
|---|---|---:|---:|---:|---:|
| 70 | Full | 9,676,800 | 9.56 ms | 2.91 ms | 3.29× |
| 70 | Mixed | 6,451,200 | 6.40 ms | 1.95 ms | 3.29× |
| 62 | Full | 8,570,880 | 28.48 ms | 5.03 ms | 5.66× |
| 62 | Mixed | 5,713,920 | 19.00 ms | 3.37 ms | 5.64× |
| 58 | Full | 8,017,920 | 60.48 ms | 3.56 ms | 16.97× |
| 58 | Mixed | 5,345,280 | 40.09 ms | 2.39 ms | 16.74× |

The [portable benchmark](../tools/maya_build242.cpp) uses the pinned ggml grid and the actual encoder functions. Apple Clang 15.0.0 compiled C++20 with `-O3`. One thread ran nine original, table, original groups per row on a shared machine without CPU pinning. For each group take the faster original and divide by the table time. All 54 paired ratios exceeded one. The raw nanoseconds for [242](data/maya-build242.csv) and [282](data/maya-build282.csv) identify each group and arm, with 0 and 2 for the original. The summaries for [242](data/maya-build242-summary.csv) and [282](data/maya-build282-summary.csv) report separate medians for times and ratios. The experiments ran at different times. Repeat on the Xeon before drawing conclusions for Radeon VII sessions.

The [encoder](../tools/maya_tile236.hpp) precomputes the two four-trit codes for each of the 2,048 grid entries once. The 70-byte layout combines four table entries into eight output bytes. The compact layout puts both low nibbles side by side and emits the two groups of high bits with one six-byte store. All 32 input positions exercise every grid index. The test fills the destination with a nonzero pattern and compares every byte with the original after conversion. The two formats matched across 30,412,800 bytes, including address and undefined behavior sanitizer runs. The table is built only when requested. It plays no part in the dot products.

For [282](../tools/maya_trit281.hpp), an 8 KiB table stores two triples and their remaining signs per grid entry. A second 512-byte table joins the signs with the right triple. Four five-byte writes pack the left triples around the scale fields. The untimed check compared every ordered pair of grid indices against the scalar encoder, 4,194,304 pairs in 262,144 blocks, also with address and undefined behavior sanitizers. The 282 pilot always uses these tables when enabled. The scalar path is its portable conversion control.

The [242 overlay](../tools/maya-build242.patch) changes how the 70- and 62-byte copies are initialized. The [tile242](data/maya-tile242-linux.csv) and [pack242](data/maya-pack242-linux.csv) Linux cross-links retained all 33 device images byte for byte. No target session has run with this change.

```sh
python3 -B tools/maya_build242.py --maya "$maya" --sanitize
python3 -B tools/maya_build242.py --maya "$maya" --time > "$timings"
python3 -B tools/maya_build242.py --csv "$timings"
python3 -B tools/maya_build242.py | cmp - docs/data/maya-build242-summary.csv
python3 -B tools/maya_build242.py --trit281 --maya "$maya" --sanitize
python3 -B tools/maya_build242.py --trit281 --maya "$maya" --time > "$timings58"
python3 -B tools/maya_build242.py --trit281 --csv "$timings58"
python3 -B tools/maya_build242.py --trit281 | cmp - docs/data/maya-build282-summary.csv
```

For the [isolated comparison](maya-pilot.md) use the preparation commands above with `kind=tile242` or `kind=pack242`. The 70-byte version reuses the 238 mask and the 62-byte version reuses the 239 mask. Both arms enable the same reader with `DS4_TEST_PLANES233=1`. Use the same binary and selection in three fresh processes. Change only `DS4_TEST_BUILD242` from 0 to 1 to 0. The checker requires the correct reader, counts, both projections and a `ds4: build242 table=… us=…` marker **in all three logs**. The reported `copy_build_us` includes allocation, first-use table creation in the candidate, memory checks inside the construction loop and conversion up to the last headroom check. Record overall startup, TTFT, A1 and B1 quality, elapsed time and energy separately.

```sh
python3 -B tools/maya_startup155.py --fixed "$fixed" --trial "${kind}-${gb}gb" \
    --compare "$before" "$candidate" "$after"
```

Set `DS4_TEST_BUILD242=0` for the original conversion, or `DS4_TEST_PLANES233=0` to disable copies. Return to the unpatched control for normal operation. The [periodic replacement analysis](maya-choice240.md#replacing-ram-copies-while-keeping-the-gpu-plan) gives a separate bound on the visible cost of preparing copies during decode. This pilot keeps them fixed.

## Replay and decision

The [small-domain checks](../tools/maya_tile236_test.py) cover the scale nibbles, table coverage, both 16-bit extraction windows and assignment of all 448 stored sign bits for 237. For 246 they also check the adjacent index and metadata bits for every possible 16-bit input word and all 256 scale-byte values. For 281 they check the 13-bit encoding and the extraction schedule. All four transposed layouts matched 79,832 single-position outputs and 547,408 pre-FMA integer vectors in scalar emulation, plus the 3,980 fallback outputs. The untimed 15-worker runs passed with AddressSanitizer and UndefinedBehaviorSanitizer. Apple Clang and MinGW GCC also produced x86-64 objects.

```sh
python3 -B tools/maya_tile236_test.py
python3 -B tools/maya_copies231_test.py
python3 -B tools/maya_copies231.py --pack237 | cmp - docs/data/maya-pack237-summary.csv
python3 -B tools/maya_copies231.py --line246 | cmp - docs/data/maya-line246-summary.csv
python3 -B tools/maya_copies231.py --trit281 | cmp - docs/data/maya-trit281-summary.csv
for layout in tile236 pack237 line246 trit281; do
    python3 -B tools/maya_iq1_single.py --maya "$maya" --"$layout" | cmp - docs/data/maya-iq1-single.csv
    python3 -B tools/maya_iq1_bench.py --maya "$maya" --workers 15 --sanitize --"$layout"
    python3 -B tools/maya_iq1_mca.py --maya "$maya" --"$layout" | cmp - "docs/data/maya-$layout.csv"
done
# Only with the original private capture
python3 -B tools/maya_copies231.py --pack237 --trace "$trace" | cmp - docs/data/maya-pack237-summary.csv
python3 -B tools/maya_copies231.py --line246 --trace "$trace" | cmp - docs/data/maya-line246-summary.csv
python3 -B tools/maya_copies231.py --trit281 --trace "$trace" | cmp - docs/data/maya-trit281-summary.csv
```

After migration, run the [native CPU procedure](maya-iq1-bench.md#after-migration) separately with `--tile236`, `--line246`, `--pack237` and `--trit281` on both the parity and timing commands. Keep the original kernel before and after each candidate. Require bitwise parity, inspect hot and rotating matrices and compare 1 and 15 workers separately. The rotating legs read 73,728,000 original, 103,219,200 transposed, 94,371,840 single-line, 91,422,720 compact or 85,524,480 ternary payload bytes. Omit the option to restore the prior fixture. Do not mix the layouts, cached codes or placement masks. Any later serving test must check A1 and B1 separately with tools, exact outputs, first-token latency, task time and energy per correct task.
