# Which DeepSeek experts should have a second copy in RAM?

**Offline experiment 231 · Maya-XS · 30 December 2026.** Profile the experts that the CPU actually computes. At the same 12 GB payload, that selection covered **106,775** eligible groups against **49,471** for total routing frequency. The router often chooses a popular expert that is already in VRAM or will be transferred to the GPU. Preparing its CPU copy uses RAM even when the CPU never touches it.

![CPU coverage and additional logical reads under four RAM budgets](img/maya-copies231.svg)

This is a replay of a single sequence with mixed prompt and verification work. Width counts positions. The results give no new A1, B1, concurrent throughput, latency or power measurement. The [older 12 GB hardware comparison](report-maya-gfx906.md#avx2-expert-copies) used another encoding and planner. Its 0.040 tok/s difference was inside the control spread. The portable configuration keeps extra copies disabled.

## What the extra memory buys

The final interval has 70,920 layer visits at widths 1–6. Of 379,806 distinct CPU groups, **373,987** served exactly one position. Those groups are eligible for a hypothetical specialized AVX2 reader. The original weights remain available for multi-position work and all GPU transfers. Placement in VRAM, admission, transfer counts, expert choices and accumulation order stay fixed.

| Extra payload limit | Groups covered by total routes | Groups covered by CPU history | CPU coverage | Additional logical reads with CPU history | Modeled saving at 1.25× | At 2× |
|---|---:|---:|---:|---:|---:|---:|
| 1 GB | 444 | 11,186 | 2.99% | 27.20 GB | 0.30% | 0.70% |
| 4 GB | 6,169 | 40,862 | 10.93% | 99.67 GB | 1.08% | 2.39% |
| 12 GB | 49,471 | 106,775 | 28.55% | 263.74 GB | 2.73% | 5.55% |
| 24 GB | 140,821 | 186,774 | 49.94% | 463.03 GB | 4.52% | 8.33% |
| Every eligible expert, 133.42 GB | 373,987 | 373,987 | 100% | 925.52 GB | 7.84% | 11.80% |

The final two columns assume the **CPU-history selection** and the indicated rate multiplier on the copied IQ1_S work alone. Both refer to the [modeled cost of serving missing experts](maya-balance229.md). Faster arithmetic on a visit already waiting for the GPU transfer saves zero in this model. Even with the 12 GB selection only 77,223 of 106,775 covered groups occurred on visits with a longer modeled CPU path. Savings from multiple hits on one visit are capped together.

A 256-weight IQ1_S block starts at 50 bytes. The proposed 70-byte layout uses 64 bytes for two bits per ternary weight, four bytes for eight scale and sign nibbles and two bytes for the original block scale. Each matrix has 46,080 blocks. The two gate/up matrices need 6,451,200 bytes. An IQ1_S down projection adds 3,225,600 bytes. A mixed expert keeps IQ2_XXS down unchanged. The 12 GB CPU selection has 962 full and 417 mixed experts, totaling 11,999,232,000 bytes before allocation overhead.

One logical read per used matrix adds 921,600 bytes per copied projection. For 286,181 such projections the extra 263.74 GB amount to 9.72% of the original 2,713.56 GB for CPU assignments across the interval. Cache effects, page traffic, activation reads, startup, conversion, memory pressure and competition with GPU transfers are unmeasured. As a bandwidth check, reading 9,676,800 bytes once in 212 µs takes **45.65 GB/s**. That is the payload rate needed to reduce the 265 µs coefficient by 20% if every byte comes from RAM. A 2× rate needs 73.03 GB/s.

## How the choices were made

For each of three chronological tests the [replay](../tools/maya_copies231.py) trains the existing predictor on the first half of the preceding prefix. It profiles the rest of that prefix under the fixed split. Then it freezes the CPU list and tests it on the next interval with the usual rank131 predictor trained on the whole preceding prefix. Each replay starts with the same one static expert per layer and empty dynamic slots. Static experts are excluded. No test routes contribute to the CPU list for their own interval.

- **Routes** counts all prior position picks, including those handled in VRAM or by transfer.
- **CPU** counts prior groups serving one position on CPU after placement and transfer decisions.
- **Exposed** scores each prior eligible group by its individual potential saving at 2×, capped at the modeled delay beyond the transfer. Multiple groups can compete for the same delay. The final accounting caps the combined benefit per visit for every policy.

The first two scores multiply counts by the number of applicable projections. All three maximize the sum of their scores under the same payload cap. Sort full and mixed experts separately, try every affordable mixed prefix and fill the remaining budget with full experts. Equal scores prefer fewer bytes, then fewer mixed copies. Ties within a class follow layer and expert order. No replacements run during the test interval.

| Interval, widths 1–6 | 12 GB by routes | 12 GB by CPU | 12 GB by exposed delay |
|---|---:|---:|---:|
| First development interval | 14,015 | 27,702 | 26,966 |
| Second development interval | 11,128 | 34,839 | 34,299 |
| Final interval | 49,471 | 106,775 | 105,833 |

Each column counts eligible groups covered. Compare across a row because interval lengths differ. The extra delay weighting did not improve coverage over CPU history at 12 GB. For the timing sensitivity, each IQ1_S projection gets one third of the original all-IQ1_S CPU coefficient. The mixed format retains the remainder of its 305 µs cost. If the copied work gets a rate multiplier `r`, subtract `265 × copied projections × (1 − 1/r) ÷ 3` µs per visit from the CPU path, stopping at the simultaneous transfer duration. Setup and the GPU tail stay fixed. These assumptions deliberately leave the effect of extra RAM traffic for a separate experiment.

## Reading the copy with AVX2

The [next comparison](maya-tile236.md) holds the split fixed and reorders the activation bytes. It compares this layout with another 70-byte reader and a compact 62-byte reader.

**Offline experiment 232.** The [encoder and reader](../tools/maya_planes232.hpp) implement the 70-byte layout above for the [IQ1_S row and worker fixtures](maya-iq1-bench.md). There is no model allocation or serving change. A 64-byte aligned array holds the signs. A separate six-byte record holds the original half scale and the eight high nibbles of the original words. The encoder reads the original grid once during conversion. Each copy keeps the values −1, 0 and +1 in two bits as `11`, `00` and `01`.

Each byte contains four values for the same column of four successive 32-value chunks. The reader moves the chosen two bits into the top of each byte with a 16-bit shift and masks with `0xc0`. Even at a six-bit shift the bits arriving from the neighboring byte land below the mask. The remaining bytes are −64, 0 and +64. The original signed-byte operation needs only the sign and zero test, so even negating a Q8 value of −128 gives the same wrapped result. The [pair-sum bounds](maya-iq1-single.md#arithmetic-and-dispatch) still apply. The integer delta converts in SIMD, the eight FP32 lanes accumulate in their original order, and both scalar FMA decisions are preserved.

| Broadwell loop | Instructions | µops | Loads / stores | Port 5 | Cycles/block, 9 blocks | Cycles/block, 20 blocks |
|---|---:|---:|---:|---:|---:|---:|
| Original, fused delta | 153 | 173 | 79 / 0 | 44.02 | 48.89 | 46.75 |
| Copy, fused delta | 89 | 96 | 18 / 0 | 25.03 | 30.78 | 27.60 |
| Original, separate delta | 155 | 177 | 80 / 1 | 44.68 | 49.67 | 47.70 |
| Copy, separate delta | 91 | 100 | 19 / 1 | 25.53 | 31.00 | 27.95 |

These are **instruction scheduling estimates** for the inner loop using [the same GCC 16.2.0 and LLVM 23.1.8 method](maya-iq1-mca.md) and `-march=broadwell`. Both loops include Q8 loads and the delta correction. The original starts with prepared indices and does 32 grid lookups. The copy starts with converted values and reads two sign vectors. Neither estimate includes preparation, real cache misses, RAM bandwidth or worker scheduling. The copy has fewer instructions but a longer final dot dependency and nonzero modeled pressure stalls. The [full comparison](data/maya-planes232.csv) includes a second compiler target configuration, stack traffic and conservative memory aliasing. Its four controls reproduce the original rows exactly.

The [test adapter](../tools/maya_planes232_test.hpp) checks every encoded sign and scale against its source and sends missing copies or calls with multiple positions back to the original dispatcher. Local scalar emulation matched the [fixtures](data/maya-iq1-single.csv) for 79,832 single-position outputs and 547,408 pre-FMA integer vectors, plus 3,980 fallback outputs. The one-worker and 15-worker untimed checks also passed with AddressSanitizer and UndefinedBehaviorSanitizer. Apple Clang and MinGW GCC produced x86-64 objects. A Linux x86-64 cross-build of the fixture with Clang also succeeded. None of these checks measures the Xeon.

```sh
python3 -B tools/maya_planes232_test.py
python3 -B tools/maya_iq1_single.py --maya "$maya" --planes232 | cmp - docs/data/maya-iq1-single.csv
python3 -B tools/maya_iq1_bench.py --maya "$maya" --planes232 --workers 15 --sanitize
python3 -B tools/maya_iq1_mca.py --maya "$maya" --planes232 | cmp - docs/data/maya-planes232.csv
```

For a native test follow the [isolated CPU procedure](maya-iq1-bench.md#after-migration) with `--planes232` on both the `--require-native` and `--run-native` commands. The comparison uses the unmodified reader and the new copy. Conversion and bitwise checking are outside the timed interval. The rotating case reads 103,219,200 payload bytes per candidate leg against 73,728,000 for the control. Keep results separate by count and shape. Omitting `--planes232` restores the previous fixture.

## Isolated Maya pilot

**Experiment 233 · built for Linux, hardware test pending.** The [opt-in patch](../tools/maya-planes233.patch) connects the reader to Maya's CPU expert path. It prepares a fixed set of copies once at startup. The GPU placement, routing decisions, CPU and GPU split, original weights, and [33 device images](data/maya-planes233-linux.csv) stay unchanged. There are no new Radeon VII timings.

| Private mask | All three matrices | Gate and up only | Extra payload | Groups covered in the earlier replay | Extra logical reads |
|---|---:|---:|---:|---:|---:|
| 1 GB | 78 | 38 | 999,936,000 B | 11,186 | 27.20 GB |
| 4 GB | 308 | 158 | 3,999,744,000 B | 40,862 | 99.67 GB |

These are the [final interval counts for widths 1–6](data/maya-copies231-summary.csv) out of 379,806 CPU groups in the mixed prompt and verification capture. Each eligible expert sees one position, even when a window contains several positions. The 12 and 24 GB rows above remain replay only. Start with 1 GB to limit pressure on the existing pinned host weights.

The pilot requires a single NUMA part, the XS geometry, rank131, the original AVX2 row path and a known estimate of available host RAM. It reserves no memory on the device. It checks for 8 GiB of host headroom beyond the remaining payload before packing, every 16 experts and before publication. This does not guarantee headroom under external load or a tighter process limit. A malformed mask, a failed allocation or insufficient reported RAM leaves dispatch on the original rows. The model exposes the immutable bank to workers only after construction completes. Each call checks the shape, weight addresses, activation type and group size. IQ2_XXS down projections use the existing reader.

### Prepare and verify

Use the [pinned sources](maya-pilot.md#prepare-offline) and a new destination. The first three commands use public inputs only. The last command requires the original private route capture. It trains on the same past interval as the final replay and writes a local 15,368-byte mask with mode 0600. Keep it private with the fixed profile and coefficient file.

```sh
python3 -B tools/maya_planes233.py --maya "$maya" --sanitize
python3 -B tools/maya_prepare.py --trial planes233 --maya "$maya" --llama "$llama" --out "$out"
python3 -B tools/maya_prepare.py --verify "$out"
python3 -B tools/maya_planes233.py --trace "$trace" --gb 1 --private-out "$mask"
```

The [host fixture](../tools/maya_planes233.cpp) runs the patched setup and dispatch with synthetic matrices, simulated memory pressure and the original IQ1_S row functions. Scalar emulation matched **29,952** copied and **3,584** fallback outputs byte for byte, including the gate/up activation and clamping. The IQ2_XXS case checks dispatch only. The fixture now rejects 36 invalid setups, including masks from the [three interleaved readers](maya-tile236.md#one-activation-for-gate-and-up). It tests disabled controls and simulated allocation failure. The [Linux AVX2 run](https://github.com/labteral/gfx906-stack/actions/runs/52691349072) verified both output paths with the original 33 rejection cases. Model quality remains unverified.

### After migration

First qualify the standalone rotating CPU test above. If useful, follow the [isolated build and comparison](maya-pilot.md) with one executable. Keep `DS4_IQ_OWN=1 DS4_IQ_AVX2=1 DS4_FAST_IQ1S=0` and `DS4_TEST_PLANES233_FILE="$mask"` fixed. Verify the same local mask digest before each arm. Use `DS4_TEST_PLANES233=0`, `1`, then `0` in fresh processes. Record the extra setup time and peak RAM. Check the three logs locally.

```sh
python3 -B tools/maya_startup155.py --fixed "$fixed" --trial planes233-1gb \
    --compare "$before" "$candidate" "$after"
```

The checker requires the exact budget, zero skipped entries and both dispatch markers in the middle process alone. A marker establishes use at least once. Coverage in a live session can differ from the replay. Only consider a fresh 4 GB comparison (`--gb 4` and `--trial planes233-4gb`) if memory pressure permits. Check fixed outputs, tools and files for A1 and B1 separately. Include TTFT, wall time, GPU Wh and joules per token. Track CPU or wall energy separately where available. To revert, use the disabled arm in a fresh process or return to the original build and environment.

## Reproduce and decide

[Anonymous hit histograms](data/maya-copies231.csv) · [Slot counts](data/maya-copies231-slots.csv) · [All bands and rates](data/maya-copies231-summary.csv)

Each histogram cell counts visits with exactly the specified positive number of hits. The [control histogram](data/maya-balance229.csv) supplies total visits, including zero hits. The `all` column counts every eligible group on its visit. The corresponding zero budget label means unrestricted coverage in the sensitivity analysis. The checker reconciles its counts with the independent [multiplicity table](data/maya-reuse.csv). Only the final command needs the original private route capture and NumPy.

```sh
python3 -B tools/maya_copies231_test.py
python3 -B tools/maya_copies231.py | cmp - docs/data/maya-copies231-summary.csv
python3 -B tools/charts.py --check
python3 -B tools/maya_copies231.py --trace "$trace" | cmp - docs/data/maya-copies231-summary.csv
```

Test the reader against the original [IQ1_S rows](maya-iq1-single.md) before allocating a cache. Require bitwise output parity, cold rotating weights and warm repeats on one and 15 workers. Start with a small static budget only if the throughput gain survives the extra reads and the machine has enough free host memory. Check startup time, observed [CPU and transfer overlap](maya-balance229.md#measure-the-two-lanes-together), A1 and B1 separately, TTFT, wall time and energy. This analysis changes no runtime setting.
