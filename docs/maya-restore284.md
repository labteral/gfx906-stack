# Can a Radeon VII rebuild IQ1_S while reading host memory?

**Experiment 284 · 30 December 2026.** The CPU check recovered all 50 bytes per IQ1_S block from the [58-byte CPU representation](maya-tile236.md#eight-ternary-weights-in-13-bits). Three standalone HIP probes linked for Linux with gfx906 device code. **No GPU executed these probes.** Timing, energy, hardware parity and the effect on A1 and B1 remain open. The [Maya pilot](maya-tile236.md#one-activation-for-gate-and-up) still retains the original weights.

A replacement could reach 4,017 experts with 4 GB of additional RAM where a duplicate reaches 562. The [replay](maya-replace249.md#replacing-with-58-byte-records) puts the tightest all-width crossover at **18 µs** per expanded pull on top of the larger transfer, assuming a 25% higher CPU rate. This leaves little room for a second pass over VRAM. The [standalone kernel](../tools/maya_restore284.hip) reads the expanded data directly from mapped host memory and writes the original bytes into a destination slot in the same pass.

## What had to match

Each 64-lane wave handles four 58-byte records. The leading 58 lanes read one word each, and 50 lanes write one word each. A stripe of four blocks divides a 20-block row exactly. The input address skips the other projection's interleaved rows when reading gate or up. A full expert also has a contiguous IQ1_S down matrix. A mixed expert has only two IQ1_S projections. Its original IQ2_XXS down matrix stays outside the probe.

Each group of 16 lanes reconstructs a block. One lane recovers two grid indices. A 256-entry table splits the two final signs from the second triple. Two base-81 digits then identify a unique one of the 2,048 ggml entries used to encode the weights. Four adjacent lanes exchange their high bits to recover a pair of 16-bit words. The block's eight scale nibbles and raw FP16 factor return to their original offsets. The [shared implementation](../tools/maya_restore284.hpp) requires a valid record produced by the 282 encoder. It is an internal representation and has no external data loader.

The [CPU driver](../tools/maya_restore284.cpp) checked all **4,194,304 ordered grid pairs** in 262,144 blocks, cycling every possible FP16 bit pattern. It also checked a full and a mixed copy, **230,400 records** across five matrices. All **11,520,000 output bytes** matched. Every input word was visited once and the destination guards were intact. Using the wrong shuffle group or reading the other projection caused a mismatch in both cases. AddressSanitizer and UndefinedBehaviorSanitizer passed. The host driver emulates lane exchanges and the 60-workgroup assignment. Device synchronization and the HIP runtime still need a native check.

## What the linked images contain

The [inspection report](data/maya-restore284.csv) comes from disassembling the linked kernels with LLVM 23.1.8 using the pinned [ROCm and Linux inputs](maya-linux.md). All three controls contain the same 152 bytes of kernel code. The comparison below counts instruction sites from the mapped input load through the output store. It excludes table initialization and loop setup. Counts of wait sites do not measure stall duration.

| Placement | Code bytes | VGPR / SGPR | Shared bytes per group | Global / shared table reads | Wait sites | Barriers |
|---|---:|---:|---:|---:|---:|---:|
| Original 16-byte copy | 152 | 10 / 11 | 0 | 0 / 0 | 1 | 0 |
| 0 · Both tables in global memory | 1,196 | 27 / 31 | 1,728 | 4 / 0 | 17 | 2 |
| 1 · Stage the split table | 1,224 | 27 / 31 | 2,240 | 2 / 2 | 18 | 2 |
| 2 · Stage both tables | 1,564 | 27 / 29 | 16,192 | 0 / 4 | 18 | 2 |

The staged versions load 512 or 14,454 table bytes into local data share (LDS) per workgroup and projection. The larger allocation includes alignment. With 60 groups, each group processes 48 stripes per wave. The first barrier also publishes the tables. Disjoint input and output buffers allow the next iteration to reuse the first barrier after storing the previous result. Each inverse has two lane exchanges, zero reported spills and no private scratch. The control moves more bytes per load instruction. A device run must account for both table setup and the extra mapped reads.

## Reproduce without a GPU

Use the [pinned Maya revision and package archives](maya-linux.md). The [build driver](../tools/maya_restore284.py) runs the CPU checker only. With `--inputs` it also cross-links the three probes. It discards executables by default. To retain them for a later hardware run, add `--out "$new_probe_dir"` with a fresh path outside the checkouts.

```sh
set -eo pipefail
python3 -B tools/maya_restore284.py
python3 -B tools/maya_restore284_test.py
python3 -B tools/maya_restore284.py --maya "$maya" --sanitize
python3 -B tools/maya_restore284.py --maya "$maya" --clang "$clang" \
  --inputs "$inputs" --link-inputs "$link_inputs" | cmp - docs/data/maya-restore284.csv
```

## Native test after migration

Use an idle Radeon VII with 60 compute units, wave64 and mapped host support. Check the binary digests against the report. The probes require an explicit `--verify` or `--time` argument. They have no model, server, graph or driver configuration. Test one placement at a time. Stop if launch, guard or byte checks fail.

```sh
set -eo pipefail
mode=0
probe="$new_probe_dir/restore284-$mode"
"$probe" --verify
"$probe" --time > "$out/timing-$mode.csv" 2> "$out/timing-$mode.log"
python3 -B tools/maya_restore284_time.py "$out/timing-$mode.csv" "$out/timing-$mode.log"
```

The timer repeats a single synthetic expert in mapped host memory. Each projection has a separate launch for both the original and the inverse. A warm-up checks every output byte and 64 guard bytes on each side before timing. Each of nine rounds runs original, inverse, original. HIP events time eight visits per arm. The final destination of each arm is checked outside the timer. These visits involve no concurrency between requests. The experiment excludes ready flags, launches inside a live graph, expert selection, CPU contention, admission, repeated-position fallbacks and energy.

The [timing reader](../tools/maya_restore284_time.py) requires all 54 entries and the completion log. It reports the median difference from the faster adjacent original and the maximum drift between controls for each expert class. It charges the nonnegative difference once per expanded pull in the 4 GB transfer-aware replay. This replaces the estimated size surcharge because the observed copy already includes the larger payload. A negative difference earns no credit. The resulting percentages are still modeled savings on missing-expert work, conditional on the specified CPU rate. They cannot establish token rate or quality.

Rollback consists of exiting the probe. No service loads its kernels. A live replacement would still require an exact fallback for every CPU position count, safe mapping lifetimes, memory and power checks and separate A1 and B1 comparisons with TTFT, task time, tool results and energy per correct task.
