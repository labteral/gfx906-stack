# Preparing each DeepSeek CPU input once

**Offline experiment 253 · Maya-XS · 30 December 2026.** A CPU expert can use the same input in dozens of row jobs. Several experts can also share that input. The [patch](../tools/maya-share253.patch) prepares each eligible Q8 input once at quantization and lets the workers read it. At 64 rows per job this removes 99.16% of the **input permutations** in the final interval at widths 1–6. The weight reads, dot products and output reductions remain. The effect on generation speed, first response, task time and power is unknown.

![Inputs by number of CPU experts sharing one position](img/maya-share253.svg)

## How much work repeats

The [Linux reader](maya-pair248.md#linux-build) reorders the two halves of each 32-byte Q8 chunk. With 64 rows per job, each gate and up projection has 36 jobs, each reading 20 blocks. Down has 80 jobs of nine blocks. A full IQ1_S expert serving one position therefore runs `2 × 36 × 20 + 80 × 9 = 2,160` permutations. The new path uses 20 for the input and nine for that expert's hidden values. A second eligible expert using the same input adds just nine. Layers with IQ2_XXS down share only the input. Their down reader stays unchanged.

| Interval | Positions per window | Eligible expert groups | Distinct inputs | Local permutations | Shared permutations |
|---|---:|---:|---:|---:|---:|
| Development 1 | 1–6 | 128,874 | 64,952 | 249,225,840 | 2,094,631 |
| Development 2 | 1–6 | 127,858 | 62,687 | 247,982,400 | 2,052,076 |
| Final | 1 | 9,923 | 5,039 | 19,139,760 | 161,413 |
| Final | 2–6 | 364,064 | 183,214 | 703,924,560 | 5,910,185 |
| **Final** | **1–6** | **373,987** | **188,253** | **723,064,320** | **6,071,598** |
| Final | 7–16 | 30,895 | 17,858 | 59,115,600 | 539,995 |

The [position counts](data/maya-share253.csv) come from replaying one sequence, with the original rank131 placement and transfer decisions. A position belongs to one layer visit. Window width counts positions within that sequence. It says nothing about simultaneous users. The [summary](data/maya-share253-summary.csv) cross-checks each layer format and width band against the [previous CPU census](maya-copies231.md). For widths 1–6 in the final interval, 256,282 groups had IQ1_S down. The new total is `188,253 × 20 + 256,282 × 9`. Changing the row size changes the control count.

## Ownership and limits

The model reserves 414 KiB when sharing is enabled. It holds 20 blocks for each of 16 input positions and nine for each of 128 hidden slots, at 288 bytes per block. The quantizer writes each slice before the same completion signal that releases the original Q8 data. There is no new queue or lock. The storage follows the lifetime of the existing scratch buffers. The reader keeps its worker-local fallback. Multi-position groups, draft layers and unsupported layouts stay on their previous paths.

The read-only blocks can move between cores. Some of the work removed from a worker was already hitting its local cache. The producer now does extra work before releasing the group. Count the cost of both effects in a whole CPU call. **Do not convert the permutation reduction to tok/s, DRAM traffic or energy savings.**

## What was checked

- The [host test](../tools/maya_share253.py) runs the patched startup selector, worker pool, IQ scheduler, IQ1_S calculations and activation publication. Synthetic Q8 quantization and a sentinel for IQ2_XXS down isolate the modified paths. The test compares complete quantized, hidden and output buffers including unused space, plus job and block counts, across two fresh processes.
- Each of four schedules exercised 16 cases with one and 15 workers. The tests cover serial preparation, queued inputs, split quantization, reversed order, repeated positions, slot 127 and draft bypass. With emulated AVX2, each schedule went from 40,320 to 464 counted permutations and matched all 20,295,808 bytes. Address, undefined behavior and thread sanitizers passed in separate host checks. The x86-64 cross-build is compile-only.
- In the [Linux translation unit](data/maya-share253-loops.csv) the instruction bytes can change with register allocation. Both paired readers retain 160 modeled micro-ops, 76 loads and zero stores per dot loop. The conservative Broadwell estimate remains 562 cycles for nine blocks and 1,211 for 20. The model omits activation preparation and cache transfers. The [Linux link](data/maya-share253-linux.csv) produced a 57,170,624-byte executable with all 33 HIP images unchanged and 4,172 descriptors. No model or GPU ran in these checks.

## Linked CPU checks

[Experiment 310](maya-zero310.md) checks reused activation buffers after quantizing a nonzero row. The original ggml zero-block path retains the previous 16 sums. Compare a fresh buffer and a reused one when testing scratch sharing.

**Experiment 254** links [the worker test](../tools/maya_lane254.cpp) with Maya and ggml. It replaces the synthetic Q8_K quantizer and the IQ2_XXS sentinel with the real CPU implementations. Inputs and expert weights are still synthetic. The test starts fresh processes for the original IQ1_S path, the local reader and shared preparation. The same 36 calls use one, four and 15 workers, with zero and nonzero inputs, a second visit to the same positions, both clamp settings, and expert groups of one, two, three or eight positions.

| Scheduling mode | Jobs sent through `run_nodes` | Input positions | Hidden slots | IQ2_XXS down slots | Bytes compared per path |
|---|---:|---:|---:|---:|---:|
| Serial input preparation | 16,848 | 276 | 516 | 258 | 18,291,024 |
| Input tickets | 17,124 | 276 | 516 | 258 | 18,291,024 |
| Separate batches with parallel quantization | 16,704 | 276 | 516 | 258 | 18,291,024 |
| Parallel inputs with the regular flow | 16,848 | 276 | 516 | 258 | 18,291,024 |

The job column excludes direct calls to the auxiliary pool. The comparison covers all used Q8_K inputs, FP32 hidden values, quantized hidden blocks and FP32 projections. It also checks unused rows and padding. All comparisons use the same serial reference. A controller rejects missing or inconsistent projection markers and different FMA modes.

On Apple silicon the test emulates AVX2 for IQ1_S and uses native Q8_K and IQ2_XXS kernels. On x86-64 it compiles the patched CPU translation unit and lets Maya choose its own correction mode. Use `--require-native` on the target Xeon to reject a skipped comparison, emulation or calibration fallback. These are untimed checks. They do not test model answers or GPU arithmetic.

The [Linux x86-64 run](https://github.com/labteral/gfx906-stack/actions/runs/52727119381) passed all four schedules with native AVX2. The linked test selected FMA mode 3 and matched 18,291,024 bytes per path on each schedule. The separate counted test used modes 1 and 3 and matched 20,295,808 bytes per schedule as well.

## Timing complete CPU calls

The [expanded CPU cases](maya-fan270.md) now cover one to eight experts. Use `--common` to check 16 frequent input patterns without timing. The original cases below remain available individually.

**Experiment 256** compares four experts in one `cpu_experts_iq` call. It includes activation quantization, job dispatch, worker waits and both projections. The [driver](../tools/maya_calls256.py) and [fixture](../tools/maya_calls256.hpp) use generated weights and inputs. The default checks are untimed. One bank reuses the same weights. Four banks rotate through separate allocations. With IQ1_S down that changes the working set of weights from 27,648,000 to 110,592,000 bytes. Cache residency remains hardware dependent.

| Input arrangement | Positions per expert | Inputs | Schedule | Banks | Workers | Down | Bytes compared per path |
|---|---|---:|---|---:|---:|---|---:|
| Shared | 1, 1, 1, 1 | 1 | Serial | 4 | 15 | IQ1_S | 2,892,800 |
| Distinct | 1, 1, 1, 1 | 4 | Tickets | 1 | 1 | IQ1_S | 1,157,120 |
| Mixed | 1, 1, 2, 2 | 3 | Parallel | 1 | 4 | IQ2_XXS | 1,357,824 |
| Shared | 1, 1, 1, 1 | 1 | Split | 1 | 4 | IQ2_XXS | 1,157,120 |

All four `--matrix` cases passed on [Linux x86-64 with native AVX2](https://github.com/labteral/gfx906-stack/actions/runs/52731620774). Maya selected FMA mode 3. The original, staged and shared paths matched byte for byte in every row. The same cases passed on Apple silicon with emulated IQ1_S. These are untimed checks. For timing, change one setting at a time on the same host. A position belongs to one sequence.

### Isolating index calculation

The [Linux x86-64 run with native AVX2](https://github.com/labteral/gfx906-stack/actions/runs/52741517206) matched all five paths at FMA mode 3 across four worker schedules and all four whole-call cases. The four-bank case used 15 workers. These are output checks. CPU timing and energy on the target Xeon remain open.

**Experiment 260** adds the [direct index pass](maya-pair248.md#direct-grid-indices) to both ways of preparing Q8. The [build helper](../tools/maya_index260.py) extracts the tested function and call site from `index259`. The benchmark executable contains both index loops. It picks a function once in each process after the original dispatch checks. The first call records that choice before timing. A missing, duplicate or wrong selection fails the comparison. The driver restores the two temporary headers even on a failed build.

| `--run-native` | Control | Candidate | Question |
|---|---|---|---|
| `stage251` | Original | Local Q8 | Does the paired reader help? |
| `share253` | Local Q8 | Shared Q8 | Does reuse help with the previous indices? |
| `combined` | Original | Shared Q8 | Do pairing and reuse together help? |
| `index259` | Local Q8 | Local Q8 + direct indices | Does index calculation help with local inputs? |
| `shared259` | Shared Q8 | Shared Q8 + direct indices | Does index calculation help with shared inputs? |
| `reuse259` | Local Q8 + direct indices | Shared Q8 + direct indices | Does reuse help with direct indices? |

With IQ1_S emulated on Apple silicon, all five paths matched the same serial reference for each of the four schedules above (18,291,024 bytes per path). All four bank and layout checks also matched, including mixed IQ2_XXS down projections. The Linux x86-64 cross-build linked both readers into a 3,643,864-byte CPU executable. Cross-compilation gives no hardware timings. The combinations are confined to the CPU fixture. They make no changes to the agent, GPU placement or model files.

After migration, run the following only on an idle Linux x86-64 CPU with enough cores. Keep the CPU set, compiler, power settings and worker count fixed. The driver inherits affinity. It does not pin threads or enforce an exclusive CPU reservation.

```sh
set -e
python3 -B tools/maya_calls256.py --maya "$maya" --llama "$llama" --matrix --require-native
for trial in stage251 index259 share253 shared259 reuse259 combined
do
  for banks in 1 4
  do
    python3 -B tools/maya_calls256.py --maya "$maya" --llama "$llama" \
      --run-native "$trial" --layout shared --workers 15 --schedule serial \
      --banks "$banks" --down IQ1_S --passes 64 > "$out/$trial-$banks.csv"
  done
done
```

Repeat with `--layout distinct` and `--layout mixed`, and separately with `--down IQ2_XXS`. The latter uses the paired path only for gate/up. It must have no IQ1_S down marker. Keep each comparison separate. A win at one position per expert may disappear when a single sequence routes two positions to the same expert.

Each comparison starts with five untimed processes. Nine rounds then run control, candidate and control again in fresh processes. The timer covers 64 or 256 whole calls and bank selection. Allocation, calibration, warm-up, validation and output are outside the timer. The driver checks every bank before timing and the last call after timing. It requires the same FMA mode, scratch bytes, job counts and expected activation markers throughout. It rejects intervals under 10 ms. The CSV records each interval total, output and executable digests and the [existing noise rule](../tools/maya_iq1_bench.py). A time win requires at least seven rounds beating both controls and a median throughput gain over the faster control above 3%. A range greater than 3% of the minimum in either group makes timing inconclusive.

Optionally add `--rapl-zone N` for an already readable [Linux powercap](https://docs.kernel.org/power/powercap/powercap.html) package counter. The zone must cover the whole allowed CPU set on one socket. Two reads bracket the timed section. Missing counters and nonpositive deltas fail the run. The report leaves energy fields empty without a counter and withholds the median saving above 3% spread. Package energy includes other activity on that socket. It excludes the Radeon VII and cannot establish total system energy or joules per generated token. The check does not change any power limit.

## Reproduce

Use the [pinned sources](maya-pilot.md) and [Linux compiler inputs](maya-linux.md). The summary and chart work without the original trace. To confirm the counts from a local capture, add `--trace "$trace"` to the first command. Keep the capture private.

```sh
set -e
python3 -B tools/maya_share253_counts.py | cmp - docs/data/maya-share253-summary.csv
python3 -B tools/maya_share253.py --maya "$maya"
python3 -B tools/maya_share253.py --maya "$maya" --sanitize
python3 -B tools/maya_share253.py --maya "$maya" --tsan
python3 -B tools/maya_lane254.py --maya "$maya" --llama "$llama"
python3 -B tools/maya_calls256.py --matrix --maya "$maya" --llama "$llama"
python3 -B tools/maya_stage251.py --share253 --maya "$maya" --llama "$llama" \
  --inputs "$inputs" --clang "$clang" > "$out/loops.csv"
cmp "$out/loops.csv" docs/data/maya-share253-loops.csv
python3 -B tools/maya_prepare.py --trial share253 --maya "$maya" --llama "$llama" --out "$out/pilot"
python3 -B tools/maya_prepare.py --verify "$out/pilot"
```

## After migration

First establish the [stage251 control](maya-pair248.md) against the original reader on the target Xeon. Then use **one share253 binary** with `DS4_TEST_STAGE251=1` and `DS4_IQ1S_ROWS=1` throughout. Change only `DS4_TEST_SHARE253` from `0` to `1` to `0` in fresh processes. Control logs must select `stage251`, the middle log must select `share253`, and both projection lengths must appear with one common FMA mode. Reject allocation fallback. Check all three with `python3 -B tools/maya_startup155.py --trial share253 --compare "$before" "$middle" "$after"`.

Follow the [single-session quality and energy checks](maya-pilot.md#measure-and-roll-back) separately for A1 and B1. Include full CPU calls, time to first token, task time, decode speed and joules per streamed token. Use another clean pair against the original executable before adopting either change. Reset `DS4_TEST_SHARE253=0` to restore local preparation or return to the original executable and environment to remove both changes.
