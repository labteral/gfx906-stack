# Align the second query projection without padding

**Experiment 165 · DeepSeek V4.1 Flash 1214 Maya-XS · Offline, 29 December 2026.** The [query overlay](../tools/maya-row165.patch) groups Q6_K codes across a complete row. Compared with [packing each block](maya-scope158.md), the address model counts 26.1% fewer visits to 64-byte regions. At four columns the compiled kernel uses two extra vector registers and adds one memory wait site. Both results need checking on the Radeon VII.

![Modeled reads across 64 rows and compiler counts by column](img/maya-row165.svg)

## A row can start at any even offset

Each of the 40 unsplit `wq_b` matrices has 32,768 rows of 1,280 weights. Each row occupies five 210-byte blocks. Unlike [the output projection](maya-row162.md), the 1,050-byte stride visits all 32 even offsets within a 64-byte region. Padding to 1,088 bytes would add 47.5 MiB across these matrices.

Packing uses the address of the destination row on the device. Let `lead = (-address) & 63`. Place the first `lead` scale bytes before the code planes and the remaining scales after them. The 640 low-bit bytes and 320 high-bit bytes then both start at a 64-byte boundary. The five FP16 factors occupy bytes 1,040–1,049. The original file and total matrix allocation of 1,376,256,000 bytes stay unchanged. Moving a packed row to a different alignment would invalidate it.

The [address model](../tools/maya_query165.py) starts at a 128-byte boundary. It follows eight wave64 groups through 64 consecutive rows, the complete stride cycle modulo 128. Each wave covers eight rows. Each set of eight lanes processes blocks 0, 4, 1, 2 and 3. Count distinct aligned regions separately for each field, step and wave. The same region can appear several times. Both layouts cover all 67,200 bytes.

| Region size | [Block 158](data/maya-row165-loads.csv) | Row 165 |
|---|---:|---:|
| 32 bytes | 3,240 | 2,700 |
| 64 bytes | 2,260 | 1,670 |
| 128 bytes | 1,770 | 1,465 |

The lower count comes from the two code planes. At 64 bytes, the split scale field costs ten extra visits. Cache reuse, physical transfers, elapsed time and energy remain unknown.

## What the compiler emitted

The [102 records](data/maya-row165.csv) compare the original, block and row variants in 34 specializations with LLVM 23.1.8 on `gfx906:sramecc+:xnack-`. The original and block metrics match the independent output projection build. Specializing the query width reduces the number of loops in the eight-lane assembly from four to one. Both layouts still process five blocks. Static load counts and load widths match.

The default HIP dispatch in the CPU fixture selects eight lanes per row through six columns. At three columns the register count falls from 64 to 47. At seven and eight columns it selects `rows2_hold`, which uses 72 vector registers and 66 VM wait sites, up from 68 and 62. The four-row fallbacks for four and eight columns relax the launch bound to avoid vector spills. The eight-column fallback grows from 84 to 114 vector registers. The generic 16-column kernel retains two scalar spills. Live kernel selection and occupancy need measurement.

## Reproduce the checks

Use [the pinned sources](maya-pilot.md) and [the compiler and link inputs](maya-linux.md). The [CPU harness](../tools/maya_row165.cpp) checks 268,800 bit positions over all alignment phases, inverts 3,205 blocks and checks 165,120 codes. It compares 842,240 prompt values per layout in FP32 and FP16. The two upstream FP32 expressions differ on the sign of 8,508 zeros. Each expression retains its own original bits.

The 592 lane cases cover 119,552 row and column pairs and 3,528,448 bitwise comparisons before the final reduction. The upload fixture selected 40 query layers in 1,334 attempts. Six bad captures were rejected. ASan and UBSan passed. The [Linux link](data/maya-row165-linux.csv) contains 33 device images and 4,237 kernel descriptors.

```sh
python3 -B tools/maya_query165.py
python3 -B tools/maya_query165.py --loads | cmp - docs/data/maya-row165-loads.csv
python3 -B tools/maya_row165.py --maya "$maya"
CXX="$clang" python3 -B tools/maya_row165.py --maya "$maya" \
  --inputs "$inputs" --clang "$clang" --sanitize
python3 -B tools/maya_linux.py --maya "$maya" --llama "$llama" \
  --inputs "$inputs" --link-inputs "$link" --clang "$clang" --row165 > row165.csv
cmp row165.csv docs/data/maya-row165-linux.csv
```

## Reversible hardware test

Prepare `--trial row165` with the [pilot tool](maya-pilot.md). It applies 140, 158 and 165 in order. The private tag `0x165006` requires a fresh build of every object that reads it. Compile HIP with `-DDS4_TEST_Q6140=1`. Keep `DS4_TEST_Q6140_SCOPE=wq_b_row165` fixed and use `DS4_TEST_Q6140=0`, `1`, `0` in separate processes with the same executable.

```sh
python3 -B tools/maya_row165.py --log "$before" --mode off
python3 -B tools/maya_row165.py --log "$trial" --mode active
python3 -B tools/maya_row165.py --log "$after" --mode off
```

Require complete startup, all 40 upload markers only in the trial, identical scores on fixed prefixes and full task checks. Run A1 and B1 separately with one session. Compare per-request rates, total decode, TTFT, task time, startup cost, GPU Wh and joules per token. Repeat the same bracket for `scope158-wq_b` to separate the effect of row alignment from the earlier change in packing. Unset both variables and restart with the original build to revert.
