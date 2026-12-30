# Decoding IQ1_S with byte permutations on Radeon VII

**Offline experiment 255 · DeepSeek V4.1 Flash 1214 · Maya-XS · 30 December 2026.** The one-position gate/up kernel needs 63 vector registers per thread, down from 71. It also has one extra wait instruction. Whether that trade helps a full agent session depends on the hardware. This build has no A1, B1, latency or power result.

![Static instruction counts for the four compiled capacities](img/maya-perm255.svg)

[Experiment 273](maya-step273.md) tests the byte decoder and an early loop exit separately and together. It weights the possible paths by live group size.

## What changes

The [patch](../tools/maya-perm255.patch) uses the existing 8 KiB table. Its entries pack eight values into the low and high nibbles of four bytes. Each digit is 0, 1 or 2. According to the block's sign bit, the required signed bytes are either (−9, −1, 7) or (−7, 1, 9). One [V_PERM_B32 instruction](https://docs.amd.com/api/khub/documents/QCer_iui4EP~tr~Xlf4VGA/content#page=176) can select four bytes. The two operands hold the same palette. The code uses only indices 0 through 2.

This replaces the shifts, bias and sign conversion for the gate and up matrices. Every 32-weight sub-block still uses four grid reads per matrix. The 50-byte weight blocks, scale calculation, input sharing, number of expert visits, dot products and summation order stay the same. No extra VRAM is requested.

The switch applies to the persistent HIP kernel for gfx906 with one pass, one row per logical warp, no early loads, no paired accumulation and the joint gate/up epilogue. It leaves the down projection, IQ1_M, IQ2_XXS, full grid, and capacities 8 and 16 alone. Maya uses capacity 4 for a maximum of 2 to 4 entries. The default `MAYA_IQ_NE56` setting enables capacities 5 and 6. These are grouped positions within a launch. They do not measure concurrent users.

## What was checked

The [Linux replay](https://github.com/labteral/gfx906-stack/actions/runs/52730069802) repeated the 8,388,608 signed code checks and seven fallbacks. [The separate reduction experiment](maya-fold258.md) covers the sums after the dot products. The two patches have independent controls.

| Capacity | Instructions | VGPRs | Wait sites | Dot sites | LDS reads | Vector loads | Spills |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 573 to 550 | 71 to 63 | 26 to 27 | 16 | 10 | 15 | 0 |
| 4 | 1,164 to 1,138 | 74 | 60 to 58 | 64 | 16 | 24 | 0 |
| 5 | 1,356 to 1,332 | 76 | 69 | 80 | 18 | 27 | 0 |
| 6 | 1,550 to 1,526 | 78 | 80 | 96 | 20 | 30 | 0 |

Counts in the [kernel table](data/maya-perm255.csv) cover the complete linked instruction range of each symbol. Each candidate has 16 byte permutation sites. Branches and loop trip counts affect actual execution. A wait site may cost zero cycles if the associated access has completed. The table gives no estimate of time saved per token.

- The [CPU test](../tools/maya_perm255_math.hpp) covers all 2,048 grid indices in each field at both signs, all eight scales and all eight sub-block offsets. It checks 8,388,608 signed bytes against both Maya and ggml's CPU grid. Neighbouring indices vary together. This does not exhaust all combinations of four indices.
- The [wave simulator](../tools/maya_lane145_math.cpp) runs the original and patched gate/up templates on generated data. The 5,120 by 2,304 grouped test compares 11,206,656 FP32 values bit for bit before the lane reduction. Empty and sparse plans add 20,480 more values. Fallback paths add 272,384. ASan and UBSan passed. GPU execution, reductions, activation, final answers and physical occupancy still need checking.
- The [Linux check](maya-linux.md) used the previous 96-unit build for the control and rebuilt `ds4_iq.cu` twice with Clang 23.1.8. The disabled object and linked control matched their originals byte for byte. The full [linked pair](data/maya-perm255-linux.csv) contains 4,172 kernel descriptors in 33 device images. Only image 4 (zero based) differs. The [verifier](../tools/maya_perm255.py) checks all 1,441 other kernels there, including 442 adjusted PC-relative references to the same seven verified constant tables. The changed image is 768 bytes shorter. Bundle padding absorbs the difference, leaving both executables at 57,162,040 bytes.

## Reproduce and roll back

Use the [source pins](maya-pilot.md#prepare-offline) and [Linux compiler inputs](maya-linux.md). The public link command rebuilds all control objects. It never runs the executable.

```sh
set -e
python3 -B tools/maya_lane145_math.py --perm255 --maya "$maya"
CXX="$clang" python3 -B tools/maya_lane145_math.py --perm255 --maya "$maya" --sanitize
python3 -B tools/maya_linux.py --perm255 --maya "$maya" --llama "$llama" \
  --inputs "$inputs" --link-inputs "$link_inputs" --clang "$clang" > "$out/perm255.csv"
cmp "$out/perm255.csv" docs/data/maya-perm255-linux.csv
python3 -B tools/maya_prepare.py --trial perm255 --maya "$maya" --llama "$llama" --out "$out/pilot"
python3 -B tools/maya_prepare.py --verify "$out/pilot"
```

After migration, confirm that both arms launch the intended persistent IQ1_S kernel on the same inputs. A fallback makes the test inconclusive. Time the one-position case separately from the grouped cases and record actual wait time. Keep the unmodified reader, routing and planner in both builds. Run the [quality and energy protocol](maya-pilot.md#measure-and-roll-back) separately for A1 and B1, tracking time to first token, whole task time and joules per streamed token. Use control, trial, control with matching cache conditions. Return to the original executable for rollback. `DS4_TEST_PERM255=1` is a HIP compiler definition. Setting a process variable cannot switch the implementation.
