# Preparing two input addresses per expert assignment

**Offline experiment 276 · DeepSeek V4.1 Flash 1214 Maya-XS · Radeon VII · 30 December 2026.** The compiler emits eight extra instructions in the first wave to prepare the input addresses. All four waves use them five times. With byte selection enabled, the estimated work from the first barrier through the last dot iteration falls by **5.0%**. The wider reads could cost more time than the arithmetic they replace. Device performance, energy and model quality are still open.

![Four-wave instruction counts with row setup, split by decoder and active group size](img/maya-addr276.svg)

[Experiment 292](maya-perm292.md) uses `perm276` as the control and accounts for the first grid fill separately from each item's five passes.

[HIP patch](../tools/maya-addr276.patch) · [Four-wave estimates](data/maya-addr276-window.csv) · [Per-iteration estimates](data/maya-addr276-work.csv) · [All paths](data/maya-addr276-paths.csv) · [Kernel resources](data/maya-addr276.csv)

## What changes

The [early exit kernels](maya-step273.md) share a row index. Each lane uses it to find the start of the Q8 row and its scale array. This patch makes the threads that already load group entries compute the two full-width pointers. They write each pair to an aligned 16-byte slot before the existing second barrier. Entry IDs for output stay separate. No prediction, approximation or change to selected experts is involved.

The scope is three persistent IQ1_S gate/up kernels for groups with four, five and six slots. A single active input within a group still uses a grouped kernel. A one-position launch uses a different kernel and stays unchanged. All counts refer to one client. The [group frequencies](data/maya-pick271-work.csv) come from one mixed prompt and verification sequence. They do not measure A1, B1 or concurrent clients separately.

| Decoder | Build | Setup per block | Five passes, four waves | Combined | Wait sites | VGPRs at 4 / 5 / 6 slots |
|---|---|---:|---:|---:|---:|---|
| Original | `step273` | 167.7 | 4,271.7 | 4,439.4 | 128.8 | 76 / 78 / 80 |
| Original | `addr276` | 175.7 | 4,047.9 | 4,223.7 | 86.9 | 74 / 76 / 78 |
| Byte selection | `perm273` | 167.7 | 3,771.7 | 3,939.4 | 108.8 | 74 / 76 / 78 |
| Byte selection | `perm276` | 175.7 | 3,567.9 | 3,743.7 | 86.9 | 74 / 76 / 78 |

The [checker](../tools/maya_addr276.py) follows the grouped path in the linked code. Only wave zero loads the group entries. The other waves skip the two stores. A 5,120-element input gives 160 Q8 blocks and each lane steps by 32. All five passes reach the same exit test. The last takes the exit branch. With one active input, `perm276` saves eight instructions per pass and wave, or 152 after paying for setup. All 605,668 groups contribute to the weighted estimate, including 365,896 with one active input and 6,506 at capacity.

These are modeled wave instruction counts. They omit the prologue, codebook fill, scheduling, reductions, activation, final stores and other kernels. Wait sites may cause no stall. The staged versions read 16 bytes of shared data per active row instead of four and use `flat_load` for the three activation reads. The Q8 and scale payload is unchanged. Shared storage rises from 8,224 / 8,244 / 8,248 to 8,272 / 8,296 / 8,312 bytes per block. Both barriers remain in place. There are no spills.

## Checks and boundaries

* The [original decoder pair](data/maya-addr276-linux.csv) and [byte selection pair](data/maya-perm276-linux.csv) use the same Clang 23.1.8 build. Each disabled object and executable matched its earlier control byte for byte. Only three of 1,445 kernels in one of 33 HIP images changed. The other IQ kernels match after resolving zero and 438 table references respectively. Host code outside the bundle and build ID matched.
* In each [CPU simulation](../tools/maya_lane145_math.cpp), every lane checked 16,436 published row pairs across the cases. All 11,206,656 grouped, 20,480 sparse or empty and 272,384 fallback values matched before reduction. Both variants passed AddressSanitizer and UndefinedBehaviorSanitizer. Deliberately substituting the first input row or the first scale row triggered the corresponding check.
* The simulator checks addressing and arithmetic. It cannot establish GPU scheduling, final output quality or tok/s.

## Reproduce and roll back

Use [the pinned inputs and linker](maya-linux.md) with a fresh output directory. Both builds in each pair enable `DS4_TEST_STEP273=1`. The `perm276` pair also enables `DS4_TEST_PERM255=1`. Only the trial enables `DS4_TEST_ADDR276=1` in HIP.

```sh
set -e
python3 -B tools/maya_linux_test.py
python3 -B tools/maya_addr276.py | cmp - docs/data/maya-addr276-work.csv
python3 -B tools/maya_addr276.py --window | cmp - docs/data/maya-addr276-window.csv
python3 -B tools/maya_lane145_math.py --maya "$maya" --addr276
python3 -B tools/maya_lane145_math.py --maya "$maya" --addr276 --perm255
for arm in addr276 perm276; do
  python3 -B tools/maya_linux.py --"$arm" --maya "$maya" --llama "$llama" \
    --inputs "$inputs" --link-inputs "$link_inputs" --clang "$clang" > "$out/$arm.csv"
  cmp "$out/$arm.csv" "docs/data/maya-$arm-linux.csv"
  python3 -B tools/maya_prepare.py --trial "$arm" --maya "$maya" --llama "$llama" --out "$out/$arm"
  python3 -B tools/maya_prepare.py --verify "$out/$arm"
done
```

After migration, time the grouped projections with one active input and at capacity. Compare each pair independently before changing down projection, scheduling or routing. Check outputs first. In [separate single-client A1 and B1 trials](maya-pilot.md#measure-and-roll-back) retain tool checks, exact files, tests, accepted tokens per round, decode, first-token latency, task time, GPU Wh and joules per token. Report concurrency separately. Return to the paired control to disable address staging or to the original rank 131 executable to remove all experimental switches.
