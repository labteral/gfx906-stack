# Qwen4-35B-A3B · Lane exchanges in the hyper-connection reader

**Offline experiment 266 · 30 December 2026.** The four-slot kernel contains 86 wait instructions, down from 190. It also executes extra arithmetic on some paths. The net cost on a Radeon VII is unknown. All 32 simulated windows matched the original down to the last byte.

![Static wait sites, floating-point adds, instruction totals and vector registers by position count](img/qwen4-hcf266.svg)

[HIP patch](../tools/qwen4-hcf266.patch) · [Compiler report and hashes](data/qwen4-hcf266.csv) · [Verification driver](../tools/qwen4_hcq262.py) · [Host simulation](../tools/qwen4_hcq262.cpp)

The [earlier Pro VII profile](report-qwen4-gfx906.md#where-the-time-goes-internal-profiler) spent 5.67 of 23.6 sampled GPU milliseconds in all hyper-connection reads for a four-position window. That figure includes both projections, normalization, weight traffic and synchronization. It gives no timing for these exchanges. A window here belongs to **one sequence**. Three positions still use four slots.

## What changes

In each reduction step, the original code selects a value to keep and a different value to send to its partner. Because the partner has the opposite lane bit, it sends back the same array index the local lane kept. The trial computes both candidate sums and selects the required one. This preserves the order of the selected additions for finite inputs. It lets the compiler combine a cross-lane read with a floating-point add using data parallel primitives (DPP).

* At distances 1 and 2, the lanes exchange values within a group of four. At distance 8 a rotation exchanges the halves of a 16-lane row. At distance 4 the lower group needs a left shift, the upper group a right shift. The unused result can cross a group boundary. See [Vega 7 nm ISA, table 81](https://docs.amd.com/api/khub/documents/QCer_iui4EP~tr~Xlf4VGA/content#page=276).
* The last single pair and the longer exchanges keep the original instructions. At four slots, the normalization and injection sums also interleave independent positions. Only lane zero publishes each sum. Its dependencies at distance 4 all use the left shift.
* The dense projections share the original reduction helper. An initial edit changed all 30 of those kernels as well. Only the hyper-connection call sites now request the new specialization. The binary check enforces that boundary.

| Positions | DPP adds | Separate swizzles | Wait sites | 16-byte loads | Vector / scalar registers | Delay slots |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 0 to 24 | 33 to 21 | 89 to 77 | 45 | 94 / 56 | 1 |
| 2 | 0 to 56 | 57 to 29 | 120 to 92 | 53 | 107 / 56 | 4 |
| 3 or 4 | 0 to 152 | 107 to 15 | 190 to 86 | 69 | 125 / 57 | 9 |

The table counts static instructions across the entire kernel. Loads, register counts, shared memory, barrier sites and delay slots stayed fixed at every width. There were no spills. At four slots the extra sums took the FP32 add count from 145 to 205. Cache misses and data dependencies determine how long a wait actually stalls. A version with a separate inline helper needed 71 vector loads and ten delay slots at four slots. The selected version expands the same steps at the two call sites.

## Reproduce and revert

The [Linux host check](https://github.com/labteral/gfx906-stack/actions/runs/52757751083) matched all 4,209,664 bytes across 32 windows, including 2,560 Q8 blocks. It also caught all 8,192 changed outputs in the negative control.

```sh
python3 -B tools/qwen4_hcq262.py --hcf266
python3 -B tools/qwen4_hcq262.py --hcf266 --sanitize
python3 -B tools/qwen4_hcq262.py --hcf266 --strata "$strata" --inputs "$inputs" --clang "$clangxx"
```

The first two commands use the [CPU harness](../tools/qwen4_hc_replay.hpp) and the original source embedded in the project patches. They cover positions 1 through 4, every combination of residual update, injection and Q8 output, shuffled block order, padded strides and zero data. The 4,209,664 bytes include intermediate values, 2,560 Q8 blocks, unused storage and guards. Replacing the right shift by a left shift in a negative control changed all 8,192 mixed outputs in one four-position window. AddressSanitizer and UndefinedBehaviorSanitizer passed.

The last command uses the [pinned HIP inputs](qwen4-hip.md) and LLVM 23.1.8. It checks the DPP operands and masks, the three reader bodies and the 30 unrelated kernels. Disabling the change reproduced the complete control object byte for byte. The driver also reverses the patch and compares the source tree.

To test after migration, apply only this overlay to the Strata series through 0067 in a separate build. Compile `gfx906_narrow.cu` with `STRATA_TEST_HCF266=1`. Leave [Q8 packing](qwen4-hcq262.md) and [specialization for three positions](qwen4-hc235.md) disabled. Check the narrow dispatch, intermediate values, window hashes, accepted tokens, final answers and tool calls on the card. Reject any discrepancy. Bracket each trial with the original build using the same inputs, placement, clocks and sampling. Record latency by width, sustained single-session decode, time to first token, total task time, GPU Wh and joules per token. Keep concurrency separate. Restore the original binary to revert. The packaged series is unchanged.
