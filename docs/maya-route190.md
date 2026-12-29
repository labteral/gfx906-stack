# Can one Radeon wave select all six DeepSeek experts?

**Offline experiment 190, 29 December 2026.** The [optional patch](../tools/maya-route190.patch) targets the 384-expert, six-pick branch of `route_publish_kernel` on gfx906. The [Linux link check](maya-linux.md) and CPU simulations passed. GPU timing, energy, first token, task time and answer quality remain open.

## Work per position

The [DPP follow-up](gfx906-dpp195.md) changes the last four exchange stages and brings register use back to 22 per lane.

The original selector uses 32 lanes of the first 64-lane wave. It reads a shared score for every expert on each pass and clears the previous winner in shared memory. The trial reads six scores into each of the 64 lanes once. Each lane keeps its own six values across the six selections. The exact same ordering selects larger scores first, then lower expert IDs. The rest of the block publishes the result as before.

| Selector work for 384 experts | Control | Trial |
|---|---:|---:|
| Shared score reads across all lanes, at source level | 2,304 | 384 |
| Local comparisons per active lane over six passes | 72 | 36 |
| Exchange stages per pass, one score and one ID per stage | 5 | 6 |
| Shared writes to remove winners on an ordinary row | 6 | 0 |
| Block threads and full-block barriers on this path | 512 / 2 | 512 / 2 |

The extra exchange stage and higher register use may offset the saved reads. This is only the selector. The initial gate projection, score calculation, normalization, expert placement and transfers are unchanged. The paired lookahead router and the separate prompt router bypass this specialization. Measure actual publisher calls and time before estimating any session benefit.

## Evidence

[CPU harness](../tools/maya_route190.py) · [Block scheduler](../tools/gfx906_lanes.hpp) · [Assertions](../tools/maya_route190.cpp)

The harness extracts both publisher bodies, `route_keep` and the request layout from pinned Maya. It compares all output bytes, including weights, plan addresses, counters, the CPU flag, request fields and untouched storage. It checks ties across lanes and within a lane, tiny and large logits, alternate bias, mixed residency, optional controls, null outputs and both activation copy paths. Non-default scoring settings appear only as equivalence tests.

* 1,024 eligible blocks and 128 other shapes matched, including under AddressSanitizer and UndefinedBehaviorSanitizer. Four disabled compile configurations retained the original preprocessed body.
* An independent sort checked 864 ordinary rows with 516 CPU activation copies and 348 skips. The remaining cases exercise exceptional scores.
* **Known issue in both arms.** In 72 deliberately constructed rows only one expert had a finite biased score. Both selectors repeated it. A selected value becomes `-FLT_MAX` and is still eligible in a tie against the initial maximum. This test preserves the control's behavior to isolate the performance change. It gives no evidence that malformed scores occurred in A1 or B1.

The [separate finite-score repair](maya-finite191.md) exercises the issue in four router entry points. Keep it out of this comparison.

Both x86-64 executables linked at 57,162,040 bytes using the [pinned build inputs](maya-linux.md). The control matched the published digest. The trial used the same 95 unaffected objects and rebuilt `ds4_kernels.cu`. Of 33 HIP images, 32 matched byte for byte. In the changed image the other 201 entry points matched after verifying nine PC-relative references to the original tables and flag. Three paired shared reads load the six values per lane in the trial.

| Linked publisher, Clang 23.1.8 | Control | Trial |
|---|---:|---:|
| Device text, bytes, including fallback | 7,676 | 9,132 |
| Vector / scalar registers | 22 / 48 | 26 / 48 |
| Shared / private bytes | 8,644 / 0 | 8,644 / 0 |
| Vector / scalar spills | 0 / 0 | 0 / 0 |
| Argument segment, bytes | 392 | 392 |

## Reproduce and reverse

```sh
python3 -B tools/maya_route190.py --maya "$maya" --sanitize
python3 -B tools/maya_linux.py --route190 --maya "$maya" --llama "$llama" --inputs "$inputs" --link-inputs "$libs"
python3 -B tools/maya_prepare.py --trial route190 --maya "$maya" --llama "$llama" --out "$out"
python3 -B tools/maya_prepare.py --verify "$out"
```

Use [the isolated pilot](maya-pilot.md) to compare control, trial and control with identical runtime settings. Only the trial defines `DS4_TEST_ROUTE190=1` in HIP. Return to the control executable to reverse it. First check finite scores, six distinct IDs, exact weights, CPU requests and plan bytes on fixed inputs. Reject malformed rows, any divergence or absent kernel coverage. Time the entire routing stage, then separate A1 and B1 runs with the [quality and efficiency checks](maya-rounds142.md). A position within a speculative window belongs to one session. It does not represent a concurrent user.
