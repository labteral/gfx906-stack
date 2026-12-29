# Repeated expert IDs when a router runs out of scores

**29 December 2026 · Correctness experiment 191.** The [wave64 comparison](maya-route190.md) exposed this case in the original Maya code. The [repair](../tools/maya-finite191.patch) is a separate, optional HIP build for Radeon VII. It does not enable the wave64 selector.

## One valid expert, six requested slots

Take 384 equal finite logits. Let only expert 43 have zero bias and give the others negative infinity. The first winner is 43. The existing kernel replaces its score with `-FLT_MAX`. This value can still win the next reduction because it equals the starting maximum and has a lower ID than the initial index. The resulting ID can be counted, queued and weighted repeatedly. Even an ordinary finite score of exactly `-FLT_MAX` can collide with this marker.

| Publisher output on this example, no trimming | Original | Optional repair |
|---|---|---|
| CPU request IDs | 43, 43, 43, 43, 43, 43 | 43, −1, −1, −1, −1, −1 |
| Number of times expert 43 is counted with profiling on | 6 | 1 |
| Weight assigned to the first slot | One sixth of the scale | Full scale |
| Other five slots | Repeated work | Zero weights and zero plan addresses |

A removed score now becomes negative infinity, strictly below every finite score. The four entry points also exclude positive infinity and NaN from selection. The existing no-winner path gives padded slots an in-bounds device ID with zero weight, or −1 for the host request and lookahead. As soon as no candidate remains, all later slots are padding. The optional weight and rank filters therefore use only the valid prefix. This matters when an invalid slot points to index zero and its unbiased score would otherwise affect normalization.

**Scope.** This handles exceptional scores in the router. Any nonfinite scores on a real model still require diagnosis and disqualify that trial from a quality result. There is no evidence linking these inputs to a historical A1 or B1 failure. The issue is in engine logic. No ROCm runtime or driver change is involved.

## CPU comparisons and Linux link

[Reproduce](../tools/maya_finite191.py) · [Test cases](../tools/maya_finite191.cpp) · [Common lane simulator](../tools/gfx906_lanes.hpp)

The fixture executes both sets of pinned kernel bodies on 384 rows each. Each row runs seven 512-thread blocks per arm, including both halves of the paired router with both reduction modes. A separate sort checks ordered winners, masking, normalized FP32 weights, plans, CPU flags, counters and lookahead against the valid candidates. The fixture skips inter-block publication by passing the original null arrival counter.

* All 192 control rows matched byte for byte. They include ties, zero scores and partially invalid rows with enough ordinary winners.
* All 192 directed edge cases matched the reference after repair. Some paths already handled particular inputs. The counts below show how many rows changed per output, with overlap between columns. The 488 empty lookahead slots use −1.
* The same checks passed under AddressSanitizer and UndefinedBehaviorSanitizer. All four disabled compile controls matched the original preprocessed kernel bodies.

| Output checked | Rows changed out of 192 edge cases | Vector registers before / after | Scalar registers before / after |
|---|---:|---:|---:|
| Prompt IDs and weights | 192 | 21 / 22 | 41 / 41 |
| Publisher IDs, weights and plan | 146 | 22 / 23 | 48 / 54 |
| Lookahead request | 168 | 22 / 23 | 38 / 38 |
| Paired request, either mode | 190 | 22 / 23 | 57 / 62 |

The [Linux x86-64 link check](maya-linux.md) with Clang 23.1.8 kept 32 of 33 images byte-identical. The other 198 kernel bodies in the affected image match after checking nine PC-relative addresses. All four changed entries retained their argument and shared-memory sizes with zero spills. The check reused 95 objects from the verified control. There is no GPU timing or energy result.

## Test or reverse

```sh
python3 -B tools/maya_finite191.py --maya "$maya" --sanitize
python3 -B tools/maya_linux.py --finite191 --maya "$maya" --llama "$llama" --inputs "$inputs" --link-inputs "$libs"
python3 -B tools/maya_prepare.py --trial finite191 --maya "$maya" --llama "$llama" --out "$out"
python3 -B tools/maya_prepare.py --verify "$out"
```

Only the [trial executable](maya-pilot.md) defines `DS4_TEST_FINITE191=1`. The control restores the original behavior. Before any adoption, exercise the exceptional rows in isolation on hardware, verify ordinary model inputs have six distinct finite winners with identical IDs and weights, then check separate A1 and B1 tasks for quality, decode, first token, elapsed time and energy. Keep the two selector experiments separate.
