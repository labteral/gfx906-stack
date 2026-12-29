# Can the sampler return the next token in the same readback?

**Experiment 166 · DeepSeek V4.1 Flash 1214 Maya-XS · Offline, 29 December 2026.** In sampled generation Maya checks the proposed sequence on the GPU and waits for the decisions. When every draft survives, the same target pass already has logits for the next token. The baseline then launches an ordinary draw and waits again. [This patch](../tools/maya-bonus166.patch) asks the existing verifier to sample that row alongside the five decisions. It consumes the extra result only after full acceptance.

![Full and rejected windows in two passing single-user tasks](img/maya-bonus166.svg)

The [by-value alternative](maya-point167.md) removes both explicit input copies and adds a dedicated kernel. The two patches are independent trials on the same initial source.

## Which windows to try

The [reconstructed table](data/maya-bonus166.csv) separates DSpark from lookup for each width from 2 to 16. A width-six window means five proposed tokens plus the current token. It is the strongest candidate among the widths shared by the two proposal sources when comparing the fraction of cases that need the extra draw. Width two offers more potential wait eliminations and many more discarded draws.

| Passing serial session | Width | Full windows | Rejected windows | Full share |
|---|---:|---:|---:|---:|
| A1 agent | 2 | 597 | 466 | 56.16% |
| A1 agent | 6 | 522 | 90 | 85.29% |
| B1 coding | 2 | 589 | 498 | 54.19% |
| B1 coding | 6 | 559 | 87 | 86.53% |

The [auditor](../tools/maya_bonus166_counts.py) joins six public tables. For a draft length `p`, the number of DSpark windows of exactly that length equals offers at `p` minus offers at `p+1`. Full windows equal accepted positions at `p` minus positions reached at `p+1`. Lookup has its own [length and acceptance histogram](data/maya-lookup135.csv). Totals reconcile with the [width counts](data/maya-xq134.csv), the [confidence bins](data/maya-calibration157.csv), source and turn ledgers, including both spans of continued requests. The original filter keeps requests of at least 32 generated tokens. Width one and the [unassigned rows](maya-rounds142.md) contribute no proposals.

If all the width-six cases qualified, A1 could skip 522 second waits at the cost of 90 unused draws. B1 could skip 559 at the cost of 87. The archived counters do not record all the eligibility conditions or the sampler delay. These are counts of opportunities. Neither task was rerun.

## Why the sixth row is an ordinary draw

The [pinned sampler contract](https://github.com/mw00/project-maya/blob/51748ca0ee993e970e7dd15f06bbac624531e102/include/maya/kernels/sampler.hpp#L69-L74) specifies an ordinary draw if the supplied draft is absent from the draft distribution. The sixth entry sets that distribution to a point at vocabulary ID 0 and supplies the distinct valid ID 1. Its proposal probability is zero. The [existing implementation](https://github.com/mw00/project-maya/blob/51748ca0ee993e970e7dd15f06bbac624531e102/src/kernels/cuda/sampler.cu#L439-L505) then uses the ordinary seed and counter plus five. Both 0 and 1 remain possible outputs. The original five rows, acceptance uniforms, rejection distribution, and prefix comparisons are unchanged.

On full acceptance the candidate launches once and waits once. On a rejection it still launches once and returns the original first mismatch. This uses the existing six rows of logits and adds no target forward. It transfers one more 776-byte proposal list and a four-byte ID to the device on every eligible window, plus four bytes returned on a rejection. A second wait might cost less than the additional work. A different compiled path for the ordinary and verifier draws could also affect rounding on real hardware.

The guard selects only sampled, linear verification of five point proposals on one device and one sequence, with the 40-layer, 5,120-dimensional trunk and three MTP layers. It excludes matched sampled draft distributions, penalties, bias, log probabilities and FLy. Greedy verification and the concurrent scheduler retain their own paths.

## What was checked

The [host test](../tools/maya_bonus166.py) extracts the original and modified dispatch, ordinary row function, pseudorandom draws and post-selection sampling arithmetic from pinned sources. The [CPU harness](../tools/maya_bonus166.cpp) supplies sorted finite candidates, emulated stream operations and small vocabularies. It checks every returned proposal decision, accepted prefix, next token and ordinary draw, including all six possible prefix lengths, tied scores, counter wrap, top-k, top-p and min-p changes. Guard cases exercise the fallback choice with stubs for unrelated features.

The same 12,480 synthetic windows ran with the switch off and on. They included 9,360 eligible completed windows, 3,647 with all proposals accepted, plus 240 injected peer failures. All checked decisions matched the original and compiled-out paths with optimized CPU builds and under ASan and UBSan. The transfer and synchronization counts are checks on the host control flow. They do not measure queueing time, device radix selection, device arithmetic, model quality or throughput.

```sh
python3 -B tools/maya_bonus166_counts.py
python3 -B tools/maya_bonus166_counts_test.py
python3 -B tools/maya_bonus166.py --maya "$maya"
python3 -B tools/maya_bonus166.py --maya "$maya" --sanitize --cxx clang++
```

The [Linux link check](maya-linux.md) with `--bonus166` produced [two complete CLI files](data/maya-bonus166-linux.csv). The 57,162,040-byte control reproduced its previous digest. The new executable adds 1,880 bytes. It changes the host scheduling path and keeps all 33 linked gfx906 images byte-identical. The sixth row uses a different kernel from the separate ordinary draw, so this still requires a device parity check.

## Reversible hardware test

Use the [pilot guide](maya-pilot.md) with `--trial bonus166` to build a single disposable executable. Both arms compile HIP with `-DDS4_TEST_BONUS166=1`. Start fresh processes with `DS4_TEST_BONUS166=0`, then `1`, then `0`. Only the exact value `1` enables the change. The normal pilot keeps `DS4_TEST_BONUS166_AUDIT=0`.

For a separate diagnostic pass set `DS4_TEST_BONUS166_AUDIT=1` in both arms. Exclude warmup, then run `python3 -B tools/maya_bonus166.py --log "$log" --active 1` for the trial and `--active 0` for controls. A line records the mode and whether all proposals held. Count only complete diagnostic logs. The reader rejects missing eligibility, mixed settings and malformed markers. Disable logging for timing.

Start with identical logits, target seeds and proposal sequences and require identical next tokens, including mismatch cases. Then compare [matched requests](maya-requests164.md) with live A1 and B1 scored separately. Track TTFT, total seconds, GPU Wh and joules per streamed token. Use held-out tasks and repeat trials. Timing-sensitive lookup can change later decisions even when the sampler matches on a fixed window. Any quality failure excludes that run. To revert, restart with the switch unset or return to the original build.
