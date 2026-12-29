# Should a copy window grow after a full match?

**Experiment 180 · DeepSeek V4.1 Flash 1214 Maya-XS · Offline, 29 December 2026.** Keep the current lookup limit for the first Radeon comparison. A progressive limit showed mixed results. The [remembered source offset](report-maya-gfx906.md#experiment-135--recover-a-code-match-after-repeated-lines) is still worth checking independently on edits.

The test starts each file at eight positions, including the current target token. It allows twelve after a full seven-token proposal is accepted and sixteen after a full eleven-token proposal is accepted. A mismatch returns the limit to eight. A shorter complete proposal or a plain step leaves it unchanged. The selector can still use fewer positions.

## Rounds versus rows

Each row below compares a maximum of 16 with the progressive limit. Both arms use the **same index** and the same three-token fallback. These are counts from a teacher-forced CPU simulation with Maya's lookup selector. The last column compares the sums of Maya's initial cost estimates, in relative units.

| Workload | Index | Target calls | Rows evaluated | Files with lower / same / higher cost | Cost estimate change |
|---|---|---:|---:|---:|---:|
| One exact B1 rename | Original | 203 → 224 | 2,397 → 2,333 | 1 / 0 / 0 | −0.85% |
| One exact B1 rename | Remembered offset | 177 → 186 | 2,369 → 2,330 | 1 / 0 / 0 | −0.65% |
| 95 substitutions | Original | 31,107 → 31,419 | 272,210 → 269,886 | 46 / 0 / 49 | −0.38% |
| 95 substitutions | Remembered offset | 26,896 → 26,710 | 272,479 → 270,048 | 55 / 0 / 40 | −0.70% |
| 95 continuations | Original | 41,687 → 41,677 | 129,697 → 128,254 | 90 / 0 / 5 | −0.68% |
| 95 continuations | Remembered offset | 41,677 → 41,674 | 129,701 → 128,280 | 88 / 1 / 6 | −0.67% |

Fewer rows can cost more if they require extra target calls. With the original index, the estimated change on substitutions moves from −0.38% to **+1.11%** with a single-token fallback and **+1.14%** with five tokens. Even in the three-token case, 49 of 95 substitutions get worse. The B1 file covers just one edit from one verified session. The exercise says nothing about correctness on new outputs, live tok/s, TTFT, energy or concurrency.

## Two selectors and a fixed target

* **Match** reproduces the [earlier replay](data/maya-anchor135.csv). It uses each available lookup with at least eight matching history tokens and enough proposed tokens to cover the fallback. On the B1 edit with three fallback tokens and the original index, growing the limit moves from 197 to 208 calls and from 2,371 to 2,355 rows. The [checker](../tools/maya_ramp180.py) reconciles every earlier fixed 8 and 16 count.
* **Policy** runs the pinned [Maya selector](https://github.com/mw00/project-maya/blob/51748ca0ee993e970e7dd15f06bbac624531e102/src/spec/draft_policy.cpp) with its own `choose`, `trust` and `observe` methods. A fresh policy supplies the built-in cost curve by actual window width. The test supplies those values as the observation times. Each file starts cold. A live engine can retain timing state across requests.
* **Alternative draft** uses one plain step or a deliberately perfect alternative of three or five positions, shortened at the end of the file. The multiple-position simulation tests first-token agreement against that alternative, with the trusted lookup path allowed to bypass it. It cannot reproduce DSpark confidence, changing output, tree verification or device timings. A disagreement after a partial lookup still commits the next target token. The code only grows the next limit after observing the result.
* **Accounting** uses one row per target token plus discarded lookup proposals. `units20` is 20 times the sum of the initial relative costs. `lower` and `higher` compare files against the same selector, alternative and index at limit 16. The [table](data/maya-ramp180.csv) includes fixed 8, 12, 16 and growing limits for both selectors, both indices and all three alternatives. Only aggregates are retained.

## Reproduce

The [harness](../tools/maya_anchor135.cpp) uses the [same source files and tokenizer](report-maya-gfx906.md#experiment-135--recover-a-code-match-after-repeated-lines) as 135. The original implementation and the disabled patch must agree on every case. The optimized and ASan/UBSan runs each compared 9,168 file and configuration pairs. The model and release are unchanged.

```sh
python3 -B tools/maya_ramp180_test.py
python3 -B tools/maya_ramp180.py
python3 -B tools/maya_ramp180.py --maya "$maya" --tokenizer "$tokenizer"
CXX="$clang" python3 -B tools/maya_ramp180.py --maya "$maya" --tokenizer "$tokenizer" --sanitize
```

An optional local `--session` adds the exact B1 edit. Without it the independent reproduction checks the 190 public tasks. Before reconsidering this limit, measure [actual time per position and source](maya-width156.md) and [where the copied text came from](maya-origin147.md). Run complete B1 edits and A1 tool tasks separately.
