# Predicting a repeated change while copying code

**Experiment 185 · DeepSeek V4.1 Flash 1214 Maya-XS · CPU replay, 29 December 2026.** On the exact B1 rename, the [original lookup](maya-ramp180.md) needed 203 simulated verification rounds. Learning the edit after two examples reduced that to 192. With [the previous match offset](report-maya-gfx906.md#experiment-135--recover-a-code-match-after-repeated-lines) enabled in both arms, rounds fell from 177 to 165. Six changed guesses reached the verifier on that file. All six matched at the first changed token.

This experiment supplies the location of the source file to the predictor. It replays one file from a successful session. The model never ran. There is no new B1 speed, quality or energy measurement.

![Rounds and positions for edits and stopping controls](img/maya-rewrite185.svg)

## What the simulation knows

The [proposer](../tools/maya_rewrite185.cpp) starts at the beginning of the original file. Each trial prepares its draft before the simulator reads the next reference token. A change must have at least eight matching tokens on both sides. The right side must rejoin at an unambiguous offset in the local search. Each side of the change can contain up to six tokens. Insertions also need a matching neighbor. Repeated changes are learned from the current committed output alone. A conflicting copy invalidates the rule.

The policy can decline a modified draft. A target mismatch still commits the correct reference token. The code counts a hit or miss only when verification reaches the first different position. The verifier checks the entire selected window. The [cost model](maya-ramp180.md) uses Maya's initial relative costs and an ideal alternative of one, three or five correct tokens. It excludes the cost of learning a substitution. It cannot predict time saved on the hardware.

## Benefits depend on whether the edit continues

All rows here use the remembered offset, at most 16 positions and the three-token alternative. File counts compare estimated work with the same lookup and no substitutions. The two thresholds require two or three matching edits before applying a rule.

| Output | Rounds at threshold 2, before → after | Positions before → after | Estimated cost, 2 | Estimated cost, 3 | Files cheaper / dearer at 2 |
|---|---:|---:|---:|---:|---:|
| Exact B1 file | 177 → 165 | 2,369 → 2,300 | −3.35% | −0.94% | 1 / 0 |
| Append to every occurrence | 26,896 → 22,791 | 272,479 → 266,724 | −4.03% | −3.72% | 88 / 3 |
| Replace the whole name | 28,234 → 24,062 | 274,190 → 267,832 | −4.18% | −3.74% | 88 / 1 |
| First half only | 21,331 → 19,742 | 262,805 → 261,014 | −1.51% | −1.32% | 72 / 11 |
| First two only | 16,796 → 16,842 | 255,335 → 255,830 | +0.20% | 0.00% | 0 / 57 |
| First three only | 18,032 → 17,950 | 256,216 → 256,496 | +0.05% | +0.17% | 29 / 42 |

If the user stops after precisely two edits, all 61 modified guesses reaching the changed position were wrong. Raising the threshold moves that risk to the next occurrence. The 95 unchanged copies, 95 single edits and 95 continuations showed no change. Generalizing to ordinary requests requires locating the file without a supplied offset, bounding history and checking partial edits, tool syntax and drift into a different file.

## Reproduce

The [Python driver](../tools/maya_rewrite185.py) uses the same [public files, pinned source and tokenizer prerequisites](maya-ramp180.md) as experiment 180. It changes the most frequent identifier with at least six characters. Full replacement uses a leading `v` and the reversed identifier. The [aggregate table](data/maya-rewrite185.csv) includes both lookup indexes and all fallbacks, with controls matching the earlier policy replay.

```sh
python3 -B tools/maya_rewrite185.py
python3 -B tools/maya_rewrite185.py --maya "$maya" --tokenizer "$tokenizer"
python3 -B tools/maya_rewrite185.py --maya "$maya" --tokenizer "$tokenizer" --sanitize
```

The first command validates all 162 cells. The next two reproduce the 144 public cells. Add `--session` with a local, complete B1 result to include the 18 private-file aggregates. Add `--csv` to emit fresh counts. Only counts leave the replay. Both normal and ASan/UBSan runs matched, including the private-file check. No engine setting changed.
