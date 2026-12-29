# Which expert starts in VRAM?

**Experiment 171 · 29 December 2026 · DeepSeek V4.1 Flash 1214 Maya-XS.** Changing just one fixed expert in each layer moved planned PCIe traffic by as much as 1.44% with rank131. That is about the size of the gain from [voting](maya-policy.md). Compare both policies with identical starting profiles.

![Planned transfers for two policies at three starting profiles, with a split by window width](img/maya-static171.svg)

## One held interval, six replays

The [archived routes](maya-reuse.md) contain 3,630 windows. The first 1,815 supply the rank131 fit and the prefix counts. The remaining 1,815 have 6,255 rows, including prompt and decode. The same 767 dynamic slots start empty in all six runs. There is one fixed expert and one spare per layer. Transfer costs, multiplicities and cache capacity stay unchanged.

| Initial fixed expert in each layer | Rank131 MB/row | Voting MB/row | Rank131 CPU picks | Voting CPU picks |
|---|---:|---:|---:|---:|
| Lowest index in the recorded initial set | 201.265 | 198.473 | 420,595 | 414,542 |
| Highest count in Maya's shipped profile | 199.187 | 196.450 | 416,282 | 410,228 |
| Highest count in the earlier 1,815 windows | 198.377 | 195.567 | 414,245 | 408,138 |

The archive lists its resident set in index order. It does not say which expert has the most traffic. The first row reproduces all 20 published reference cells for these two policies. The second uses [the profile at the pinned revision](https://github.com/mw00/project-maya/blob/51748ca0ee993e970e7dd15f06bbac624531e102/data/expert-profile-ds4.bin). The last counts every routed pick in the training prefix, including repeats. Both count-based choices use the lower index on ties. Both differed from the earlier assumption in all 40 layers. The comparison assumes zero skipped experts and holds the original number of slots per layer constant. A fresh placement in the engine can also change the slot counts and pin order.

**Width matters.** Across the three starting profiles, voting reduced planned bytes by 1.54–1.57% for widths 1–6. It increased them by 0.29–0.46% for widths 7–16. These are simultaneous positions in one window. They cannot establish single-user throughput, throughput with concurrent requests or energy savings.

[Aggregate counts](data/maya-static171.csv) · [Replay](../tools/maya_static171.py) · [Startup check](maya-startup155.md)

```sh
python3 -B tools/maya_static171.py
python3 -B tools/maya_fixed171_test.py
# Optional local reproduction with NumPy and the private archive
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -B tools/maya_static171.py --trace "$trace" --maya "$maya" > static171.csv
cmp static171.csv docs/data/maya-static171.csv
```

## Keep the two inputs fixed for live tests

The engine reads two different files. The [initial profile](https://github.com/mw00/project-maya/blob/51748ca0ee993e970e7dd15f06bbac624531e102/src/ds4/ds4_model.cu#L7209-L7239) holds unsigned counts for the trunk or the trunk plus the draft layers. It can be updated at the end of a run. The [rank131 table](../tools/maya-rank131.patch) holds signed prediction coefficients for the 40 trunk layers. All three archived rank131 logs show a profile path and an accepted table. Neither marker records the content. The historical speed and quality results stand as individual sessions. We cannot confirm retrospective equality of both inputs.

The optional [snapshot helper](../tools/maya_fixed171.py) runs locally and never starts the engine. Supply the intended initial profile explicitly. Use a new private directory outside the repository. Sizes must be 61,440 or 66,048 bytes for the profile and 11,827,200 for the rank table. Use a single snapshot throughout a comparison. The helper creates read-only copies and a private checksum file, then removes write permission from the directory because Maya can replace a profile by renaming a temporary file.

```sh
python3 -B tools/maya_fixed171.py --freeze "$fixed" --profile "$profile" --rank "$table"
fixed=$(cd "$fixed" && pwd -P)
export DS4_TEST_RANK131="$fixed/rank131.bin"
python3 -B tools/maya_fixed171.py --verify "$fixed"
```

For the isolated [pilot](maya-pilot.md), pass `--expert-profile "$fixed/expert-profile.bin" --profile-readonly` in the engine arguments for **each** fresh process. Keep `--profile-out` unset. Do not enable `--repeatable` for this test because it also changes the PCIe split. In a container, expose the directory read-only at the same absolute path and pass the rank variable to the engine explicitly. Verify the files and setting before and after each arm. To verify the profile marker, run the log check in the path namespace seen by the engine.

```sh
python3 -B tools/maya_fixed171.py --verify "$fixed"
python3 -B tools/maya_startup155.py --fixed "$fixed" --compare "$before" "$trial" "$after"
# Add --trial vote138 for a voting comparison.
```

The startup check requires one exact profile path before the pin and rank markers in each log. It rejects missing, ignored, repeated or fallback profiles. The separate preflight checks the rank path in the calling environment. It cannot prove a launcher forwarded that setting, that the engine received the read-only flag or that no other process temporarily changed a file. Check the effective launch configuration independently. The snapshot does not freeze live cache evolution.

Run A1 and B1 separately. Keep every attempt, including any control that fails quality. Compare matched request work, timing and joules only for complete passing brackets. Leave the original model and its default profile untouched. For rollback, restore the original arguments and environment and retire the private snapshot. Never publish either input, the local hashes, paths or logs.
