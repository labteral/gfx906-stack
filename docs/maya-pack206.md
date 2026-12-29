# Return each DSpark proposal and score once

**Experiment 206 · DeepSeek V4.1 Flash 1214 Maya-XS · Offline, 29 December 2026.** The [optional patch](../tools/maya-pack206.patch) replaces two GPU-to-host copies per eligible confidence check with one. The number of synchronization points stays fixed. The changes preserve the original confidence thresholds and target verification. The device has yet to run the new code.

## What is on the critical path?

The [lazy draft loop](https://github.com/mw00/project-maya/blob/51748ca0ee993e970e7dd15f06bbac624531e102/src/ds4/ds4_model.cu) checks whether to continue before computing any head rows, after up to two rows and again after the remaining rows. The original loop reads six token IDs and five confidence scores at each check, even when the only new value is one score. The trial requests only the IDs and scores produced by that stage.

| Full five-proposal round | New IDs | New scores | Original calls / bytes | Trial calls / bytes |
|---|---:|---:|---:|---:|
| Initial score | 0 | 1 | 2 / 44 | 1 / 4 |
| First two proposals | 2 | 2 | 2 / 44 | 1 / 16 |
| Remaining three proposals | 3 | 2 | 2 / 44 | 1 / 20 |
| **Total** | **5** | **5** | **6 / 132** | **3 / 40** |

The seed remains on the host. A score uses a token already in the device prefix. The kernel writes new scores just beyond that prefix, in words that a later sampling stage may reuse. A single stream orders the scores and copy. After synchronization the host copies the score bits into their normal positions before testing the cut. Unused tail entries are cleared. At most eight words of the existing 64-word device buffer are live. No new device allocation or kernel is required.

The guard selects lazy five-row drafting on a single device and session with a 40-layer trunk, three draft layers and 5,120 channels. It excludes sampling from the draft distribution. Target sampling can still be active. Lookup, multi-device draft heads and the concurrent draft path retain their original selection logic.

## What the two historical sessions can tell us

The [reconstruction](../tools/maya_pack206_counts.py) assumes every listed DSpark round qualifies. It checks [prefix counts](data/maya-bonus166.csv) and uses the same successful A1 and B1 sessions as [the confidence study](maya-width156.md). It includes logged DSpark rounds with computed proposals and zero offers, excludes lookup rounds, and cannot count unlogged cuts before the first proposal. The logs give the number of proposals made, with no field recording a third score after two proposals. The range allows both two and three scores.

| Session | Logged DSpark rounds | Stages | Original copies | Trial copies | Original bytes | Trial bytes |
|---|---:|---:|---:|---:|---:|---:|
| A1 agent | 3,068 | 7,372 | 14,744 | 7,372 | 324,368 | 78,752–86,080 |
| B1 coding | 3,103 | 7,422 | 14,844 | 7,422 | 326,568 | 78,832–86,380 |

[Breakdown by number made and offered](data/maya-pack206.csv). These are modeled API calls and payload bytes for the draft checks only. The byte volume is small next to expert weights. Any meaningful gain would have to come mainly from submitting fewer tiny copies. The extra host bookkeeping and the unchanged stream waits may absorb it. There is no measured gain in tok/s, TTFT or energy.

## Offline validation

The [runner](../tools/maya_pack206.py) applies and reverses the patch on the public rank 131 source, then extracts both stage loops. A [CPU stream simulator](../tools/maya_pack206.cpp) queues work until each wait and compares token IDs, score bits, cumulative confidence, prefix lengths and stopping points. It checks all five cut lengths and zero, request limits, forced first proposals, exact thresholds, NaNs, signed zero and fallback paths.

With the switch enabled, 13,235 of 13,247 cases used the new path. Those cases had 25,497 waits in each arm. Production copies fell from 50,994 to 25,497 and payload from 1,121,868 to 251,232 bytes in this synthetic mix. The test rejected injected head, copy and synchronization failures and detected corrupt token and score transfers. It passed ASan and UBSan. The [Linux x86-64 build](data/maya-pack206-linux.csv) adds 3,200 bytes. All 33 linked gfx906 images and their 4,172 descriptors stayed identical.

```sh
python3 -B tools/maya_pack206_test.py
python3 -B tools/maya_pack206_counts.py
python3 -B tools/maya_pack206.py --maya "$maya"
python3 -B tools/maya_pack206.py --maya "$maya" --sanitize
```

Use the [pinned repositories](maya-pilot.md#prepare-offline) and [Linux build instructions](maya-linux.md) with `--pack206`. With access to the local round archives the counts script also accepts `--rounds "$a1_tsv" "$b1_tsv"`. The public data contains aggregates only.

## Device checks and rollback

Prepare `--trial pack206` in an isolated tree. Keep the profile, proposal policy, temperatures and seeds fixed. Use fresh processes with `DS4_TEST_PACK206=0`, `1`, `0`. First set `DS4_TEST_PACK206_AUDIT=1`. In the trial, extra calls recompute scores into the normal device buffer and read both payloads into independent host destinations. The audit compares each live prefix before continuing. It shares the device IDs and cannot detect an incorrect ID common to both reads. Compare actual proposals, scores, accepted lengths and target tokens with the control on fixed prefixes too.

Check the exit status and run `python3 -B tools/maya_pack206.py --audit-log "$log"` on each log, adding `--control` for controls. Require at least 256 stages. Audit totals cover the last reported interval and exclude diagnostic reads. The timers include those reads. **Unset the audit before timing.** Report gated A1 and B1 results separately, including tool calls, file checks, TTFT, wall time, GPU Wh and total system joules per correct task. Measure concurrency independently. Disable the switch and restart, or restore the original executable for full rollback.
