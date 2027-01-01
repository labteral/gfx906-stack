# Checking a streamed expert before publishing its slot

**1 January 2027 · DeepSeek V4.1 Flash 1214 · Maya-XS · Offline check 324.** A streamed expert can land directly in a recent VRAM slot. The [rank131 build](maya-pilot.md) checks the first eligible landing in each layer against the model file. On a failed check it printed `MISMATCH` and kept the new mapping. The [optional patch](../tools/maya-landing324.patch) rejects the mapping and reports a failed window. This concerns the engine's handling of an error. It establishes neither a driver fault nor a cause for any earlier A1 or B1 failure.

## What goes wrong

Maya writes the three matrices into the old expert's slot during a window. The host then retires the old ID and decides whether to keep the new expert for later windows. The old bytes may already be gone. Restoring the previous ID could send the wrong weights to the next computation.

The original code updates the host slot, timestamp and matrix pointers, queues the GPU mapping and counts a successful landing before it checks the bytes. A failed file read or readback does not establish that the weights differ, but it does leave them unverified. A failed device selection could even go unnoticed.

The patch keeps the victim removal, checks the file, device selection, readback and three payload ranges, then publishes only a successful landing. Padding is excluded. On failure it continues processing the remaining slots and flushes pending removals. A later successful check in the same layer cannot turn the failed window into a pass. A failure to allocate the initial update buffers also propagates to the caller.

This is a check after the current window has used the transfer. Suppressing a later cache hit alone cannot validate that window. The single-session and prompt paths return an error through their existing state guards. The multi-sequence path checks the tick before advancing positions. The deferred pipeline has no error return at its tick and marks its sequences dirty. There is no attempt to retract tokens already delivered. Discard a failed session and reload the control.

## Reproduction

The [source check](../tools/maya_landing324.py) reconstructs the pinned public tree in a temporary directory, applies and reverses the patch, and runs the original and modified landing loops in a [CPU fixture](../tools/maya_landing324.cpp). Both loops use the real table-update code with simulated device memory, file reads and transfer results. The fixture checks the main and helper tables after the simulated flush.

| Injected condition | Original | With the patch |
|---|---|---|
| Last payload byte changed in each of three matrices | Published all six | Withheld all six |
| File read, device selection or partial readback fails | Published all six | Withheld all six |
| Five valid paths including an unchecked landing and a change to padding | Existing semantics | All five accepted |
| Incomplete pull or explicit bad flag | Existing rejection | Both rejected |
| Failed first landing followed by a valid one | First check consumed on failure | Second landing verified and published, tick failed |

The first two rows cover both the first check in a layer and the full swap audit. The test also checks the mapping, success count, timestamp and the order of the file read relative to publication. It does not simulate PCIe timing or prove visibility between GPU blocks.

```sh
python3 -B tools/maya_landing324.py --maya "$maya" --sanitize
```

AddressSanitizer and UndefinedBehaviorSanitizer passed with LLVM 23.1.8. The complete patched `ds4_model.cu` compiled as a Linux x86-64 HIP object targeting gfx906 with the [pinned build inputs](maya-linux.md). The window error paths outside the extracted loop were checked in source and compilation only.

For a separate trial, start from a disposable Maya tree with [plan105](../tools/maya-plan105.patch), [cache123](../tools/maya-cache123.patch) and [rank131](../tools/maya-rank131.patch) applied in that order. From this repository run the following with `trial` pointing to that tree.

```sh
patch_file="$PWD/tools/maya-landing324.patch"
git -C "$trial" apply --check "$patch_file"
git -C "$trial" apply "$patch_file"
# Rebuild the trial separately. To restore its source after testing, run
git -C "$trial" apply -R "$patch_file"
```

The check frequency stays unchanged. Ordinary unaudited transfers can still escape verification. Before adoption compare valid controls around the candidate with the same placement and routing. Run A1 and B1 separately with their complete tool, file and test checks. Keep failed answers out of successful throughput, including failures shared by the controls. Record client TTFT, wall time and energy per successful task. No new GPU timings, model answers or energy readings were collected.
