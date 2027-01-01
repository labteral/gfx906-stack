# When can Qwen4 reuse an expert copy in VRAM?

**1 January 2027 · Qwen4-35B-A3B · Offline check 325.** Strata lends part of the expert cache to prompt processing. A second copy in spare VRAM can save the next upload from RAM. If a refresh writes only the first part of an expert and the stream reports an error, the original code can label the mixed bytes with the new expert's ID. A later prompt can then restore them as a cache hit.

The [optional patch](../tools/qwen4_shadow325.patch) waits for the existing completion check to succeed before updating IDs. If a submission fails, it stops issuing copies and waits for those already accepted. Either failure invalidates the shadow and stops the refill before the residency table is uploaded. This also prevents reuse under the old ID after an in-place write. An allocation failure still permits the regular host refill.

## What the tests show

The [CPU fixture](../tools/qwen4_shadow325.cpp) runs the original and modified cache methods with a simulated stream. It keeps writes pending until synchronization and varies slot sizes. Each error is injected separately.

| Case | Observation |
|---|---|
| Partial write during refresh of the first, middle or last expert | All three original runs restored incorrect bytes. The patch rejected all three and cleared the IDs. |
| Rejected submission at the same three positions | All three errors reached the caller. Every previously accepted copy finished. |
| Rejected or incomplete first capture of a new segment | Both errors left the segment unusable. A fresh capture restored every byte. |
| Two segments, a gap in the loan and an unchanged repeat | Correct bytes. The repeat added zero copies and zero stream waits. |
| No spare allocation or a build without gfx906 | No shadow copy or wait. |

These are forced failures. They establish neither a failure rate on Radeon VII nor an explanation for any published task failure. The [historical Qwen4 results](report-qwen4-gfx906.md) are unchanged.

The [combined build check](qwen4-promote328.md#combined-build-and-rollback) confirms that the updated CLI object cannot resolve the capture call against the old cache object.

## Reproduce and reverse

Use the local [Strata source](../engines/strata/UPSTREAM) with its pinned revision available in Git. The [checker](../tools/qwen4_shadow325.py) builds a temporary tree through patch 0067, verifies the caller, checks byte-exact reversal and runs both native fixtures. The second command also compiles the full cache and CLI sources as Linux x86-64 objects against HIP headers with LLVM 23. It applies the diagnostics and [window writer](qwen4-windows322.md) patches temporarily for strict compilation.

```sh
python3 -B tools/qwen4_shadow325.py --strata "$strata"
python3 -B tools/qwen4_shadow325.py --strata "$strata" --inputs "$inputs" --clang "$clang"
```

For an isolated build through 0067, apply the patch to a separate tree and rebuild the engine and CLI together. Reverse it with the same patch and rebuild to restore the control.

```sh
patch_file="$PWD/tools/qwen4_shadow325.patch"
git -C "$tree" apply --check "$patch_file" && git -C "$tree" apply "$patch_file"
# After the trial
git -C "$tree" apply -R --check "$patch_file" && git -C "$tree" apply -R "$patch_file"
```

On hardware, first enable `STRATA_GFX906_SHADOW_CHECK=1` and confirm that the second prompt actually restored borrowed slots and matched the pack. Check a fresh process with `STRATA_GFX906_SHADOW_MIB=0` too. Keep diagnostics off for timing. Alternate the original, trial and original with identical placement and prompt history. Compare verified output, time to first token, generation speed, task time and joules per correct task separately for one session and concurrent requests. Stop after a runtime error and start a fresh process before further tests.
