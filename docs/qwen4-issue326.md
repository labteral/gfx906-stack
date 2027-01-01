# Qwen4 prompt uploads and reuse of expert slots

**1 January 2027 · Strata through 0067 · Offline check 326.** When a transfer fails, the previous bytes can still be in the slot. A consumer waiting for a missing event may also stall. The [optional patch](../tools/qwen4_issue326.patch) checks the API return codes for the staged expert ring in ordinary and layer-major prefill. The default engine and its published speed figures are unchanged.

The issuer passes its first error to the consumer, including waits for sparse events. The issuer joins before the captured bookkeeping is destroyed. When routing skips a slot, release waits for the issuer to finish accessing its metadata. With several streams, a release also orders the last recorded upload before the next writer. A dropped entry with no upload needs no copy event. The host stager stops reusing unfenced bytes and reports late failures even after the last requested job. An error retires this ring, attempts to drain copy and compute work and requires a fresh engine.

## What the replay checks

The [checker](../tools/qwen4_issue326.py) extracts the pinned issuer, stager, waits, skipped-slot release and join code. The [fixture](../tools/qwen4_issue326.cpp) uses native threads, a two-buffer host ring, four device slots and thirteen entries. It simulates driver calls and checks ordering with event generations. The normal three-stream sequence revisits a slot on a different stream.

| Submission path | Stale reads reproduced in control | Errors rejected in trial | Clean trial walks |
|---|---:|---:|---:|
| Inline | 6 | 27 | 4 |
| Issuer thread | 6 | 29 | 4 |
| One copy event every three entries | 6 | 27 | 4 |
| Routed issuer, queue depth one | 6 | 31 | 4 |

Control injections reject the first, first reused and last uploads for both direct and staged sources. The trial adds return codes for waits, events, queries and buffer ownership. Each mode also checks a late host fence failure and a failed drain separately. Routed mode drops an entire layer without waiting for a missing event. LLVM 23 ran eight repetitions per mode with ThreadSanitizer and again with AddressSanitizer and UndefinedBehaviorSanitizer, including C++20 atomic waits. The Linux x86-64 HIP prefill object compiled with the existing diagnostic fixes. The checker reverses its edits and compares bytes with the original.

The [combined build check](qwen4-promote328.md#combined-build-and-rollback) also compiles this issuer alongside the two cache fixes with Q4S enabled and disabled.

## Reproduce and reverse

Use the local [pinned source](../engines/strata/UPSTREAM) and the cached build inputs from the [offline build](qwen4-hip.md). The first command only needs a native C++17 compiler and the local Git mirror.

```sh
python3 -B tools/qwen4_issue326.py --strata "$strata"
python3 -B tools/qwen4_issue326.py --strata "$strata" --inputs "$inputs" --clang "$clang"
for sanitize in thread address,undefined; do
  CXX="$clang" ISSUE326_ROUNDS=8 ISSUE326_ATOMIC_WAIT=1 ISSUE326_SANITIZE="$sanitize" \
    python3 -B tools/qwen4_issue326.py --strata "$strata" || exit 1
done
```

In an isolated tree through patch 0067, apply and rebuild the engine. Reverse and rebuild to restore the control.

```sh
delta="$PWD/tools/qwen4_issue326.patch"
git -C "$tree" apply --check "$delta" && git -C "$tree" apply "$delta"
# After the trial
git -C "$tree" apply -R --check "$delta" && git -C "$tree" apply -R "$delta"
```

The replay cannot establish the timing of asynchronous DMA on a real device or explain historical answer changes. The device test should cover repeated prompts with real ring reuse, identical outputs and tool results, first-token delay, total task time, decode speed and measured energy per successful task. Compare one client separately from concurrent prompts. Stop on driver failure and discard the process before trying another configuration.
