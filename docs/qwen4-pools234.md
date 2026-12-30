# Who owns Qwen 4's temporary GPU memory?

**30 December 2026 · Strata through 0067 · Offline correctness test.** The verifier can hand two independent streams the same address for unfinished sums and counters. A second device can also receive memory allocated on the first. The [optional patch](../tools/qwen4-pools234.patch) gives each device and stream its own space. We reproduced the address choices in CPU tests. We have no evidence that these sequences occurred during a published benchmark or explain any model quality failure.

## Three ways to share an address accidentally

| Sequence in the host recorder | Public 0067 | Trial |
|---|---|---|
| Request the narrow default stream, then stream A | Both receive slot 0. The null handle still looks free | Two slots, stable on repeat calls |
| Start a wide hyper-connection read on A and a wide router on B | Both receive the same partial sums | Different slots. A router and read on the same stream still share one slot |
| Initialize card 0, then card 1, then request card 1 scratch | Both paths return a pointer owned by card 0 | Both return local storage for card 1 |
| Allocation succeeds but the narrow clear fails | The process loses its reference to 82,432 bytes | The unpublished allocation is freed. Failed cleanup is reported |

Address reuse within an ordered stream is expected. Separate streams can overlap. An address match alone does not prove that simultaneous device writes or an incorrect token occurred. A one-card run with one explicit stream does not exercise the cross-card case.

The [HIP stream APIs](https://rocm.docs.amd.com/projects/HIP/en/docs-7.2.4/reference/hip_runtime_api/modules/stream_management.html) supply the stream's device and ID. An explicit stream may belong to a different device from the [host thread's current selection](https://rocm.docs.amd.com/projects/HIP/en/docs-7.2.4/reference/hip_runtime_api/modules/device_management.html). A recycled handle with a new ID gets a separate slot. See [the pinned runtime implementation](https://github.com/ROCm/clr/blob/rocm-7.2.4/hipamd/src/hip_stream.cpp). The Linux runtime used for the offline symbol check exports `hipStreamGetDevice` and `hipStreamGetId`. This variant needs those APIs at build and run time.

## Costs and limits

Initialization on each device reserves the storage before graph capture. The narrow pool clears counters on a temporary nonblocking stream and waits for that clear before publication. Per-device locks protect setup and assignment. Lookup makes two host runtime queries. There is no new GPU launch on a successful lookup. Capture cost, uncaptured dispatch cost and available expert cache space need checking.

| Pool per initialized device | Bytes per slot | Slots | Bytes reserved |
|---|---:|---:|---:|
| Narrow, 1–4 positions | 20,608 | 4 | 82,432 |
| Wide, build limit 12 | 196,608 | 4 | 786,432 |
| Wide, build limit 64 | 1,048,576 | 4 | 4,194,304 |

The wide rows are alternative builds. A 64-position build reserves **3 MiB more** than the old single wide buffer on one device. These are positions within a window. Four scratch slots do not imply four clients or any specific request throughput.

Slots stay live for the process because captured graphs can keep their pointers. No eviction or reuse by a later stream ID is allowed. A fifth ID in either pool, an unavailable identity, a device ordinal outside 0–63, or missing initialization declines that path before launch. The existing caller decides the fallback. The trial also enforces the compiled window capacity on both wide entry points. Keep graph replay on its owning stream. The patch cannot isolate a single captured graph replayed simultaneously on unrelated streams, or storage after a device reset.

## Reproduce

Use the [pinned Strata checkout and HIP compiler inputs](qwen4-hip.md#reproduce-locally). The [runner](../tools/qwen4_pools234.py) exports a fresh source slice, applies and reverses the overlay, and verifies byte identity. The [CPU test](../tools/qwen4_pools234.cpp) executes the host dispatchers with recorded launches and synthetic HIP identities. It exercises the original faults, failed setup and cleanup, a reused handle, default and per-thread streams, explicit streams on a different current device, and capacity exhaustion.

```sh
python3 -B tools/qwen4_pools234.py --strata "$strata"
python3 -B tools/qwen4_pools234.py --strata "$strata" --sanitize
python3 -B tools/qwen4_pools234.py --strata "$strata" --thread-sanitize
python3 -B tools/qwen4_pools234.py --strata "$strata" --inputs "$inputs" --clang "$clangxx"
```

At each of the 12 and 64 position limits the trial checked 1,536 dispatch decisions, 12,800 repeated lookups across 16 host threads, nine setup failure cases and four identity failures. Both full HIP objects matched the original byte for byte with the switch omitted. The enabled build retained identical device images.

| gfx906 image | Kernels | Image bytes | SHA-256 for both builds |
|---|---:|---:|---|
| Narrow | 33 | 237,392 | `0e8388697ead673fae79702fa6cf4bbc7291e30d4242bfdf5ec5944a5be03f7d` |
| Wide | 19 | 118,344 | `6f6dfd9d919f4733d8d318800722c7fda95ec0d0fff1f6158cb4af74e5a54147` |

## Device qualification and rollback

After migration, apply the patch in a separate tree after 0067. Define `STRATA_TEST_POOLS234=1` in the HIP flags for both `gfx906_narrow.cu` and `gfx906_wide.cu`. Check the linked HIP library, then verify eligible launches, addresses, zero counters at window boundaries, exact routes, window hashes, task answers and tool calls. Compare the same single session first. Check simultaneous streams and multiple devices separately where available. Record first-token time, task time, decode rate, expert placement and GPU joules per correct task. Use fresh processes in control, trial, control order. Rebuild without the define or return to the original executable to roll back. No shipping defaults have changed.
