# Keeping expert weights alive during an adaptive upload

**1 January 2027 · Strata through 0067 · CPU replay.** During decode the adaptive tier can move a frequently used expert from a file-backed source to VRAM. Its staging pool can recycle the source after three layer changes or 256 lookups. A batch that is still collecting addresses, or a copy engine that has yet to read one, can then receive a different expert. This path requires staged weights. The [all-resident IQ2_S benchmark](report-phase13-gfx906.md) cannot measure its impact.

The [optional patch](../tools/qwen4_promote328.patch) reserves incoming expert keys under the staging mutex before looking up any addresses. A round releases them at the existing commit after its copies finish. Polling defers publication only while the event is pending. An event error stops the engine through its existing device error handler. The CLI waits for a final pending round before reporting success. Ordinary reads check their existing per-buffer fence and the fallback stream wait when event creation or recording fails.

## What the replay measures

The [checker](../tools/qwen4_promote328.py) extracts the actual server and CLI planners, staging pool, submission and publication code. The [CPU fixture](../tools/qwen4_promote328.cpp) uses 40 layers with 256 experts per layer and short, distinguishable payloads. Pinned reads complete at the fence. Pageable reads copy immediately on submission. In deferred mode the planner gathers pointers first. The HIP path still submits individual copies.

| One adaptive round per path | Original wrong slots | Patched wrong slots | Original → patched host buffers |
|---|---:|---:|---:|
| 96 uploads, three layer changes and a new miss while pinned reads are pending | 1 | 0 | 96 → 97 |
| 96, 192 or 256 uploads, no additional miss | 0 | 0 | Unchanged |
| 257 uploads, pinned or deferred | 1 | 0 | 256 → 257 |
| 320 uploads, pinned or deferred | 64 | 0 | 256 → 320 |
| 320 stable mapped sources | 0 | 0 | 0 → 0 |

The 257 and 320 cases stress an explicit swap count. They do not describe the default workload. Immediate pageable copies retain the right bytes even if an address is reused after submission. The checker verifies each destination against its expected bytes, checks that the next round cannot start early and reuses the entire pool after commit. It repeats the same cases with Q4S support compiled in and out using ordinary unpacked expert blobs in both builds.

**Memory cost.** The reservation map takes 1,280 bytes for these 10,240 keys. The larger cost is the maximum number of simultaneously live host buffers. At 320 swaps the extra allocation in this replay is 64 times the engine's staging size per expert. The pool retains its high-water allocation after release. Mapped sources skip the map. The patch changes neither VRAM capacity nor the number of GPU slots.

**Fault tests.** Per pinned configuration, the server and CLI each test creation, recording, polling and blocking waits. The original code admitted a still-busy destination in six cases and treated two query errors as pending. The patch stopped all eight. In a separate ordinary-read test, the original overwrote four buffers after a failed query, failed wait or failed fallback drain. The trial stopped all four before reuse. Four successful cases passed, including both fallback drains.

## Reproduce and reverse

Use the [pinned repository](../engines/strata/UPSTREAM) and the [offline build inputs](qwen4-hip.md). The first command requires only local sources and a native C++17 compiler. The second runs the same fixture under AddressSanitizer and UndefinedBehaviorSanitizer. The third also compiles both complete Linux x86-64 HIP objects with the existing diagnostic fixes.

```sh
python3 -B tools/qwen4_promote328.py --strata "$strata"
CXX="$clang" PROMOTE328_SANITIZE=1 python3 -B tools/qwen4_promote328.py --strata "$strata"
python3 -B tools/qwen4_promote328.py --strata "$strata" --inputs "$inputs" --clang "$clang"
```

In an isolated tree through 0067, rebuild separately after each step. The checker verifies byte-exact reversal of all changed files.

```sh
delta="$PWD/tools/qwen4_promote328.patch"
git -C "$tree" apply --check "$delta" && git -C "$tree" apply "$delta"
# After the trial, restore the original sources.
git -C "$tree" apply -R --check "$delta" && git -C "$tree" apply -R "$delta"
```

No Radeon VII timings or new model results were collected. The replay does not establish a driver fault. It omits simultaneous host workers, peer GPUs, the separate asynchronous planner and RAM exchange rotation. The pipeline and final CLI call sites were checked in source and compilation only. For a device trial, first confirm that file staging and adaptive swaps are active. Compare exact expert bytes at completion, held-out outputs and peak pinned memory. Keep the existing swap count and memory budget. Run the [single-client comparison](serial327.md) for speed, first payload, task duration and energy separately from concurrent requests.
