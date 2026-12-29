# HIP events during prompt ingestion and model unload

**Experiments 213 and 214 · DeepSeek V4.1 Flash 1214 · 29 December 2026.** Two independent host patches for [the public Maya baseline](maya-pilot.md) address different parts of the model lifetime. Deploy neither by default. Both need an isolated Radeon VII process. The CPU simulations test the library calls and their ordering. They cannot establish driver behavior, model quality, latency, board energy or a speedup.

| Isolated trial | Evidence from the original code | With the patch, in simulation | Device images changed |
|---|---|---|---:|
| [213](../tools/maya-ring213.patch) · Prompt transfers | Pending fill and free events can be recorded again | 606 schedules, 180,586 items, zero pending overwrites | [0 of 33](data/maya-ring213-linux.csv) |
| [214](../tools/maya-lifetime214.patch) · Teardown | Three simulated devices leave 18 handles unmatched | Zero of these handles remain after a clean unload | [0 of 33](data/maya-lifetime214-linux.csv) |

These results do not attribute any historical task failure to HIP. The changes address how the engine uses HIP. The ROCm runtime and driver stay unchanged.

## Prefill ring

The prompt path streams expert weights through a ring of GPU slots. A copy stream records that a slot is filled. A compute stream records that the previous consumer is finished. [HIP 7.2.4 event management](https://rocm.docs.amd.com/projects/HIP/en/docs-7.2.4/reference/hip_runtime_api/modules/event_management.html) leaves a second recording of a still-pending event undefined. A stream wait constrains queued GPU work. The CPU submitting the next recording can advance before that dependency retires.

With four slots, for example, the staging copies for items 0 through 3 can finish while their consumer is still running. Reusing the staging buffers is then safe. Re-recording the consumer's event for item 4 can still race. Direct copies can also skip staging. A speculative batch that has no routed rows may omit the computation and its wait for the copy.

* The pilot tracks the prefix of completed copies already proven by staging queries. For a reused fill outside that prefix, it queries completion and defers the copy if necessary. The pump remains available while the host is waiting for routing information.
* Within a layer, the pilot checks the last previous free event in each wrapping batch just before recording new frees. Earlier frees in that batch share the same ordered stream. Previous layers are covered by the existing routing bounds wait. A busy result prompts an interruptible poll. Errors propagate through the original error path.
* Copy addresses, stream waits, event counts, batch boundaries and the order of sums stay fixed. Polling can consume CPU time. Include the whole prompt interval when measuring this cost.

The [fixture](../tools/maya_ring213.cpp) uses [extracted Maya code](../tools/maya_ring213.py) and simulates I/O and GPU progress. It tests five ring sizes in a regular matrix, seven source modes and 256 additional seeded schedules. It exercises empty speculative batches, staged and direct copies, mixed sources, reuse across layers, abrupt termination at two points and 13 injected failures. Several deliberately delayed schedules expose the original conflicts. These synthetic cases give no estimate of their frequency in an agent session.

## Model teardown

For each device, the engine creates a secondary stream and five events for the shared and attention paths, including when overlap is off. The pinned destructor omits the corresponding releases. The unit of exposure is one model implementation per device. A placement retry can replace an implementation inside a process. No per-token growth or measured amount of lost VRAM follows from this count.

The [cleanup pilot](../tools/maya-lifetime214.patch) retains only successful creation results. It checks both streams before releasing staging, then waits for the remaining producers to stop before releasing the five events and secondary stream on their owning device. The [simulation](../tools/maya_lifetime214.cpp) runs the [extracted sequences](../tools/maya_lifetime214.py) with a virtual clock. It covers 48 partial creation failures, pending queues, six failed destroys, failed device selection and five paths that must stop before release. It does not cover every stream or cache in the engine.

**Run 214 only in a disposable process.** If the initial device selection or stream query fails, or the shared five-second polling deadline expires, the pilot exits with status 3 before releasing potentially live memory. This uses Maya's unknown-state exit convention. A failed device reselection during cleanup skips that device. A failed destruction is logged once. Reject runs with either diagnostic. No production service should load this test binary.

## Reproduction and hardware checks

Use the [local source checkouts](maya-pilot.md) and [pinned cross-build inputs](maya-linux.md). The simulator and the cross-build are separate. Both simulators have also run with AddressSanitizer and UndefinedBehaviorSanitizer.

```sh
for test in ring213 lifetime214; do
  python3 -B "tools/maya_${test}.py" --maya "$maya" --sanitize || exit 1
  python3 -B tools/maya_linux.py "--$test" --maya "$maya" --llama "$llama" \
    --inputs "$inputs" --link-inputs "$libs" > "$test.csv" || exit 1
  cmp "$test.csv" "docs/data/maya-$test-linux.csv" || exit 1
  python3 -B tools/maya_prepare.py --trial "$test" --maya "$maya" --llama "$llama" --out "$out/$test" || exit 1
  python3 -B tools/maya_prepare.py --verify "$out/$test" || exit 1
done
```

Each test has separate control and candidate builds. Only the candidate defines `DS4_TEST_RING213=1` or `DS4_TEST_LIFETIME214=1` for AMD HIP. Restore the original executable for rollback. Runtime variables with those names do not switch arms.

1. For 213, use a chunked GGUF prompt that wraps the ring within a single layer. With `DS4_FLOW_STATS=1` the candidate adds at most one `ds4: ring213` line per process when total use exceeds capacity. Counts include unused speculative items. `fill_retry` counts deferrals and `free_busy` counts batches that had to poll. A line alone does not establish a wrap inside a layer. Confirm the layer and dependency order with a separate trace.
2. For 214, check repeated load, placement retry and unload in one disposable process. Track live handles and memory after each drain. Confirm that neither device selection nor destruction reports errors.
3. For each pilot compare fixed-prefix outputs and tool behavior, then run control, trial and return with the diagnostics off. Report single-session A1 and B1 separately. Include startup, first token, sustained generation, task time, energy per completed task and shutdown latency. Record any concurrent runs separately.
