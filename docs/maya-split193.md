# Overlap the last matrix transfer with expert computation

**Experiment 193 · DeepSeek V4.1 Flash 1214 on Radeon VII.** The [optional HIP patch](../tools/maya-split193.patch) keeps the rank131 planner, the six selected experts, their CPU or GPU assignment, destinations and the original arithmetic. The CPU simulations and Linux link check passed. The two streams have yet to run on a Radeon. Timing and quality remain open.

## Why restrict the test?

The [historical sensitivity calculation](maya-overlap192.md) gives four to six positions the most useful margin among well-sampled windows. A single position and other widths keep the original transfer. Positions belong to a single verification window in one session. The pilot makes no prediction about the next layer and adds no weight copies.

| Queue | First phase | Between the two events | After the second event |
|---|---|---|---|
| Main | Check the three reader flags. Copy gate, up and any staged down data. Publish plan addresses for successful reads. Record the first event. | Group the selected entries. Quantize input, compute gate/up and quantize the result. | Wait for down weights before the first down launch. Keep the CPU wait and combine in the original order. |
| Auxiliary | The nonblocking stream used for calibration is idle during ordinary decode. | Wait for the first event. Copy down from mapped RAM into the same selected slots. The last block signals the original host completion. Record the second event. | The host can reuse the transfer sources. The main stream owns subsequent consumption of the destinations. |

Both phases use the original 256-thread fetch entry point. The first retains the reader's error checks even for the delayed copies. A late read failure may leave partial data in a destination that was excluded from the plan. The second phase never writes a plan and never reads a failed slot. When an enqueue fails before the streams rejoin, a scope guard drains both queues. If stream and device synchronization both fail, the disposable pilot aborts before the buffers can be reused. Discard such a run.

The active path requires the two fixed planner classes in the run, cache123, rank131, one reader, one sequence, one discrete device, an ordinary trunk layer, a positive slot budget and separate streams. It accepts a single GPU with `--threads on`. The guard checks the actual window plan. A blanket restriction on the worker thread flag would make the normal setup ineligible, as [experiment 110](report-maya-gfx906.md) demonstrated. Graph capture, helpers, direct access, the expert store, an earlier pull timeout and the sequence rollover boundary are excluded. [The independent flag fix](maya-flags178.md) stays separate.

## Event lifetime and recovery (revision 211)

Use the revised patch for any future trial. The first implementation reused one pair of events across layers. A queued wait orders GPU work but does not tell the host that a preceding recording has finished. [HIP 7.2.4](https://rocm.docs.amd.com/projects/HIP/en/docs-7.2.4/reference/hip_runtime_api/modules/event_management.html) leaves a second recording during that interval undefined. This issue concerns the experimental patch. It does not explain earlier rank131 task failures.

The pilot allocates 40 pairs of timing-disabled events per device. Before reusing a pair, the host waits on that layer's previous down event. The down recording follows the wait for gate/up, so that single check covers both recordings. A first visit skips it. The state survives request boundaries. When measuring this build, include the host wait in task time and check for stalls.

The guard also checks the grouping and expert wrappers' error counters and return values. An interrupted submission invalidates the plan even after a successful drain. Discard the process and start a fresh control. Draining protects memory lifetime but cannot undo the slot reservations. A separate failing launch in the same process can invalidate the run because the error counters are shared.

## CPU and compiler checks

[Source extraction and audit](../tools/maya_split193.py) · [C++ fixture](../tools/maya_split193.cpp) · [Log rejection tests](../tools/maya_split193_test.py) · [Linux digests](data/maya-split193-linux.csv)

* The pinned fetch bodies passed 129 schedules per arm for each of the original direct and copy modes. The split path ran 253 schedules covering four, five and six positions, empty and full plans, mixed staging and mapped inputs, alternate destinations, early and late read failures, both block orders and grids of 1, 3 and 60 blocks.
* The fixture checked 446,916,224 bytes including guards at the phase boundaries, 578 deferred matrices and 97 injected failed slots. No plan changed during phase two. No simulated block published completion early. Synthetic dispatch, acknowledgement and error cleanup tests passed with optimization and under AddressSanitizer and UndefinedBehaviorSanitizer.
* The queue simulation exercised 162 active visits including 122 reuses, 20 ordinary visits, up to 40 outstanding pairs, four partial initialization failures and 22 injected submission failures. The tests reject a failed run even if its audit totals look valid.
* The revised [Linux build](maya-linux.md) linked 33 HIP images and 4,172 descriptors in 57,172,296 bytes. Only the fetch kernel changed in device code against the original control. Its machine code grew from 3,624 to 5,412 bytes and from 66 to 72 scalar registers. Both builds use 18 vector registers, 704 shared bytes, 392 argument bytes and zero reported spills. The host submits a second launch and two event dependencies.
* The fixture checks instruction order in the host source and simulates device blocks in phase order. It cannot verify HIP memory visibility, stream overlap, actual hardware contention or correctness of a generated answer.

```sh
python3 -B tools/maya_split193_test.py
python3 -B tools/maya_split193.py --maya "$maya" --sanitize
python3 -B tools/maya_linux.py --split193 --maya "$maya" --llama "$llama" \
  --inputs "$inputs" --link-inputs "$libs" > split193.csv
cmp split193.csv docs/data/maya-split193-linux.csv
python3 -B tools/maya_prepare.py --trial split193 --maya "$maya" --llama "$llama" --out "$out"
python3 -B tools/maya_prepare.py --verify "$out"
```

## Reversible hardware test

1. Follow the [isolated pilot](maya-pilot.md) on one GPU with the normal [pinned startup checks](maya-startup155.md). The common binary defines `DS4_TEST_SPLIT193=1` at HIP compile time. Use fresh processes and identical inputs, control → trial → control. Set the runtime variable `DS4_TEST_SPLIT193` to `0`, `1` and `0`. Keep `DS4_STREAM_TOKEN_AB=0`. First set `DS4_TEST_SPLIT193_AUDIT=1` in all three.
2. Check exact expert IDs, CPU assignment, activation bytes, landing destinations and all three matrices at fixed prefixes. Reject any missing evidence, drift, timeout, read error or failed synchronization. A split launch with zero mapped down matrices gives no evidence that the copy moved.
3. At normal teardown verify one audit footer per process with the commands below. `visits` counts window fetches. `eligible` counts matches including the disabled arm. `split` counts selected launches. In the trial, the last block of phase two writes a count and sequence into the existing two padding words before publishing completion. The CPU reader counts matched nonempty receipts in `copied` and their matrix total in `matrices`. The audit requires a positive total in the trial. A receipt proves neither simultaneous execution nor faster inference.
4. Use a separate timeline to verify overlap, compare the joint interval through CPU wait and combine, then repeat with the audit disabled. Keep A1 and B1 independent. Require their full task checks, sustained decode, first token, elapsed task time and energy per completed task. Cross-check against the unmodified executable because the disabled arm still carries extra branches. Set the runtime switch to zero to disable the split, or restore the original build to remove the patch.

```sh
python3 -B tools/maya_split193.py --log "$control" --control
python3 -B tools/maya_split193.py --log "$trial"
python3 -B tools/maya_split193.py --log "$return" --control
```
