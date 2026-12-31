# Can three CPU workers sleep and rejoin without losing work?

**Experiment 320 · 31 December 2026 · CPU fixture only.** A persistent Maya pool switched between 15 and 12 participants and kept identical outputs in 32 controlled comparisons. Three background threads actually slept on a condition variable. The trigger used synthetic timing. No model sessions, energy savings or throughput gains were measured.

## Why test this

The [fixed pool experiment](host-pressure318.md#319--actual-cpu-pool-size) started a new process for each count. This test keeps the same threads alive. Limiting how many threads can claim a job can still leave the others spinning. Putting them to sleep adds another risk. On waking, they might miss new work or try to claim a ticket for an old batch.

The [fixture generator](../tools/maya_park320.py) works in a temporary directory. It checks the pinned [Maya pool](https://github.com/mw00/project-maya/blob/51748ca0ee993e970e7dd15f06bbac624531e102/src/ds4/ds4_pool.hpp) and [observer 317](maya-workers317.md), restores the upstream files and edits only the extracted CPU fixture. The [gate](../tools/maya_park320.hpp) keeps the service thread and eleven workers active. The other three wait on a separate condition variable. On release they reread the generation before claiming work. Shutdown releases sleepers before joining them. The original ticket order, job calculation and completion barrier stay intact.

## Simulated policy

The thresholds below are hypotheses to test. No production path uses them.

* Require three consecutive full batches in which a background worker finishes last, loses at least 1 ms of wall time relative to its thread CPU time, and finishes at least 1 ms after the runner-up. A single participant, a tie or a late service thread gives no evidence. Different workers can finish last on different batches.
* Reduce the next four batches to 12 participants, then return to 15 for fresh evidence. Only the owner changes the limit between completed batches. The test deliberately waits for acknowledgement outside dispatch to check that the threads really parked.
* Expire the evidence and any remaining reduction **before** dispatch after a gap longer than 8 ms or a clock regression. Explicitly reset at workload boundaries. A long pause after a tool call must never carry an old decision into a new request.

This is the fixture's forced delay sequence for each down format. Here a batch is a CPU call in a single sequence.

| Calls | Participants | Reason |
|---|---:|---|
| 1–3 | 15 | Collect evidence |
| 4–5 | 12 | First reduction |
| 6–8 | 15 | A pause before call 6 cancels the last two reduced calls |
| 9–12 | 12 | Four fresh reduced calls |
| 13–15 | 15 | Return to full capacity |
| 16 | 12 | New evidence, then reset |

## Checks

| Check | Result on M1 Max |
|---|---|
| Every 10-bit delay sequence, uninterrupted and with a pause at each possible boundary | 11,264 histories matched the independent schedule, including 1,600 pauses with a reduction pending |
| Variable batch sizes on the pinned queue | 65,251 tickets over 256 batches, each executed once |
| Wakeup and shutdown | 21 bounded rendezvous, including shutdown with three sleepers |
| Linked Maya and ggml with generated resident IQ1_S and IQ2_XXS weights | 32 matching calls, 14 at reduced capacity, 245,760 output floats plus matching intermediate buffers and ticket counts |
| Worker participation | No parked worker claimed a ticket during the 14 reduced calls |
| Memory and concurrency | Separate synthetic AddressSanitizer plus UndefinedBehaviorSanitizer and ThreadSanitizer runs passed |

The [test](../tools/maya_park320.cpp) supplies the delay records and uses actual worker observations only to check dispatch. A late finisher can still be doing useful work. This test cannot determine the best count or show that the GPU waited for that worker.

```sh
python3 -B tools/maya_park320.py --maya "$maya"
python3 -B tools/maya_park320.py --maya "$maya" --native "$llama"
python3 -B tools/maya_park320.py --maya "$maya" --sanitize address,undefined --cxx "$clang"
python3 -B tools/maya_park320.py --maya "$maya" --sanitize thread --cxx "$clang"
```

Use the [pinned repositories](maya-pilot.md#prepare-offline). The sanitizer runs used LLVM 23.1.8 on synthetic operators. The native run linked the CPU kernels separately. The runner has no install step, server option or GPU launch. Removing the temporary directory leaves the original engine untouched.

## What would justify a live trial?

First measure [host pressure](host-pressure318.md), repeated worker delays and [exposed response waits](maya-sample150.md#long-fetch-and-response-intervals) together in comparable sessions. The two older Radeon VII sessions had no sampled final wait of 4 ms or longer. Prioritize fetch if the same pattern holds. Only consider a live gate if fewer workers help under contention and a full pool remains preferable when idle.

Use separate fresh processes for each control, candidate and final control. Run A1 and B1 separately. Match inputs, draft proposals, acceptances, answers, exact file bytes, tools and tests before attributing a change to verification time. Measure CPU seconds per generated token, GPU Wh, metered host energy, time to first token, decode and task time separately.

**State after tools and concurrent work.** Run long serial responses before mixed traffic. Check any change after tools or concurrency in a separate order test, including two unmodified controls. If their outputs differ, set aside the timing comparison and reproduce from clean state. Keep four-client totals, individual completion times and unequal-length requests separate from serial decode.

**Qwen 4.** The same isolation and pause tests apply. Its [Strata prefetch](https://github.com/Niko1221/Strata/blob/53f58154dc32c889d34be7ccd2a0985fc4fa97c7/engine/src/kernels/cpu/pool.cpp#L1759-L1771) can require every worker to participate in a phase. Skipping those workers could leave a barrier waiting forever. Keep the existing Strata pool and check [specific verifier waits](qwen4-wait316.md) before considering any scheduling change.
