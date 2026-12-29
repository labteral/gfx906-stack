# Let pinned expert copies start before the reader finishes

**Experiment 177 · DeepSeek V4.1 Flash 1214 Maya-XS · Offline, 29 December 2026.** The [HIP patch](../tools/maya-ack177.patch) keeps the original host reader. Each fully mapped expert skips three matrix handshakes during the copy. One thread per mapped slot in block zero checks the final reader flag before that block can contribute to completion. The speed and energy impact on Radeon VII are unknown.

## What the two sides can see

1. The host writes the source, three matrix addresses, destination and empty error flag into a ring slot before publishing its sequence. For pinned matrices these are addresses of the weights themselves. For staged reads the bytes can still be in flight.
2. All blocks wait for this sequence. In mode 2 only a live slot with three nonzero addresses takes the early path. The other slots still wait for each matrix and propagate read errors through the original device flags. A mixed batch can take both paths.
3. The reader writes ready flags in matrix order, including on failure. Block zero waits for the last flag of **every** mapped slot and checks the error after a system fence. Its final barrier precedes the existing grid completion counter. A delayed reader can therefore delay completion even when all copies finished. Shutdown drains an outstanding reader job after joining the service thread.

This addresses a possible lifetime problem with removing all three waits. The [older 116 trial](report-maya-gfx906.md) passed one A1 session at 20.511 tok/s on planner 105, with 19.28 on turn three. That observation cannot establish an effect for 177. [Experiment 174](maya-inline174.md) changes the producer instead. Keep both out of this comparison, along with [wider loads](maya-fetch-hip.md).

## Offline checks

The original flags remain in use for staged slots. [Experiment 178](maya-flags178.md) reproduces a separate pre-wrap collision in those flags. Keep the two overlays independent.

The [CPU fixture](../tools/maya_ack177.cpp) executes the original and modified kernel bodies with one coroutine per thread. Polls and block barriers yield to a deterministic scheduler. It varies block order, reader delays, six token slots or sixteen window slots, sparse masks, incomplete addresses, failed staged reads, different destinations and matrix tails. Block counts are 1, 3 and 60. The check compares both destination buffers including padding, both token plans, all 128 window entries, final flags and barrier counts against independent expectations.

| Same 129 synthetic schedules per mode | Block barriers | Slots observed copying before reader publication | Early completions |
|---|---:|---:|---:|
| Original copy and runtime control, each | 4,176 | 0 | 0 |
| Enabled copy | 2,496 | 193 | 0 |

Each mode checked 127,426,560 destination bytes including sentinels, with 29 failed staged slots. The direct-read mode also matched the original. Optimized and ASan/UBSan runs passed. Counts only describe this fixture. It models neither GPU memory ordering nor the hardware distribution of mapped slots.

The [Linux link check](maya-linux.md) found [33 device images and 4,172 descriptors](data/maya-ack177-linux.csv) in both executables. Thirty-two images and the other four functions in the affected image match exactly. The fetch kernel grew from 3,624 to 4,528 bytes and from 66 to 70 scalar registers. Both use 18 vector registers, 704 bytes of shared memory, 392 bytes of kernel arguments and zero reported spills. The larger body can cost time even when the branch is disabled.

```sh
python3 -B tools/maya_ack177_test.py
python3 -B tools/maya_ack177.py --maya "$maya"
python3 -B tools/maya_ack177.py --maya "$maya" --cxx "$clang" --sanitize
python3 -B tools/maya_linux.py --maya "$maya" --llama "$llama" \
  --inputs "$inputs" --link-inputs "$link" --clang "$clang" --ack177 > ack177.csv
cmp ack177.csv docs/data/maya-ack177-linux.csv
```

## Reversible single-session test

Prepare [one pilot](maya-pilot.md) with `--trial ack177`. The HIP build flag is `-DDS4_TEST_ACK177=1`. Use a single Radeon VII with the fixed planner, [frozen inputs](maya-static171.md), cache 123, rank 131, one reader, `DS4_STREAM_TOKEN_AB=0` and one sequence. Keep graphs, expert store and integrated direct access off. Selection also requires the normal asynchronous plan, a supported trunk layer and no previous completion timeout. Calibration stays on the original path.

1. For diagnostics set `DS4_TEST_ACK177_AUDIT=1` in all three fresh processes. Set `DS4_TEST_ACK177` to `0`, `1`, `0` respectively. The audit counts mode selections at launch 1 and every 256 launches. The last partial interval can be absent. A selection does not prove a specific slot was pinned. Verify landing bytes on fixed prefixes and reject timeouts, missing coverage, any copy error or changed results.
2. Disable the audit for timing. Compare the runtime control to the unmodified build as well. Check matched requests, TTFT, wall time, GPU Wh and total system joules per output token. Verify tools and all turns of A1 and B1 separately. Keep concurrency results separate.
3. Unset both trial switches and restore the unmodified executable and environment to roll back.

```sh
python3 -B tools/maya_startup155.py --fixed "$fixed" --compare "$before" "$trial" "$after"
python3 -B tools/maya_ack177.py --control --log "$before"
python3 -B tools/maya_ack177.py --log "$trial"
python3 -B tools/maya_ack177.py --control --log "$after"
```
