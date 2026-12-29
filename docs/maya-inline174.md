# Publish mapped expert readiness from the service thread

**Experiment 174 · DeepSeek V4.1 Flash 1214 Maya-XS · Offline.** When every selected expert already has a stable, pinned RAM copy, the GPU can read each matrix from its published address. The usual reader marks the three matrices ready and then polls for completion. In the fixed planner the stream timing estimate has already stopped updating.

The [optional host patch](../tools/maya-inline174.patch) lets the service thread set the same flags immediately after publishing the addresses. That avoids scheduling a reader batch and frees the reader from polling while the GPU pulls the data. The GPU still checks each ready flag, copies the same bytes and signals completion. The [earlier GPU experiment 116](report-maya-gfx906.md#expert-scheduling-and-hip-fetch-trials) changed the consumer of the flags. Test the two changes separately.

## How many reader jobs could this affect?

[Rank131 replay](data/maya-ready169.csv) on the same held windows as [the CPU queue](maya-queue169.md). The last two columns in the CSV count nonempty transfer batches and planned pulls. Their values do not reveal which pages were pinned.

| Positions per window | Layer and window pairs | Nonempty transfers | Reader jobs | Matrix ready flags |
|---|---:|---:|---:|---:|
| 1 | 5,240 | 4,285 | 4,567 | 13,701 |
| 2–6 | 65,680 | 64,331 | 156,822 | 470,466 |
| 7–16 | 1,680 | 1,680 | 14,422 | 43,266 |
| All | 72,600 | 70,296 | 175,811 | 527,433 |

The 70,296 batches are an upper bound on the number of handoffs that could be avoided under these assumptions. Every one of the 527,433 flags still needs to be written. The archive includes prompt and decode and uses the [original fixed-slot assumption](maya-static171.md). No number in the table is a measured stall, CPU time, power saving or speedup.

## Safety and fallback

* The new path requires the fixed XS plan, the rank table, one CPU partition, a single non-integrated GPU copying to VRAM, one sequence, one stream reader and token A/B disabled. It requires the class to be warm, with retiming exhausted and no split experiment active. The calibration path keeps the reader.
* Check **all** streamed slots before setting the first flag. Every selected expert must be pinned in place, with three matching matrix addresses. A staged expert, a store, an invalid slot or a timing fallback leaves the whole batch to the original reader.
* The service thread retains the original sequence publication and inserts a release fence before publishing readiness. It checks completion at the next join, before publishing another request, and drains a final pending direct pull on shutdown. The existing 200 ms poll limit still applies from the start of the check. A timeout disables further direct publication and invalidates the timing comparison. The check starts later in the direct arm, so this is not a comparable transfer timer. No elapsed time from a direct join enters the calibration.
* A late completion can move a wait onto the service thread. The checker counts those cases. A lower reader CPU load alone would be insufficient reason to adopt this schedule.

## Offline checks

The [runner](../tools/maya_inline174.py) extracts the two versions of the host routines and the upstream pull layout from the [pinned sources](maya-pilot.md). Its [C++ test](../tools/maya_inline174.cpp) holds reader work until explicitly scheduled and simulates device completion only after all published slots are ready.

In one sweep of all 65,535 nonempty masks, the original scheduled 65,535 reader batches and 524,288 reader jobs. The enabled arm scheduled zero for those synthetic fully mapped inputs. All 1,572,864 readiness writes produced the same final records, including the sparse slots, across repeated use of the 64-entry ring. The test also covers 27 fallback cases, delayed completion, timeout, the next request and the final drain. Optimized and ASan/UBSan builds passed. These checks do not model hardware coherence or relative thread timing.

```sh
python3 -B tools/maya_ready169.py
python3 -B tools/maya_inline174_test.py
python3 -B tools/maya_inline174.py --maya "$maya"
python3 -B tools/maya_inline174.py --maya "$maya" --cxx "$clang" --sanitize
```

The [Linux link check](maya-linux.md) preserved all 33 GPU images across the [two executables](data/maya-inline174-linux.csv). The candidate is 2,096 bytes larger. The host checks both runtime switches and the audit message.

```sh
python3 -B tools/maya_linux.py --maya "$maya" --llama "$llama" \
  --inputs "$inputs" --link-inputs "$link" --clang "$clang" --inline174 > inline174.csv
cmp inline174.csv docs/data/maya-inline174-linux.csv
```

## Reversible single-session test

1. Prepare `--trial inline174` with the [pilot](maya-pilot.md). Keep [both planning inputs](maya-static171.md) fixed. Use one fresh process per arm, `DS4_TEST_INLINE174=0`, `1`, `0`. Keep `DS4_STREAM_TOKEN_AB=0` explicit.
2. First run diagnostics in all arms with `DS4_TEST_INLINE174_AUDIT=1`. Verify all landing comparisons and startup markers. The first joined batch and every 256th one report cumulative totals. A shorter tail can be absent. The checker requires coverage through at least batch 256. Investigate every late join. Stop on transfer timeouts, copy failures or differences.
3. For timing, return `DS4_TEST_INLINE174_AUDIT` to `0` and run the three arms again. Check identical work on fixed prefixes and full quality independently for A1 and B1. Track service and reader CPU time, GPU Wh and total system joules per output token alongside [matched decode](maya-requests164.md), TTFT and task time. A GPU sensor alone misses host savings. Keep concurrent tests separate.
4. Unset both trial flags and restore the original build and environment to roll back.

```sh
python3 -B tools/maya_startup155.py --fixed "$fixed" --compare "$before" "$trial" "$after"
python3 -B tools/maya_inline174.py --log "$before" --active 0
python3 -B tools/maya_inline174.py --log "$trial" --active 1
python3 -B tools/maya_inline174.py --log "$after" --active 0
```
