# Small CPU calls with one resident expert

**Offline experiment 313 · DeepSeek V4.1 Flash 1214 Maya-XS · 31 December 2026.** On calls with a single input to one RAM expert, the [optional schedule](../tools/maya-bands313.patch) cuts the number of jobs from **117 to 101**. The two schedules produced identical output bits for 307,200 floats in the linked CPU test. Keep it off. Only **1.54% of CPU expert groups** in the final replay interval match that shape and the model predicts a regression when worker speeds differ. There is no new measurement of generation speed, task quality, energy or latency.

![Modeled completion times of two projections with equal and mixed worker speeds](img/maya-bands313.svg)

[Model by worker profile](data/maya-bands313.csv) · [Coverage by interval and width](data/maya-bands313-coverage.csv) · [Linux link](data/maya-bands313-linux.csv) · [CPU test](../tools/maya_bands313.cpp) · [Pilot](maya-pilot.md)

## Why change the last jobs?

When 15 workers share 36 equal jobs, six workers get a third job. The other nine can run out of work while the six finish. The trial starts with longer jobs, then hands out smaller ones to limit that delay. Workers still claim the next available job from the same queue. Each matrix row retains its original dot product and output slot.

| Schedule | Gate and up, 2,304 rows | Down, 5,120 rows | Jobs including one hidden conversion |
|---|---|---|---:|
| Stock | 36 × 64 | 80 × 64 | 117 |
| Maya wave option | 44 × 52 + 16 | 640 × 8 | 686 |
| Bands | 15 × 96 + 27 × 32 | 30 × 112 + 27 × 64 + 32 | 101 |

The wave option minimizes the number of worker rounds times the nominal job width, with larger widths winning ties. At zero cost per assignment and equal worker speeds it wins both projections. Its down projection needs 43 rounds. Adding one row of work per assignment raises the modeled time from 344 to 387 row units. Bands takes 356 in this scenario. The earlier [A1 run 109](report-maya-gfx906.md) used the wave option on a different baseline and missed the final answer on turn three. That run does not qualify as a speed result or establish why the answer was missing.

The [model](../tools/maya_bands313_model.py) treats each projection separately. A job costs its row count times the worker's time per row plus a fixed delay of 0, 1 or 4 row units. The first free worker takes the next job, breaking ties by worker index. Each row in the table averages 15 rotations of worker indices. Equal workers each take one unit per row. The other profiles have one worker taking 1.5 units, one starting 64 units late, or a mix of seven taking 0.9 units, seven taking 1.1 and one taking 1.0. In that last case, Bands can take **9.58% longer** than stock on down. Cache behavior, contention, the hidden conversion, wakeups and overlap with the GPU are outside this model. Gate and down row costs differ. Do not add these times or convert the percentages to tok/s.

## How often could it run?

The [public counts](maya-fan270.md) cover one historical routing sequence with prompt and verification work. Width counts positions in one window. Each active call is a layer visit with at least one expert assigned to the CPU. An expert group can serve several positions. Only `fan-1` has one expert and one position.

| Width in the final interval | Active calls | Matching calls | Share of calls | Share of expert groups |
|---|---:|---:|---:|---:|
| 1 | 5,039 | 2,051 | 40.70% | 20.67% |
| 2–6 | 65,465 | 3,803 | 5.81% | 1.03% |
| All | 70,504 | 5,854 | 8.30% | 1.54% |

The 5,854 matches include 4,649 IQ1_S and 1,205 IQ2_XXS down projections. They give a ceiling of 93,664 fewer assignments for the captured calls if all runtime checks pass. The counts cannot establish RAM residency, actual worker utilization, concurrency or separate A1 and B1 performance. [Pairing output bands](maya-pair179.md) addresses a different case with seven or more experts.

The patch requires one session, one device and one pool of 15 workers including the caller. It covers the 40 trunk layers of the 5,120 × 2,304 model with three draft layers. Gate and up must use IQ1_S. The expert must be in the RAM copy table, with no store, external source or explicit order. The CPU flow must use 64-row defaults, no input tickets, no parallel quantization and no explicit `DS4_LANE_WAVE` or `DS4_LANE_JOBS`, including the `MAYA_` names. Weight storage stays fixed. On the native path that uses a temporary gate and up vector, the largest one-input job requests 192 floats per worker instead of 128, an additional 256 logical bytes. Allocator capacity can differ.

## Verification and rollback

On an Apple M1 Max, 80 synthetic cases checked row counts, intermediate buffers, output guards, fallback paths and job counts. The synthetic down fixture samples by absolute row so its output is independent of the job boundary. AddressSanitizer with UndefinedBehaviorSanitizer and a separate ThreadSanitizer run passed. The second test linked the original Maya and ggml operators with generated weights. All 56 cases agreed on the input scratch, intermediate values and final output bytes. Twenty selected the new path and saved 320 jobs. These are correctness checks with 15 workers on a smaller host. The Linux x86-64 build linked against ROCm 7.2.4 with 33 unchanged gfx906 device images and 4,172 descriptors. The Linux executable has not been run on the target.

Use [pinned sources](maya-pilot.md#prepare-offline) and the [Linux link inputs](maya-linux.md). The first three commands use only this repository.

```sh
set -e
python3 -B tools/maya_bands313_test.py
python3 -B tools/maya_bands313_model.py | cmp - docs/data/maya-bands313.csv
python3 -B tools/maya_bands313_model.py --coverage | cmp - docs/data/maya-bands313-coverage.csv
python3 -B tools/maya_bands313.py --maya "$maya"
python3 -B tools/maya_bands313.py --maya "$maya" --native "$llama"
python3 -B tools/maya_linux.py --bands313 --maya "$maya" --llama "$llama" --inputs "$inputs" --link-inputs "$link_inputs"
python3 -B tools/maya_prepare.py --trial bands313 --maya "$maya" --llama "$llama" --out "$out"
python3 -B tools/maya_prepare.py --verify "$out"
```

Only pursue timing if [exposed wait](maya-sample150.md) is material on these calls. In two separate diagnostic processes set `DS4_CPU_FLOW_CHECK=1` and `DS4_TEST_BANDS313_AUDIT=1`. Use the same binary and fixed input with `DS4_TEST_BANDS313=0` and `1`. Require zero differences. The [audit](../tools/maya_bands313.py) checks the selected schedule and the count through the last reported multiple of 256. It rejects missing or repeated markers and requires at least 256 qualifying calls per process.

```sh
python3 -B tools/maya_bands313.py --audit "$control_log" --enabled 0
python3 -B tools/maya_bands313.py --audit "$trial_log" --enabled 1
```

For timing, unset `DS4_CPU_FLOW_CHECK` entirely and disable auditing. Use fresh processes in control, trial, control order. Check fixed prefixes first. Then run one full A1 session with four answers and verified tools and a separate B1 with five turns, exact files and tests. Record first and median TTFT, wall time, single-session decode, GPU Wh and total system joules per output token. Keep concurrent measurements separate. To roll back, start a fresh process with the trial switch unset or `0`, or restore the original build.
