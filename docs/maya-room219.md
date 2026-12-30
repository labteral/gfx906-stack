# What a smaller prompt ring buys

**Experiment 219 · DeepSeek V4.1 Flash 1214 Maya-XS.** Keep the original ring. Reclaiming most of it for experts reduces the modeled CPU and transfer cost by at most 2.94% in this replay. A smaller ring also changes the order of the prompt sums in the pinned HIP code. Even the mildest reduction tested changed some low bits in a synthetic example.

![Range of modeled cache savings and a separate numerical control using prompt batches](img/maya-room219.svg)

## A separate allocation at startup

The [earlier replay](maya-ring217.md) assumed the prompt buffers could be lent safely between prompts. Maya also supports allocating a smaller ring before placing the experts. Its `DS4_RING_MB` setting takes MiB, divides by the largest aligned expert size, then rounds the slot count down to a multiple of four with a minimum of four. The reported 52 slots at the original 7,649,280-byte stride occupy 379.34 MiB. No user or service setting has changed.

| Prompt slots | MiB input | Additional cache slots | Fewer CPU assignments | Savings in split model | Synthetic flow batches |
|---:|---:|---:|---:|---:|---:|
| 52 | Automatic in the two archived sessions | 0 | 0 | Reference | 12 |
| 44 | 321 | 8–9 | 916–2,863 | 0.189–0.618% | 15 |
| 36 | 263 | 16–18 | 1,740–5,364 | 0.373–1.115% | 18 |
| 28 | 205 | 24–27 | 2,426–7,608 | 0.523–1.615% | 23 |
| 20 | 146 | 32–36 | 3,003–9,796 | 0.647–2.066% | 32 |
| 12 | 88 | 40–45 | 3,503–11,892 | 0.745–2.515% | 52 |
| 4 | 30 | 48–54 | 3,867–13,929 | 0.835–2.939% | 156 |

The last column comes from a separate CPU fixture. The engine's four-part startup message reports 13 slots per batch at 52 slots. The streaming flow uses up to half a ring per batch, stopping at wraparound. It can process 26 streamed experts together.

### Why report a range?

The 40 trunk layers in the [original placement](maya-even161.md) have 847 physical slots, including 40 fixed experts and 40 swap spares, totaling 6,024,038,400 bytes. Starting Maya's profile queue with that exact budget and its [public seed](maya-static171.md) gives **849 slots** with 184,320 bytes left. That seed cannot reconstruct the archived layout at this budget.

The [capacity table](data/maya-room219.csv) has 2,228 layer and capacity combinations. It fixes the same 1,815 final routing windows, 6,255 mixed rows, starting expert proxy and Rank131 predictor as the [control](maya-policy.md). Each layer starts with its recent slots empty. The [calculation](../tools/maya_room219.py) assumes one device, the same profile queue across processes, full use of the freed bytes for experts and unchanged draft, reserve and scratch sizes. It excludes any change in prompt workspace, available VRAM or effective chunk length.

* With a fixed queue, the longer budget can accept everything before the first item the original planner skipped. At that point less than 7,649,280 bytes remained. The planner could have fitted at most one more light expert of 6,912,000 bytes. Only that last light slot can be lost when making room for a heavier one.
* Both final unused balances are below one light slot. If a light slot was lost, the old unused balance was below the difference between sizes. These bounds allow up to 54 extra slots in any layer. The search permits all assignments consistent with those constraints, including some the actual queue may never select.
* Dynamic programming computes separate extrema for planned bytes, CPU assignments and split cost. Different distributions can give each extreme. These conditional ranges are neither measured gains nor statistical confidence intervals. The split cost excludes prompt execution, contention, energy and subsequent route changes.

## Numerical control

The [CPU fixture](../tools/maya_room219.hpp) captures batch boundaries from the [pinned flow code](../tools/maya_ring213.py) with the [event guard](maya-events213.md). It exercises five stream schedules at each size. Each synthetic prompt has 52 tokens, six distinct picks per token and 312 streamed experts with one row each. There are no interleaved resident contributions. Each of 32 seeds supplies a permutation and four FP32 values per row. The same contributions enter every ring size.

The fixture runs the original vector combine body for one four-value group per token. Only thread zero has work in this geometry. The output agrees with an independent scalar FMA loop at each size. At 12 slots **574 of 6,656 values changed** against 52 slots. The maximum absolute change across all six alternatives was 2⁻²², about 0.00000024. The [counts](data/maya-room219-order.csv) describe this input alone. They do not measure error rates in answers, explain past failures or establish a task regression.

The pinned HIP implementation returns false from `lane_parity_on()`. Setting the parity environment variable alone cannot enable the separate fixed-point combine kernel there. Running the latter on the CPU gave identical results across all seven ring sizes for these bounded inputs. It also changed 3,060 values relative to the original 52-slot FP32 path. Neither arithmetic change has been deployed.

## Verification and rollback

```sh
python3 -B tools/maya_room219_test.py
python3 -B tools/maya_room219.py
# Local checkout containing the pinned Maya commit
python3 -B tools/maya_room219.py --maya "$maya"
python3 -B tools/maya_ring213.py --maya "$maya" --sanitize
# Optional original private trace and NumPy
python3 -B tools/maya_room219.py --trace "$trace" --csv | cmp - docs/data/maya-room219.csv
```

The synthetic comparison passed with the default host compiler and with AddressSanitizer and UndefinedBehaviorSanitizer. The original trace reproduced all 2,228 rows. No GPU, model or production server participated. Leave `DS4_RING_MB` unset for automatic sizing. If revisiting this in an isolated process, compare prefix scores and exact tool outputs before timing, record actual allocations, prompt time, TTFT, wall time and energy for A1 and B1 separately and restart with the original environment after each trial.
