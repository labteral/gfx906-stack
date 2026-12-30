# Can draft routes improve DeepSeek expert placement?

**31 December 2026 · Offline experiment 306 · Maya-XS.** Keep the existing voting policy for the first hardware test. Adding the drafter's routes saved 97 of 173,351 planned transfers in the final interval. The modeled time to serve missing experts fell **0.072%** overall and rose in the middle third. The change is confined to the replay and CPU test.

![Change in modeled time per window and CPU and transfer assignments across five blocks](img/maya-draft306.svg)

[Aggregate counts](data/maya-draft306.csv) · [Paired CPU times](data/maya-draft306-cpu.csv) · [Replay](../tools/maya_draft306.py) · [Native scorer](../tools/maya_draft306.hpp)

## Which information arrives in time?

A draft cycle can precede a main-model window. The draft has three layers with 128 experts each. The replay records the presence of each expert in a separate 128-bit field per layer. One complete five-position cycle produces a 48-byte mask. A missing cycle, multiple cycles or another width falls back to the main-model score. A record out of sequence fails validation.

For every pair of eligible windows, compute `D = floor(2048 × shared bits / sum of both mask sizes)`. A mask's size here is its number of set bits. The [existing voting rule](maya-policy.md#decisions-and-budget) computes a rolling similarity `S` from the main model at every fourth layer. The two trials use `floor((3S + D) / 4)` differently.

- **Early** adds the signal at layer zero. Its influence then decays. In development interval two, planned bytes grew by 258.42 MB. This variant stopped there.
- **Mix** adds the signal each time a shortlist is selected. The next layer still receives the original main-model similarity. This reduced planned bytes, CPU picks and modeled time in both development intervals.

Only earlier windows with three completed successors can vote. Each interval starts with an empty history. A draft immediately before its first main-model window supplies that window's key. The 1,024-window ring, 32 neighbors, 767 dynamic expert slots, placement rules, layer budgets and six expert selections per position stay fixed. Different CPU and GPU assignments could change later floating-point results in a real session.

## What changed in one recorded sequence?

The comparison is against **voting** at the original capacities. The separate [rank131 control](maya-policy.md#reserved-half) planned 175,811 transfers. The following totals include both prompt and verification work. The final interval has appeared in earlier studies.

| Interval | Windows with a key | Change in pulls | Change in CPU picks | Modeled saving per window |
|---|---:|---:|---:|---:|
| Development 1 | 502 / 605 | −119 | −200 | 96.74 µs |
| Development 2 | 578 / 605 | −30 | −177 | 86.25 µs |
| Final, first third | 589 / 605 | −46 | −304 | 141.51 µs |
| Final, middle third | 572 / 605 | −14 | +79 | −37.79 µs |
| Final, last third | 537 / 605 | −37 | −80 | 49.17 µs |
| **Final, all** | **1,698 / 1,815** | **−97** | **−305** | **50.96 µs** |

The final interval saved 741.24 MB of planned PCIe traffic. At widths 1–6, it saved 104 pulls and 307 CPU assignments. At widths 7–16, it added seven pulls and two CPU assignments even though none of those 42 windows supplied a key. They inherited different cache contents. Width counts positions in one sequence. The archive has no concurrent clients or A1/B1 labels.

The [cost model](maya-balance229.md#what-changes-in-the-replay) sums the longer of CPU and transfer time plus the GPU tail at each visit. It gives 128,788,926 µs for voting and 128,696,428 µs for mix. **50.96 µs per window** is the extra critical-path time that would use up the modeled saving. These figures exclude predicting, collecting draft data and synchronizing the devices.

## Measured CPU cost

On an Apple M1 Max, Apple Clang 15 with `-O3`, the scorer took 92.48 µs per window for voting and 99.36 µs for mix. The paired median increase was **6.85 µs**, with mix slower in all 12 pairs. The scorer grew by 52,224 bytes. One untimed pair preceded the 12 alternating pairs. Each pass allocates fresh state, reads precomputed masks and writes the scores.

These local timings cannot establish the cost on the Xeon or how much the GPU would wait for it. The model and CPU measurements use different machines. No Radeon VII timing, quality, first-token latency, task time, energy or token rate was obtained here.

## Reproduce

The [native fixture](../tools/maya_draft306_cpu.py) builds two temporary libraries. Each matched 27,878,400 integer scores on the historical sequence. Generated inputs check 15,974,400 more scores per implementation, including wraparound. Standard checks use only the public aggregates and small generated examples. The native replay also uses NumPy and a C++17 compiler.

```sh
python3 -B tools/maya_draft306.py
python3 -B tools/maya_draft306.py --synthetic
# Optional with the original capture
python3 -B tools/maya_draft306.py --trace "$trace" | cmp - docs/data/maya-draft306.csv
python3 -B tools/maya_draft306.py --trace "$trace" --timing
```

The replay emits aggregate counts only. Wall and thread times vary on rerun. No engine setting, model, driver or release binary changes. A later hardware test would first need to confirm that the service thread already sees the three draft routes before the first trunk decision. Retain the control if that requires another blocking readback. Compare exact outputs and tools before measuring A1 and B1 separately.
