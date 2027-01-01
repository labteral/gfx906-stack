# gfx906-stack

[![check](https://github.com/labteral/gfx906-stack/actions/workflows/check.yml/badge.svg)](https://github.com/labteral/gfx906-stack/actions/workflows/check.yml)

Make AMD **gfx906** GPUs (Radeon VII, Radeon Pro VII, Instinct MI50/MI60) first-class cards for local LLM inference: a working ROCm stack for an architecture AMD no longer supports, measured kernel optimizations for the engines people actually run, a production serving recipe, and tests on real hardware.

These cards have 16 GB of HBM2 at about 1 TB/s and no matrix cores. Text generation is bound by memory bandwidth and latency, which suits these cards; prompt processing is compute-bound, where NVIDIA cards have tensor cores. This repository closes the gap between what the hardware allows and what the software delivered.

## Results

One card, one user unless stated. "Image" is the community Strata image (engine 0.1.80) without this repository's patches; "series" is the same Strata commit with `engines/strata/patches` (0001-0037). Methods, repetitions and ranges are in `docs/`.

### At a glance

![Text generation before and after, Radeon VII](docs/img/decode-speedup.svg)

![Prompt processing before and after, Radeon VII](docs/img/prompt-speedup.svg)

![Answers that copy text, before and after wide windows](docs/img/wide-windows.svg)

### Milestones

Compare runs with the same model, quantization and workload. The DeepSeek chart separates fixed-text Strata batches from Maya sessions with live tools. Only controlled pairs isolate a change.

![Prompt speed milestones on Qwen3.8-Flash-Next Q2_0](docs/img/milestones-flash-prompt.svg)

![Prompt speed milestones on Qwen4-35B-A3B IQ2_S](docs/img/milestones-qwen4-prompt.svg)

![Several conversations at once, before and after](docs/img/batch-users.svg)

![Decode milestones on Qwen4-35B-A3B UD-IQ4_XS](docs/img/milestones-qwen4-decode.svg)

![Decode milestones on DeepSeek-V4.1-Flash-1214](docs/img/milestones-deepseek-decode.svg)

| Date | Milestone | Result |
|---|---|---|
| 2026-12-18 | Decode kernels for wave64 (0001-0016) | Qwen4 UD-IQ4_XS 78 -> 95 tok/s on a Radeon Pro VII, identical output |
| 2026-12-21 | Kernel fusion, own prompt GEMMs, tiled attention (0021-0033) | Flash-Next 4K prompt 565 -> 776 tok/s |
| 2026-12-22 | Validated overdrive point | about +6 % decode and prompt speed on Qwen4 IQ2_S |
| 2026-12-22 | From-scratch builds fixed (0034), W8A8 at two waves per SIMD (0035) | Flash-Next 4K prompt 832 tok/s |
| 2026-12-22 | Prompt scheduling and copies (0038-0045) | Flash-Next 4K prompt 1002 tok/s, past the published RTX 3060 run |
| 2026-12-22 | DeepSeek int8 prompt sets (dsv41-0002) | 4K prompt 96 -> 130 tok/s |
| 2026-12-22 | Faster CPU experts (dsv41-0003 to -0007) | DeepSeek fixed-text decode 12.3 -> 17.6 tok/s, with occasional stalls. Three separate greedy prompts matched |
| 2026-12-23 | 64-token verify windows (0046-0050) | 20 file edits on Qwen4 IQ2_S 222 -> 440 tok/s, 19 of 20 identical; new text unchanged |
| 2026-12-24 | Better choice of window size (0051) | Short edits on Qwen4 UD-IQ4_XS +8 to +30 %, same text |
| 2026-12-24 | Strata, GPU queue evictions (dsv41-0008) | Zero evictions with ROCm flags (6 runs, 17.2 tok/s) and with the flags built in (3 runs, 17.46 tok/s) |
| 2026-12-24 | Expert cache no longer pinned by a prompt (dsv41-0009) | DeepSeek questions after a 2K prompt 13.2 -> 15.6 tok/s |
| 2026-12-25 | Prompt kernels (0052-0061) | Qwen4 IQ2_S prompts 1710 -> 2576 tok/s at 4K, 1848 -> 2604 at 16K; UD-IQ4_XS 1681 -> 2365 and 1719 -> 2522 |
| 2026-12-25 | One launch per stage for all conversations (0062-0063) | 16 users on Qwen4 IQ2_S 194 -> 322 tok/s in total, worst first token 6.8 -> 3.9 s |
| 2026-12-25 | Kernels for narrow windows (0065-0066) | New text in one conversation on Qwen4 IQ2_S 127 -> 145 tok/s |
| 2026-12-25 | Prompts of several agents read together (0067, option) | 16 agents on Qwen4 IQ2_S 156 -> 254 tok/s in total, worst wait 16.4 -> 6.1 s |
| 2026-12-25 | Maya-XS + DSpark, first completed tool sessions | A1 agent 18.13 tok/s, B1 coding 19.88 tok/s (client timing) |
| 2026-12-28 | Maya-XS + DSpark, best sessions passing live checks | A1 22.61 tok/s, B1 23.92 tok/s (engine timing). The two 123 A1 passes used the same fixture. |

`tools/charts.py` reads [milestones](docs/data/milestones.tsv), [client timings](docs/data/maya-a1.csv), [coding timings](docs/data/maya-b1.csv), [engine counters](docs/data/maya-resume.csv) and [task outcomes](docs/data/maya-outcomes.tsv). CI checks the generated images. The points come from several sessions: in the Flash-Next chart only the last two were measured together, and in the Qwen4 chart each step was measured against the step before it.

### DeepSeek V4.1 Flash 1214 with live tools

**How to read the results.** A1 and B1 identify tasks. Run numbers identify experiments. For example, 105 uses fixed planning costs and 123 adds a cache of frequently used experts. A repeat reruns the same task.

| Task | What the agent does | Turns |
|---|---|---:|
| A1 · General agent | Extract deadlines, fix a revenue script, update settings and write a Spanish report | 4 |
| B1 · Coding | Fix a bug, rename code, add a CSV exporter, run tests and summarize changes | 5 |

**Best sessions passing live checks on one Radeon VII.** The target is 30 sustained tok/s per task. The [round and latency analysis](docs/maya-rounds142.md) compares the engine with client timestamps and explains why a faster coding repeat failed.

| Rank 131 | Engine tok/s | Client tok/s | Requests ≥20 | Median first payload | Median text or tool | Task time | GPU per task |
|---|---:|---:|---:|---:|---:|---:|---:|
| A1 · Four turns passed | 22.610 | 22.609 | 17/17 | 6.27 s | 17.72 s | 702.4 s | 28.61 Wh |
| B1 · Five turns and 16 tests passed | 23.923 | 23.921 | 17/18 | 3.82 s | 11.31 s | 794.2 s | 32.83 Wh |

Both rates cover decode on requests with at least 32 generated tokens. The first request waited 66.39 s in A1 and 59.17 s in B1 for the first payload. The coding repeat at 25.814 tok/s missed a required final newline. It is excluded from the table.

**Energy per attempt.** [Whole-task power integration](docs/serial327.md) includes every tool step, pause and task margin. The failed B1 repeat used another 40.17 Wh. The two coding attempts used 73.01 Wh for one success. These are GPU readings from the original sessions. Host consumption and model loading are excluded.

![Radeon VII task energy, with the failed coding attempt shown separately](docs/img/maya-task327.svg)

**Progress toward 30 tok/s.** In the passing runs, 0 of 17 agent requests and 3 of 18 coding requests reached 30. The [engine and client clocks](docs/serial327.md#generation-and-delivery-clocks) agree on those counts. The [request analysis](docs/maya-requests164.md) estimates how much faster each round must become even if every proposed token were useful. The [breakdown by turn](docs/img/maya-requests164.svg) puts the largest gaps in A1 turn three and B1 turn four.

**When the client receives a response.** The first payload can contain reasoning. The later mark requires text or a tool-call entry. [All 36 request pairs](docs/img/maya-visible146.svg) and [the GPU energy breakdown](docs/maya-visible146.md) include short replies. Initial waits across all requests took 239 s in A1 and 272 s in B1, about a third of task time. The [time breakdown](docs/maya-stream144.md) includes a [30 tok/s scenario](docs/img/maya-stream144.svg) with the same waits and output lengths.

<details>
<summary>Offline work and earlier experimental results</summary>

**1 Jan · Predicting which experts to keep.** All [five changes to voting](docs/maya-policy.md#experiment-329--five-changes-to-voting) increased planned PCIe traffic in the second development interval. Favoring rare picks saved 490 MB in the first interval and added 485 MB in the second. The [chart](docs/img/maya-match329.svg) separates modeled cost from transfer volume and CPU assignments. No change advanced to the final interval.

**1 Jan · DeepSeek expert cache.** The [landing check](docs/maya-landing324.md) caught a slot that remained available after a failed audit. A reversible patch rejected all 12 injected failures in CPU replay. The full model source compiled for gfx906.

**1 Jan · IQ2 correctness.** A [deliberately wrong table entry](docs/maya-signs263.md#fault-injection-in-the-iq2-readers) changed exactly the expected CPU replay outputs in the DeepSeek and Qwen4 readers. Hardware session results remain unchanged.

**31 Dec · Where wider windows cost more.** In the [historical single-session comparison](docs/maya-sample150.md#matching-verification-widths-within-a-request), fetch accounted for 69.8% of the extra sampled layer time in A1 and 69.6% in B1 at width 6 versus 2. The [chart](docs/img/maya-width321.svg) also shows the lower cost per evaluated position. Some proposals are rejected, so this alone cannot choose the fastest draft.

**31 Dec · Sleeping CPU workers.** The [persistent Maya pool test](docs/maya-park320.md) parked three workers and brought them back. All 32 CPU comparisons matched, including 14 with fewer active workers. Simulated delays drove the changes. No runtime setting changed.

**31 Dec · CPU pool size.** In [12 native Maya CPU cases](docs/host-pressure318.md#319--actual-cpu-pool-size) on the M1 Max, 15 → 12 → 15 participants produced identical buffers. The Linux reader now verifies the engine's actual pool size and counts scheduling policies separately. Radeon VII throughput and energy remain unmeasured for this change.

**31 Dec · CPU worker delays.** The [optional observer](docs/maya-workers317.md) checks whether delays recur on the same thread across consecutive expert calls. The linked CPU checks matched all 133,120 output values per arm. The gfx906 device objects matched byte for byte. The worker policy remains unchanged. The [Linux host checks](docs/host-pressure318.md) record background load for both Maya and Qwen 4 and flag runs with reported outside requests.

**31 Dec · Long waits on Radeon VII.** In [two earlier single sessions](docs/maya-sample150.md#long-fetch-and-response-intervals), fetch intervals of at least 4 ms accounted for [8.70% of sampled layer time in A1 and 11.68% in B1](docs/img/maya-wait315.svg). No sampled response wait reached 4 ms. The new reader can separate visits with zero CPU experts in a fresh capture. The current build still needs that measurement.

**31 Dec · Q8_K rounding fix.** The [first Linux check](https://github.com/labteral/gfx906-stack/actions/runs/52868916993) caught an output byte that differed when the C compiler fused two operations. The [updated trial](docs/maya-quant311.md#matching-the-linked-library) selected fused rounding and [passed the Linux rerun](https://github.com/labteral/gfx906-stack/actions/runs/52882944291). Both [compiler modes](docs/img/maya-round314.svg) passed the same 36 full CPU cases on the M1 Max. The trial stays off.

**31 Dec · One CPU expert.** [Smaller final jobs](docs/maya-bands313.md) cut assignments from 117 to 101 and preserved all 307,200 output values in the linked CPU test. This shape represents [1.54% of CPU expert groups](docs/data/maya-bands313-coverage.csv) in the final replay interval. The [model](docs/img/maya-bands313.svg) predicts a slowdown with mixed worker speeds. The switch stays off.

**31 Dec · Full CPU expert calls.** The [Q8_K conversion](docs/maya-quant311.md) fell from 7.583 to 0.910 µs per 5,120 values on an Apple M1 Max. For [complete calls](docs/maya-quant312.md), throughput rose by 0.31–1.63% in seven stable cases. [Five more were noisy](docs/img/maya-quant312.svg). None passed the 3% threshold. The [switch](docs/maya-pilot.md) remains off pending Xeon and Radeon VII tests.

**31 Dec · Q8_K buffer reuse.** [A one-line ggml fix](docs/maya-zero310.md) clears old sums in all-zero activation blocks. In the [linked CPU tests](docs/data/maya-zero310.csv), stale sums fell from 6,208 to zero. All 222,720 projection outputs already matched bit for bit. This finding does not explain the earlier task failures.

**31 Dec · Expert checks before loading the model.** The [synthetic HIP probe](docs/gfx906-probe308.md) compares the original IQ1_S module with two changes per projection. [Grid sizes](docs/img/gfx906-probe308.svg) show where extra blocks can go unused. The Linux probe builds and the CPU stand-in rejected 16 injected failures. Device outputs and timings are pending.

**31 Dec · Expert placement from draft routes.** [Adding draft picks to the predictor](docs/maya-draft306.md) saved 97 of 173,351 planned transfers. The [middle third](docs/img/maya-draft306.svg) took more modeled time despite fewer transfers. The extra calculation cost 6.85 µs per window on an M1 Max. The live engine is unchanged.

**30 Dec · Shared RAM bandwidth.** The [optional CPU selector](docs/maya-cap304.md) can skip expanded copies when the GPU is waiting for weights. With 4 GB of copies and 40 GB/s available in the model, it cuts extra logical reads from 99.67 to 65.83 GB. The [bandwidth comparison](docs/img/maya-cap304.svg) shows the cost of choosing the wrong limit. Session speed and energy still need hardware tests.

**30 Dec · CPU scale decoding.** [Storing scales in advance](docs/maya-scales303.md) reduces modeled loop work but leaves room for 1,274 experts instead of 1,379 at 12 GB. The [break-even chart](docs/img/maya-scales303.svg) shows how much faster complete projections would have to run. The 70-byte layout stays first in the test queue.

**30 Dec · Expert copies from RAM.** The [new HIP copy](docs/maya-burst302.md) groups the same bytes into [two groups of reads per wave](docs/img/maya-burst302.svg). The compiler uses 39 vector registers per thread, up from 26 with the same readiness flags. All 777 host cases passed. The impact on PCIe bandwidth, session speed and energy still needs a Radeon VII run.

**30 Dec · Checking block limits before timing.** The [HIP module check](docs/gfx906-occupancy300.md) compares nine verified code objects with the [resource estimates](docs/img/gfx906-occupancy300.svg). The Qwen 4 readers retain the same modeled block limits. Two DeepSeek kernels could each keep one more block per compute unit. The device query remains pending.

**30 Dec · DeepSeek block limits.** Two independent [four-slot builds](docs/maya-grid296.md) free enough registers for one more block per compute unit in the [ROCm model](docs/img/maya-grid296.svg). Down goes from four blocks to five at a cost of 3.0% more loop instructions and 25% more table fills. [Gate and up](docs/maya-grid296.md#gate-and-up) go from three to four at a cost of 2.4% more loop instructions and 33% more fills. Radeon timing and energy tests are pending.

**30 Dec · DeepSeek expert output.** [Encoding two IQ1_S values in one byte](docs/maya-down293.md#two-ternary-values-in-one-byte) raises the modeled instruction saving at 8 KiB from **20.7% to 24.1%** at 120 blocks per launch. [The 16 KiB version saves 29.1%](docs/img/maya-down293.svg) and reserves more registers. These counts cover part of the output projection. All three builds await Radeon tests.

**30 Dec · DeepSeek expert tables.** [Paired codes](docs/maya-perm292.md#paired-codes-in-gate-and-up-projections) keep the gate and up table at 8 KiB and remove 10 instructions per wave per pass. [Separate selectors](docs/maya-perm292.md) remove 24 at 16 KiB. [Three assumed grid sizes](docs/img/maya-perm292.svg) give 5.4–5.6% and about 13% fewer instructions in this section against the same control. Timing, energy and end-to-end quality await a Radeon test.

**30 Dec · DeepSeek input rows.** [Preparing addresses once per expert group](docs/maya-addr276.md) costs eight extra instructions on the first wave. Across all four waves, [the estimated count including setup](docs/img/maya-addr276.svg) falls from 3,939 to 3,744 with byte selection. Wider shared memory reads may offset that saving. GPU speed and energy remain unmeasured.

**30 Dec · DeepSeek gate and up projections.** [Four builds isolate byte selection and early exit](docs/maya-step273.md). Together they keep the original vector register counts at four, five and six slots. The [weighted instruction count](docs/img/maya-step273.svg) falls from 233.5–235.4 to 188.6 per interior iteration. Both new builds matched 11,206,656 grouped CPU values. Hardware validation is pending.

**30 Dec · DeepSeek groups with unused slots.** [Stopping at the last active position](docs/maya-stop272.md) gives **137.1 instructions per interior iteration**, compared with a range of 161.6–186.3 for the original code. The [path estimates](docs/img/maya-stop272.svg) weight four compiled gfx906 kernels by 551,257 groups from one sequence. The CPU check matched 3,624,960 partial sums. GPU timing, energy and task quality remain unmeasured.

**30 Dec · DeepSeek GPU expert output.** [Selecting the running sum before the FMA](docs/maya-pick271.md) reduced static loop instructions by 28.7–36.6% across [six grouped Radeon VII kernels](docs/img/maya-pick271.svg). All 2,912,256 live partial sums matched on CPU. The IQ2_XXS five-slot kernel needs one extra vector register. Both sides of a branch count in the chart. Hardware speed and energy remain open.

**30 Dec · Which DeepSeek CPU calls do the tests cover?** In one sequence, the three old cases matched 1.45% of calls at widths 1–6. The [expanded fixtures](docs/maya-fan270.md) match **60.87% of calls and 40.62% of CPU expert groups**, including all 5,039 calls at width one. The [chart](docs/img/maya-fan270.svg) and [table](docs/data/maya-fan270-summary.csv) measure test coverage. Hardware timing and energy are pending.

**30 Dec · Radeon VII output projection for IQ2_XXS experts.** The [new sign decoder](docs/maya-sign269.md) reuses the 2 KiB grid in shared memory. The [one-position loop](docs/img/maya-sign269.svg) goes from 113 to 95 instructions and from seven to nine wait sites. All 134,217,728 signed bytes in the CPU check matched. GPU timing is pending.

**30 Dec · CPU output projection for IQ2_XXS experts.** With 64 rows per job, pairing Q8 halves costs [12.8–22.1% fewer modeled loop cycles](docs/img/maya-signs263.svg) than Maya's IQ2 v1. At one row it costs more. The [whole-call comparison](docs/maya-signs263.md#comparing-complete-cpu-calls) tests calibration at 4,096 and 2,304 values per row. Three [engine trials](docs/maya-signs263.md#automatic-control-in-the-engine) track the readers Maya selects on each start. Xeon timing and energy are pending.

**30 Dec · Grouping GPU experts.** The [one-wave trial](docs/maya-group261.md) matched the original and Maya's parallel implementation across 65,720 replayed layer visits. Its [compiled kernel](docs/img/maya-group261.svg) uses zero shared bytes and no block barriers. Device timing and A1 and B1 validation are pending.

**30 Dec · Expert reductions.** [The gate/up and down trials](docs/maya-fold258.md) keep the same FP32 addition order at each output. In the [16 compiled kernels](docs/img/maya-fold258.svg) wait counts fall without increasing registers. The down projection adds delay slots, so it has its own test switch. The three experimental builds leave the published A1 and B1 rates unchanged.

**30 Dec · CPU checks with real ggml kernels.** [All five paths on native Linux AVX2](https://github.com/labteral/gfx906-stack/actions/runs/52741517206) matched 18,291,024 bytes per path under each of four worker schedules. The [comparison](docs/maya-share253.md#isolating-index-calculation) isolates direct indices and shared Q8 inputs, including rotating weights and mixed formats. Target Xeon timing and package energy remain open.

**30 Dec · Radeon VII expert kernels.** [Selecting IQ1_S weights four bytes at a time](docs/maya-perm255.md) brings the one-position gate/up kernel from 71 to 63 vector registers per thread. The [compiled code](docs/img/maya-perm255.svg) has one more wait site at one position and two fewer at two to four. The CPU simulator matched all 8,388,608 signed values checked. Speed and energy still need a Radeon VII run.

**30 Dec · Shared inputs for CPU experts.** In a replay of one sequence at widths 1–6, [115,550 of 188,253 inputs](docs/img/maya-share253.svg) served multiple eligible experts. [Preparing the input once](docs/maya-share253.md) reduces Q8 block permutations from 723.1 million to 6.1 million in the final interval at 64 rows per job. This leaves weight reads and dot products intact. The cost of moving data between cores still needs a Xeon measurement.

**30 Dec · Repeated expert calls.** [Reserving selected experts for CPU use](docs/maya-replace249.md#keeping-selected-experts-on-the-cpu) saves 55.09 GB of modeled transfers in the final interval at widths 1–6, but changes the device for 77,330 picks. At widths 7–16, [processing repeated positions separately](docs/img/maya-cpu250.svg) raises the estimated cost by 5.43%. Keep the original split for the first hardware test.

**30 Dec · Expert transfers.** With 4 GB of extra RAM and widths 1–6, [pricing earlier transfers](docs/maya-replace249.md) reduces extra PCIe traffic from 130.12 to 32.02 GB for 64-byte records. The [58-byte alternative](docs/maya-replace249.md#replacing-with-58-byte-records) covers more CPU work and adds 42.62 GB. Including widths 7–16 cuts its tightest [modeled conversion budget](docs/img/maya-replace283.svg) from 41 to 18 µs per expanded transfer. [Three standalone HIP probes](docs/maya-restore284.md) link for Linux. Their CPU check reconstructed 11,520,000 bytes exactly. GPU timing is pending and Maya keeps the originals.

**30 Dec · Linux CPU code for the original weights.** The [direct IQ1_S index calculation](docs/maya-pair248.md#direct-grid-indices) removes three instructions per 256 weights. The [Broadwell model](docs/img/maya-stage251.svg) gives 1,311 cycles for the original 20-block row loops under conservative memory ordering, 1,836 for the first pairing, 1,211 after removing a spill and 1,152 with direct indices. [Four alternative grid reads](docs/maya-pair248.md#grid-loads-after-index259) gave no consistent further saving. This applies to fused correction only. Xeon and Radeon VII timings are pending.

**30 Dec · Should CPU copies change which experts go to the GPU?** [Replaying the transfer decisions](docs/maya-choice240.md) with 4 GB of compact copies changed the backend for 51,948 picks. Assuming those CPU projections run 25% faster, the extra saving was only 0.39% of modeled missing-expert cost. With no speed advantage, cost rose 0.52%. [Replacing CPU copies alone](docs/maya-choice240.md#replacing-ram-copies-while-keeping-the-gpu-plan) every 32 windows left 8,319 new copies unused. The [transfer](docs/img/maya-choice240.svg) and [replacement](docs/img/maya-refresh241.svg) charts explain why both stay fixed for the initial reader tests.

**30 Dec · CPU work and RAM traffic.** [Transposing the Q8 input](docs/maya-tile236.md) cuts the 20-block Broadwell estimate in the GCC fixture from 27.60 to 23.55 cycles per block. [Packing scales into one cache line](docs/maya-tile236.md#one-cache-line-per-block) takes 28.25 cycles and covers 30.88% of eligible CPU groups at 12 GB. The [58-byte reader](docs/maya-tile236.md#eight-ternary-weights-in-13-bits) takes 34.20 cycles for 33.47% coverage, up from 31.62% at 62 bytes. The [chart](docs/img/maya-tile236.svg) separates modeled cycles from coverage in one sequence.

[Moving scale correction earlier](docs/maya-read286.md) reduces the 70-byte fused loop estimate in both builds. At 58 bytes the [compiler comparison](docs/img/maya-read286.svg) shows 9.1% fewer modeled cycles in the Linux Clang reader and 5.8% more in the GCC fixture. The three pilots remain opt-in pending native timing, quality and energy checks.

[Complete CPU calls](docs/maya-read286.md#complete-cpu-calls) matched the original rows for all three layouts across 32 synthetic cases each, with IQ1_S emulated on Apple silicon. A separate [native x86 check](https://github.com/labteral/gfx906-stack/actions/runs/52807700733) passed all 12 selection cases, including entries that bypass resident copies.

[Reading adjacent rows together](docs/maya-read286.md#pairing-adjacent-outputs) cuts [modeled cycles](docs/img/maya-duo290.svg) by 6.7–9.5% for two outputs of the 70-byte fused loop. It reuses the same weights and copy budget. The effect on generation speed, quality and energy remains unmeasured.

**30 Dec · Choosing CPU copies in RAM.** With the same 12 GB budget, [profiling CPU work after GPU placement](docs/maya-copies231.md) covered 28.55% of eligible groups versus 13.23% for total route frequency. The [chart](docs/img/maya-copies231.svg) shows the extra weight reads in this single-sequence replay. The new [AVX2 reader](docs/maya-copies231.md#reading-the-copy-with-avx2) cut load instructions from 79 to 18 in the fused Broadwell loop. Its speed on the Xeon remains unknown.

**30 Dec · Maya integration.** The [original CPU pilot](docs/maya-copies231.md#isolated-maya-pilot) and [four layouts that prepare gate and up together](docs/maya-tile236.md#one-activation-for-gate-and-up) link for Linux with all 33 GPU images unchanged. At 4 GB, 70-, 64-, 62- and 58-byte copies fit 466, 511, 526 and 562 experts respectively. Each matched 33,880 synthetic outputs in emulation, including fallbacks. [Lookup tables](docs/maya-tile236.md#preparing-the-copies-with-a-table) cut median conversion time for one full expert in the 58-byte format from 60.48 to 3.56 ms on an Apple M1 Max. The [chart](docs/img/maya-build242.svg) covers conversion only. End-to-end speed, quality and energy still need a Radeon VII run.

**30 Dec · CPU or PCIe first?** A [replay with independent cache histories](docs/maya-balance229.md) estimates that 25% more CPU throughput would cut the cost of serving missing experts by 13.13%. The same transfer improvement would cut it by 6.68%. Changing only the planner made both cases worse. The [chart](docs/img/maya-balance229.svg) shows the estimates. A new [host diagnostic](docs/maya-balance229.md#measure-the-two-lanes-together) is ready to check which path finishes later under load.

**30 Dec · Waiting for expert weights.** The [gfx906 clock observer](docs/maya-sample150.md#separating-two-waits-inside-fetch) separates two waits inside fetch. Two [independent polling trials](docs/maya-flags178.md#what-peers-do-while-they-wait) target energy and flag traffic. In a [CPU simulation](docs/img/maya-bank228.svg), one flag per matrix cut reads by 48.24% on delayed transfers and saved none on immediate success. Radeon speed and energy remain unmeasured.

**30 Dec · Expert memory and row coverage.** The [prompt buffer trial](docs/maya-buffers.md) requests 33.75 MiB per Maya-XS stream, down from 72 MiB. The [chart](docs/img/maya-buffers.svg) also shows the memory left after simulated failures. A separate MXFP4 fix covered every group in the CPU dispatch test. Radeon memory usage, task quality and speed still need live checks.

**30 Dec · Expert activation conversion.** [One wave per 256 inputs](docs/maya-live152.md#one-wave-per-block-of-256-values) removes both workgroup barriers from the masked Q8_K conversion. The CPU replay matched 2,700,288 quantized bytes and 84,384 scales. The [chart](docs/img/maya-wave222.svg) separates compiled instructions from modeled work. The Radeon timing and power cost are still open.

**30 Dec · Predicting expert transfers.** With fixed assignments, removing every transfer delay would save at most [2.40% of the modeled CPU and transfer phase](docs/maya-lead280.md#limiting-wasted-transfers). A [1% traffic budget](docs/img/maya-budget289.svg) reduced waste from 116.60 to 8.62 GB with adaptive lengths, leaving a 0.20% saving before overhead. [Replanning](docs/maya-lead280.md) saved 2.24% with 23,934 picks changing device. The [C++ predictor](docs/maya-lead280.md#cpu-cost-of-predicting-the-next-expert) matched every prediction, with too much timing variation on the M1 Max to claim a stable speedup. Speculative copies remain off.

**30 Dec · Prompt arithmetic.** [Reducing the prompt ring](docs/maya-room219.md) from 52 to 12 slots changed 574 of 6,656 synthetic FP32 results by at most 0.00000024. The [chart](docs/img/maya-room219.svg) separates possible cache savings from changes in batch count and rounding. The default stays in place.

**30 Dec · Expert cache and prompt memory.** In a [single-sequence replay](docs/maya-ring217.md), saving evictions cut PCIe traffic by 4.49% and left CPU work unchanged. Using the space for 52 direct cache slots avoided 9,812 CPU assignments. The [chart](docs/img/maya-ring217.svg) compares modeled costs. Availability of the prompt buffer and live performance are unverified.

**29 Dec · Expert placement.** [Moving memory to the first 20 layers](docs/maya-halves159.md#moving-slots-across-formats) saved 0.09% of planned Rank131 traffic over the last 6,255 replay rows. [Later transfers](docs/img/maya-capacity215.svg) absorbed most of the savings. CPU work grew in all six comparisons. The live configuration stays unchanged.

**29 Dec · HIP event safety.** The [prompt ring test](docs/maya-events213.md) reproduced reuse of pending events in a CPU simulation. With the optional fix, all 606 schedules passed. [A separate cleanup patch](docs/maya-events213.md#model-teardown) releases six handles per device on a clean model unload. Both require isolated hardware checks. Neither changes the published decode rates.

**29 Dec · Sparse attention.** [Sharing KV rows across two heads](docs/maya-dual203.md) cut requested key and value bytes from 4,224 to 2,048 per row for two heads. All 458,752 simulated outputs matched. The [scope chart](docs/img/maya-dual203.svg) shows where this can help A1 and B1. Separate trials address [overlapping key reads](docs/maya-attn199.md), [register use](docs/maya-shape200.md) and [intermediate output traffic](docs/img/maya-hot202.svg). Hardware timing is pending.

**29 Dec · Overlapping PCIe copies with expert work.** The [two-stream pilot](docs/maya-split193.md) passed 253 simulated transfers. [Revision 211](docs/maya-split193.md#event-lifetime-and-recovery-revision-211) fixes event reuse and tests 22 submission failures. A [calculation on 2,220 layer samples](docs/maya-overlap192.md) favors a first test at four to six positions per window. [The sensitivity chart](docs/img/maya-overlap192.svg) shows how a 5% transfer penalty can erase the modeled saving in A1 and B1. Radeon timing is pending.

**29 Dec · Expert selection.** The [64-lane DeepSeek selector](docs/maya-route190.md) reads 384 shared scores once per position instead of six times. The [DPP follow-up](docs/gfx906-dpp195.md) restores the original register count but still has 116 wait sites versus 104 in the original kernel. All 1,152 CPU simulations agreed. A [separate fix for four router paths](docs/maya-finite191.md) passed 192 controls and 192 directed edge cases. Radeon timing is pending.

**29 Dec · Coding replay.** Across three passing B1 sessions the [reconstructed lookup](docs/maya-session188.md) matched the original accepted lengths at all 880 measured lookup positions. [Simulating all five turns](docs/img/maya-schedule188.svg) with a three-token alternative lowered estimated work by 0.85–1.44%. The [edit pilot](docs/maya-rewrite186.md) learns [repeated changes](docs/maya-rewrite185.md) but can overpredict partial edits. GPU timing is pending.

**29 Dec · Predicting the next layer.** The [RAM lookahead diagnostic](docs/maya-next184.md) checks whether an expert predicted by the next router would already be among the planned PCIe transfers. The Linux executable links with all 33 original GPU images. The hit rate and cost on Radeon VII are pending.

**29 Dec · Expert retention.** [Reserving 25% or 50% of slots](docs/maya-reserve183.md) for frequent experts increased planned PCIe traffic by 2.03% and 6.11% with rank 131. [Weighting by miss cost](docs/maya-policy.md#experiment-187--which-misses-would-cost-the-most) and [refreshing every eight positions](docs/maya-policy.md#experiment-197--refreshing-every-eight-positions) increased transfers and CPU work. [Emphasizing the last row](docs/maya-policy.md#experiment-198--matching-the-last-row) helped in development but required 52 extra transfers on the reserved sequence. All three voting variants remain disabled.

**29 Dec · Starting profiles.** [Six fixed-budget replays](docs/maya-static171.md) show that the starting profile alone can move predicted transfer volume by about as much as voting. [By width](docs/img/maya-static171.svg), voting saved 1.54–1.57% at 1–6 positions and added 0.29–0.46% at 7–16. [Selective admission](docs/maya-admit172.md) reduced the [wide-window penalty](docs/img/maya-admit172.svg) to 0.003% in the original layout. It added 13.9 µs per window in a local CPU replay. The pilot can now freeze both planning inputs before comparing runs.

**29 Dec · Mapped expert transfers.** Two independent controls target the same wait. [Direct host publication](docs/maya-inline174.md) removes reader dispatch for fully pinned batches. [Deferred acknowledgment](docs/maya-ack177.md) lets the GPU start copying each pinned expert sooner. In 129 CPU simulations the latter used 2,496 block barriers instead of 4,176. Both await Radeon timing, quality and energy checks.

**29 Dec · Long-running Maya processes.** The original [matrix transfer flags](docs/maya-flags178.md) can confuse a stale success with a new failure, or vice versa, starting at sequence 2³¹. An optional fix passed 352 targeted CPU schedules that included 104 failures in the original code. Radeon validation and full counter wrap remain open.

**29 Dec · CPU scheduling.** In the [rank 131 replay](docs/img/maya-groups176.svg), the share of visits with seven or more CPU experts rose from 1.7% at width two to 85.3% at width six. [Pairing output bands](docs/maya-pair179.md) could remove up to [15.0% of expert jobs](docs/img/maya-pair179.svg) in this replay. The [ready queue](docs/maya-queue169.md) addresses a different delay.

**29 Dec · Parallel expert sums.** [Combining CPU contributions inside each worker](docs/maya-sum204.md) removed 56.2% of down jobs in eligible replay batches. On an M1 Max the trial won [371 of 720 CPU pairs](docs/img/maya-sum204.svg), with a median time change of −2.96% and four shapes slower. All three CPU trials await [exposed wait](docs/maya-sample150.md), quality and energy checks on the target machine.

**29 Dec · Overlapping transfers and expert computation.** In [22,658 of 22,680 layer visits](docs/maya-resident209.md) with four to six rows, the replay assigned both resident and arriving experts. [Earlier timing samples](docs/img/maya-resident209.svg) bound the potential saving from overlapping GPU experts alone at 5.42% of sampled layer time in A1 and 4.42% in B1. The HIP pilot awaits device testing.

**29 Dec · Expert cache.** [Reusing the current set of experts](docs/maya-mask208.md) saved a median [13.59 µs per window](docs/img/maya-mask208.svg) across 12 paired CPU replays on an M1 Max. All 175,811 planned transfers kept the same destinations. End-to-end performance on Radeon VII remains unmeasured for this change.

**29 Dec · Sampling.** [Passing five proposals by value](docs/maya-point167.md) removes two input copies in eligible windows. It passed 12,480 synthetic cases. The [window counts](docs/img/maya-bonus166.svg) explain why this change alone is unlikely to close the gap to 30 tok/s.

**29 Dec · Draft readback.** [Sending new token IDs and confidence scores together](docs/maya-pack206.md) halves the copy calls per eligible stage. A CPU simulation checked 25,497 stages and the original stopping decisions. Each stage still waits for the GPU. The change needs a device test.

**29 Dec · Second draft proposal.** With individual confidence held at 0.50, [relaxing the second cumulative test](docs/maya-width156.md#experiment-207--offering-a-second-proposal-already-in-memory) could add at most [3.16% more tokens in A1 and 2.59% in B1](docs/img/maya-second207.svg) if every reachable extra proposal succeeded and later rounds stayed fixed. Thresholds remain unchanged.

**29 Dec · Expert placement and weight reads.** [Even placement](docs/maya-even161.md) moves 56 expert slots under the same memory budget. [Aligned output rows](docs/maya-row162.md) and [aligned query rows](docs/maya-row165.md) each change 40 attention matrices without adding padding. The [query chart](docs/img/maya-row165.svg) shows 26.1% fewer modeled visits to 64-byte regions and one extra wait site at four columns. All three trials await hardware testing.

**29 Dec · Draft accuracy.** In the [70–80% confidence band](docs/img/maya-calibration157.svg), DeepSeek accepted 59.80% of first proposals on A1 and 61.18% on B1. The [round timer](docs/maya-width156.md) separates draft generation from other sources of proposals when comparing verification widths. The archived runs do not have these timings.

**Testing after migration.** The [Radeon VII pilot guide](docs/maya-pilot.md) pairs each DeepSeek experiment with a control and explains rollback. The [Linux link check](docs/maya-linux.md) covers three complete executables. The [stage observer](docs/maya-sample150.md) will help separate expert fetch and exposed CPU waits. Hardware validation is pending.

**29 Dec · Expert work.** [Skipping unused activation rows](docs/maya-live152.md) removes two padded slots per position and skips CPU assignments. [The work breakdown](docs/img/maya-slots.svg) uses a replay that mixes prompt and decode. [Sharing input indices within each wave](docs/maya-lane145.md) separately removes one barrier site from the four-entry IQ1_S gate/up kernel. Both experiments await hardware timing.

**29 Dec · Short expert windows.** Two or three positions account for 59% of logged A1 rounds and 57% of B1. [Matching the kernel capacity](docs/maya-ne143.md) cuts vector register use in one projection but raises it in another. The [compiler chart](docs/img/maya-ne143.svg) explains why they have separate switches. Hardware timing is pending.

**29 Dec · PCIe copies.** A [three-read candidate](docs/maya-fetch-hip.md) compiles with 22 vector registers and zero spills on gfx906. The [group-size comparison](docs/img/maya-fetch-hip.svg) shows the modeled fraction of each expert matrix handled in full groups. Device timing is pending.

**29 Dec · Offline HIP build.** The [packed Q6_K experiment](docs/maya-q6.md) preserves the 210-byte block size. In [34 matched kernels](docs/img/maya-q6.svg) compiled for gfx906, 33 had fewer global load sites, 32 had fewer memory wait sites and seven needed more vector registers. The [single-token AVX2 variant](docs/maya-iq1-single.md) also passed native x86 checks. The latest measured A1 and B1 rates remain unchanged.

**29 Dec · Expert cache replay.** [Voting on which experts to keep](docs/maya-policy.md) reduced planned PCIe transfers in all 40 layers with the same capacity per layer. Modeled traffic fell 1.39% overall. The [breakdown](docs/img/maya-policy.svg) separates this result from changing the number of slots per layer.

**29 Dec · Code edits.** [Recovering code matches](docs/report-maya-gfx906.md#experiment-135--recover-a-code-match-after-repeated-lines) reduced simulated verification rounds in 95 file edits. In the B1 rename alone, verified rows fell by 0.51%. [Growing lookup windows from 8 to 16](docs/maya-ramp180.md) gave mixed results with Maya’s selector. The latest single-session Radeon results still come from the live trials on 28 Dec.

**29 Dec · Earlier CPU and GPU probes.** [Cross-compiling the expert copy kernel](docs/report-maya-gfx906.md#experiment-136--pair-pcie-reads-with-a-uniform-loop-bound) cut the paired variant from 42 to 28 vector registers in a compiler probe. [Grouping CPU work](docs/maya-cpu-offline.md) reduced jobs per eligible expert entry from 117 to 89 with byte-identical results in 36 native CPU cases.

**28 Dec update.** [Next-layer prediction](docs/report-maya-gfx906.md#predicting-the-next-layer-without-sending-speculative-copies) identified more planned transfers than frequency alone in replay. [Second-stream fetch](docs/report-maya-gfx906.md#overlapping-expert-reads-with-the-shared-expert) failed the agent date check and the coding run timed out. [Qwen4 Strata refills](docs/report-qwen4-gfx906.md#results-for-trial-129) passed byte checks in isolation. [Predictive retention](docs/report-maya-gfx906.md#predicting-which-transferred-experts-to-keep) reached 22.61 tok/s on A1 and 23.92 on B1. The coding run passed all five turns and 16 tests.

</details>

**[Recent expert cache](docs/report-maya-gfx906.md#recent-expert-frequency-on-the-live-engine)** passed A1 at 22.089 and 22.330 tok/s. All 36 requests cleared 20 tok/s on the same fixture. Both runs generated longer answers and took more time than the fixed planner controls. This lab patch requires 5.4 GB more pinned host RAM.

**Fixed planner baseline · Two consecutive A1 passes at 20.118 and 20.169 tok/s.** With fixed CPU/GPU planning costs the agent returned identical visible responses, called the same tools with the same arguments and saved four identical files. Both sessions used the same fixture. Turn 3 was below 19 tok/s both times. [Repetition and GPU energy](docs/report-maya-gfx906.md#fixed-planner-test).

**[Portable Maya package](docs/report-maya-gfx906.md#portable-maya-1235-build-1)** ran on the card. The 121 trials logged VRAM allocation failures in both workloads. A1 failed twice. B1 passed 16 tests but its timing is diagnostic only. With `DS4_LT=0 MAYA_DS4_NO_LIGHT=1`, trial 124 B1 completed five answers and 15 tests at 20.88 tok/s without those allocation failures. [Experimental download and checksums](https://github.com/labteral/gfx906-stack/releases/tag/maya-v1.2.35-gfx906.1). The measured laboratory builds below are separate.

**[Pinned HIP fetch](docs/report-maya-gfx906.md#expert-scheduling-and-hip-fetch-trials)** passed A1 once at 20.51 tok/s. The first 11 matching requests reached 20.45 against 20.13–20.19 tok/s. The full task took 636 s with longer output. Turn 3 remained below 20.

**[HIP timing by stage](docs/report-maya-gfx906.md#sampled-hip-stage-timing)** places 55.5% of sampled A1 decode time and 55.0% of B1 in expert transfer and host handoff. CPU work overlaps this interval. The final CPU wait accounted for 2.8% in A1 and 2.6% in B1.

**A1 with 12 GB of static AVX2 copies** matched the same answers and files at 20.209 tok/s. [The comparison](docs/report-maya-gfx906.md#avx2-expert-copies) shows no clear speed or energy benefit.

**[Balanced CPU blocks](docs/report-maya-gfx906.md#balanced-cpu-row-blocks)** gave 20.27 tok/s but A1 omitted the third answer. The first 11 matching requests ran within the control range.

**[Attention control 110](docs/report-maya-gfx906.md#attention-stream-synchronization)** passed A1 at 20.215 tok/s. Threaded decode disabled the requested overlap, so this is another baseline measurement.

**[Fused KV and its control](docs/report-maya-gfx906.md#attention-stream-synchronization)** both failed A1 on the deadline year. The first 12 matching requests took 147.39 s of decode with the patch and 147.24 s without it. Keep the patch off.

**B1 coding with fixed planning costs** passed all five turns and 15 tests at 21.471 tok/s. The task took 680.0 s excluding startup. The [GPU sensor](docs/report-maya-gfx906.md#gpu-energy) recorded 27.00 Wh over the task.

In this series, 11 of 28 timed general agent sessions and 4 of 9 timed coding sessions passed all checks at ≥20 tok/s with live validation. Two more coding sessions passed after offline review of timing or test counts. Six coding attempts have no validated rate. One was interrupted, one had host contention, two timed out during startup and runs 126 and 130 reached the overall deadline during turn four.

The general agent reads meeting notes, fixes a revenue script, updates client settings and writes a Spanish report. The coding agent edits a Python project and runs tests. Both use synthetic workspaces and real tools. The fastest verified general agent run generated 22.61 tok/s and delivered 14.64 measured tokens per second including input processing and tools. **The next target is 30 sustained decode tok/s in each task with all quality checks passing.** The first milestone is 25 tok/s and the longer-term goal is 50.

![How often the agent and coding tasks passed, with speeds for verified sessions](docs/img/maya-live.svg)

[Results by configuration and all failed attempts](docs/report-maya-gfx906.md#live-tools-and-resumed-generation) · [Request counters](docs/data/maya-resume.csv)

| Best live pass | Decode tok/s | Requests ≥20 | Median TTFT | Task time | Measured tokens / wall second |
|---|---:|---:|---:|---:|---:|
| A1 agent · 131 solo | 22.61 | 17/17 | 6.27 s | 702.4 s | 14.64 |
| B1 coding · 131 solo | 23.92 | 17/18 | 3.82 s | 794.2 s | 15.35 |

**A1 and B1 each cleared 20 tok/s in every turn for the first time with the [experimental cache](docs/report-maya-gfx906.md#recent-expert-frequency-on-the-live-engine).** Trial 123 passed twice on A1 and once on B1. [Rates and first-token waits by turn](docs/report-maya-gfx906.md#decode-by-turn). Decode counts requests with at least 32 generated tokens. Task time includes prefill and tools, excluding startup. Different tool paths and the change from client to engine timing prevent a direct percentage comparison with 25 Dec.

**January date errors.** In a [separate replay of the same meeting notes](docs/report-maya-gfx906.md#frozen-date-replay), both transfer paths sometimes produced the wrong year. Even the two controls disagreed on 3 of 8 year labels with matching seeds. The replay tested proposed writes only. It adds no live passes.

### Decode with and without this work (Radeon VII, one session)

Tokens per second, median of three interleaved runs per arm. "Image" is the community Strata image as shipped, "series" the same commit with patches 0001-0037 at stock clocks, "+ overdrive" the same binary at the validated overdrive point. Ranges, harness details and raw data: `docs/decode-table.md`.

| Model | Harness | Image | Series | Series + overdrive | Gain |
|---|---|---:|---:|---:|---|
| Qwen4-35B-A3B UD-IQ4_XS | bench, short prompt | 85.7 | 113.1 | 118.3 | +32 % / +38 % |
| Qwen4-35B-A3B UD-IQ4_XS | bench, after a 4K prompt | 36.7 | 83.8 | 87.4 | +129 % / +138 % |
| Qwen4-35B-A3B UD-IQ4_XS | 6 served chats | 96.2 | 123.5 | 125.0 | +28 % / +30 % |
| Qwen4-35B-A3B GSQ-RCO IQ2_S | bench, short prompt | 111.8 | 138.4 | 147.9 | +24 % / +32 % |
| Qwen4-35B-A3B GSQ-RCO IQ2_S | bench, after a 4K prompt | 84.1 | 123.9 | 131.2 | +47 % / +56 % |
| Qwen4-35B-A3B GSQ-RCO IQ2_S | 6 served chats | 109.5 | 145.7 | 156.4 | +33 % / +43 % |
| Qwen3.8-Flash-Next Q2_0 | bench, short prompt | 45.7 | 50.6 | 52.5 | +11 % / +15 % |
| Qwen3.8-Flash-Next Q2_0 | 6 served chats | 47.8 | 52.2 | 53.4 | +9 % / +12 % |
| Qwen3.8-Flash-Next IQ3_S | bench, short prompt | 36.1 | 37.9 | 39.7 | +5 % / +10 % |
| Qwen3.8-Flash-Next IQ3_S | 6 served chats | 39.5 | 40.9 | 42.2 | +3 % / +7 % |

UD-IQ4_XS after a 4K prompt is bimodal with the series (63.5 or 84 tok/s; the table shows the median). Flash-Next keeps most experts in RAM, so its decode depends mostly on the CPU and gains less.

**These speeds depend on the text and the sampling.** The chat rows use greedy decoding and six prompts whose answers are easy to draft. On the same card, engine and model (IQ2_S, stock clocks, medians of three rounds): 146.6 tok/s in that setup, 134.8 with six other prompts, 126.1 with those prompts at temperature 0.6. The comparisons with other cards below use a public benchmark suite with its own prompts, so their figures are lower and must not be mixed with this table. Steps and ranges: `docs/decode-table.md`.

### Editing and quoting: 64-token verify windows (patches 0046-0050)

When an answer copies text from the prompt, the engine now checks up to 64 tokens in one pass with kernels written for gfx906. On Qwen4 IQ2_S, 20 whole-file edits run at **440 tok/s instead of 222** and 19 of the 20 files are identical (the other differs in one place and neither engine made that edit exactly). Python, C++ and JSON edits and quotations gain 2.2-2.3x with identical text; new text keeps its output and speed. On UD-IQ4_XS, with part of the experts on the CPU, the same 20 files go from 200 to **367 tok/s** (16 to 18 of 20 identical to three runs of the previous engine, which matches itself in 15 to 17). Patch 0051 then makes short edits on UD-IQ4_XS 8-30 % faster (JSON 245 -> 319, C++ 288 -> 348 tok/s) with identical text. Details: `docs/report-phase10-gfx906.md`.

The [Qwen4 lookup comparison](docs/qwen4-suffix181.md) replays 95 public files on CPU. With up to seven guesses per round, a longer index cut verification rounds by 10.35% on plain renames. Searching escaped text cut rounds by 65.98% on renames returned as JSON. These are counts with fixed answers. Live speed and answer quality remain unmeasured.

[Resetting the Qwen4 index between prompts](docs/qwen4-reset182.md) took 0.97 ms including insertion of 32,768 code tokens, down from 1.71 ms on one Apple M1 Max CPU thread. Radeon host validation is pending.

### New text in one conversation (patches 0065-0066)

| New text | Before | Now | |
|---|---:|---:|---:|
| Python code | 168 | 192 | +14 % |
| Mathematics | 153 | 182 | +19 % |
| Technical explanation | 152 | 177 | +16 % |
| C++ code | 150 | 170 | +13 % |
| Comparison | 128 | 140 | +9 % |
| Essay | 104 | 120 | +15 % |
| Story | 104 | 118 | +13 % |
| Letter in Spanish | 98 | 108 | +10 % |
| **All eight** | 127.1 | **145.3** | **+14 %** |

Qwen4 IQ2_S community fine-tune on the Radeon VII, tokens per second, medians of three rounds. [Method, model correction and output differences](docs/report-phase13-gfx906.md). These timings do not establish equal answer quality.

### Qwen4 experiments awaiting hardware tests

**1 Jan · Updating Qwen4 safely.** The [three upload fixes](docs/qwen4-promote328.md#combined-build-and-rollback) applied and reversed in all six orders. A partial Linux link found an unresolved call when combining the new CLI object with the old cache object. Rebuild the engine and CLI together. The stable binaries are unchanged.

**1 Jan · Expert uploads during decode.** A [CPU replay](docs/qwen4-promote328.md) found that a later file read can overwrite the source of a pending expert transfer. The optional patch kept all 96 uploads intact across three layer changes and protected deferred batches beyond the 256-buffer reuse threshold. The 320-expert stress case needed 64 additional host buffers. All-resident runs bypass this path.

**1 Jan · Prompt expert transfers.** The [issuer replay](docs/qwen4-issue326.md) reproduced stale data in 24 failed uploads. The optional patch stopped all 114 simulated failures across four modes and passed 16 clean walks. Separate checks cover skipped experts and a delayed staging error. Radeon timing and power remain open.

**1 Jan · Restoring expert weights.** The [VRAM copy test](docs/qwen4-shadow325.md) reproduced three stale restores after incomplete writes. The optional patch rejected eight injected errors and preserved the zero-copy path for unchanged loans.

**31 Dec · Reliable verification records.** The [optional window check](docs/qwen4-windows322.md) rejects failed HIP copies and incomplete output. A CPU fixture reproduced a stale hash and the fix rejected six simulated failures. The planned device comparison crosses the first QSA selection at 2,052 cells.

**31 Dec · CPU and GPU waits.** The [optional verifier observer](docs/qwen4-wait316.md) separates plan publication, staging and response times by layer, width and expert counts. The disabled Linux verifier matched the original object byte for byte. Six synthetic captures passed. Timing on the card remains open.

**31 Dec · Expert reuse in one conversation.** At four positions the Q4_K down change saves [34.95% of modeled wave instructions with eight shared experts and 0.16% with 32 different experts](docs/img/qwen4-probe309.svg). The [synthetic test](docs/qwen4-probe309.md) compares all three projections against the original kernels. [Launch configurations and counts](docs/data/qwen4-probe309.csv) are ready for device checks.

**31 Dec · IQ2_XXS reductions.** [Combining the sign table with a different final sum](docs/qwen4-fold307.md) cuts [wave instructions by 18.8–23.9%](docs/img/qwen4-fold307.svg) per full block. Wait counts drop below the original at all four widths. The CPU replay matched 81,920 outputs per variant before activation. Timing, quality and energy on Radeon VII are pending.

**30 Dec · IQ2_XXS gate and up projections.** The [compact sign table](docs/qwen4-sign305.md) saves 512 bytes of shared memory per block. The [compiled paths](docs/img/qwen4-sign305.svg) use 9.4–16.1% fewer instructions, with extra waits for one and four positions. CPU checks matched all 32,768 grid and sign pairs. Radeon timing is pending.

**30 Dec · IQ4_XS gate and up projections.** The [two weight readers](docs/qwen4-iq299.md) cut weight loads from 192 to 128 per full block. The fused selector gives [7.5–12.2% fewer wave instructions](docs/img/qwen4-iq299.svg) than fold257 across one to four positions at an expert. CPU checks matched 2,031,616 partials. Each lane requests three extra bytes. Timing and energy on Radeon VII are pending.

**30 Dec · Two to four positions at one expert.** The [Q4_K down extension](docs/qwen4-batch298.md) issues [34.9–38.5% fewer wave instructions](docs/img/qwen4-batch298.svg) per full block than the single-position build for these groups. One position stays within 0.2%. CPU replay matched 721,920 outputs. Wider weight reads and a larger kernel make device timing and energy tests important.

**30 Dec · One position at an expert.** The [Q4_K down trial](docs/qwen4-slots291.md) reduces the [compiled path](docs/img/qwen4-slots291.svg) from 4,496 to 2,563 instructions per full block with one position. Two to four positions cost 80 extra instructions. The wider reads request more bytes per lane. CPU replay matched 72,192 outputs. Radeon timing and power remain unmeasured.

**30 Dec · Q4_K down projection.** A separate [wave reduction](docs/qwen4-fold278.md) brings [compiled wait sites](docs/img/qwen4-fold278.svg) from 216 to 133. [Reusing output addresses](docs/qwen4-fold278.md#sharing-output-addresses) brings that count to 109 and adds [eight lane reads per wave](docs/img/qwen4-dest285.svg) even for a single position. CPU checks matched 61,440 reduction outputs and 361,080 destination writes. Device validation is pending.

**30 Dec · Copying activations in groups of three words.** For one 2,048-value row, the [IQ4_XS gate and up kernel](docs/qwen4-rows275.md) issues [three wider reads](docs/img/qwen4-rows275.svg) in place of nine single-word reads. A separate [Q4_K down trial](docs/qwen4-out277.md) covers [one to four 512-value rows](docs/img/qwen4-out277.svg) in one to three wave reads. Both keep the same payload. The device may split the loads, so timing remains open.

**30 Dec · Synchronizing the IQ4_XS experts.** The [gate and up trial](docs/qwen4-barrier274.md) removes one of three block barriers per chunk. [The two builds](docs/img/qwen4-barrier274.svg) differ in where a wait runs. Keeping it outside the loop preserves every other instruction after branch offsets are resolved.

**30 Dec · Dense projections within Qwen4.** [All 24 selectable layouts](docs/qwen4-dense267.md) have fewer [wait instructions](docs/img/qwen4-dense267.svg) and keep their original register counts. CPU replay matched 245,760 outputs. Vector memory waits stayed fixed. The extra arithmetic needs a device test.

**30 Dec · Cross-lane sums in the hyper-connection reader.** The [isolated HIP trial](docs/qwen4-hcf266.md) cuts [wait instructions](docs/img/qwen4-hcf266.svg) from 190 to 86 at four positions while increasing FP32 adds from 145 to 205. The 32 simulated windows matched byte for byte. Device time and energy remain open.

**30 Dec · Q8 output in the hyper-connection reader.** The [new store path](docs/qwen4-hcq262.md) removes one block barrier and reduces [shared memory](docs/img/qwen4-hcq262.svg) from 5,184 to 4,096 bytes at four positions. All 2,560 Q8 blocks matched on CPU. The cost of byte stores on the GPU is still unknown.

**30 Dec · IQ4_XS gate and up projections.** In [the mode 8 trial](docs/qwen4-fold257.md) the compiler combines 60 lane transfers with additions. The [compiled kernel](docs/img/qwen4-fold257.svg) has 288 wait instructions, down from 367. Its register count stays at 79 and it has four more no-ops. CPU replay matched 40,960 output values. The trial is off by default.

**30 Dec · Wide Q5_K and Q8_0 projections.** [Combining scheduling and lane-order reads](docs/qwen4-wide252.md) removes the spills, halves the final shared-memory read instructions and reduces the wait count from 54 to 38 in both kernels. The [chart](docs/img/qwen4-wide252.svg) covers 17–64 positions in one window. The other 17 kernels match the control in the isolated build. Check actual tensor types and dispatch before timing.

**30 Dec · Register spills.** A separate [Q5_K and Q8_0 scheduling change](docs/qwen4-lds243.md#keeping-the-wide-q5_k-and-q8_0-temporaries-in-registers) removes all seven and five vector spills in the two wide kernels that the lane-order trial skips. The compiler emits the same arithmetic and global load counts. Device timing is pending.

**30 Dec · Packed weights in wide windows.** [The alignment check](docs/qwen4-load244.md) reproduced three host alignment faults in extracted Qwen4 code, including Q6_K. A source fix removes the incorrect assumptions. All 19 compiled gfx906 kernels were byte-identical with this compiler. No speed or quality gain is claimed.

**30 Dec · Wide verification windows.** [Sharing partial sums in lane order](docs/qwen4-lds243.md) cuts the number of compiled shared-memory reads from 48 to 24 for six projections at 17–64 positions. The [chart](docs/img/qwen4-lds243.svg) also shows where vector register use improves and where it rises. Each CPU replay checked 1,124,736 FP32 outputs. The two optional builds leave the default unchanged.

**30 Dec · Three-position verification.** The [narrow hyper-connection reader](docs/qwen4-hc235.md) can skip the repeated last row. That removes 25% of projection products inside one eligible read. The [chart](docs/img/qwen4-hc235.svg) compares work and compiled resources. All 153,744 simulated FP32 outputs matched. Device speed and quality remain unmeasured.

**30 Dec · Temporary storage on one or more cards.** A [CPU replay of Strata's HIP dispatch](docs/qwen4-pools234.md) reproduced scratch reuse between independent streams and across devices. The optional fix kept all 52 kernels byte-identical. With 64-position capacity it reserves 3 MiB extra per device for wide windows. Live quality and timing are pending.

**30 Dec · Register use in the three-row projection.** [Splitting each block between two lanes](docs/qwen4-mixed216.md#splitting-a-weight-block-between-two-lanes) cuts the compiled vector register count from 112 to 47 per thread. The [comparison](docs/img/qwen4-half221.svg) also shows twice as many waves and extra scale loads. Both versions matched the same CPU reference. Only a hardware test can rank them.

**30 Dec · Three-row MTP projection.** The [mixed reduction trial](docs/qwen4-mixed216.md) keeps the two original summation orders in a single pass through the weights. All 24,576 CPU outputs matched at four graph capacities. A deliberately reordered scale product changed 809 outputs. The [resource chart](docs/img/qwen4-mixed216.svg) shows the lower logical reads and the higher register count. Device timing is pending.

**29 Dec · Four-row MTP projection.** The [one-pass Q8_0 projection](docs/qwen4-fc210.md) halves logical weight reads from 8.50 to 4.25 MiB. Its kernel uses 127 vector registers per thread, up from 63. [Sharing inputs between two output rows](docs/qwen4-fc210.md#sharing-activations-in-the-same-projection) brings that down to 62 or 82 while keeping one pass. The [comparison](docs/img/qwen4-wave212.svg) shows the tradeoff in memory wait instructions. CPU results match at three graph capacities. The effect on decode and energy remains open.

**29 Dec · Draft inputs.** [Sizing each copy separately](docs/qwen4-mapped205.md) reduces a full four-row launch from [224 to 36 blocks](docs/img/qwen4-mapped205.svg). The CPU replay matched all 16,806,064 words and confirmed that the compact grid avoids 20 duplicate writes per full window. The residual still moves the same number of bytes.

**29 Dec · Reusing projection weights.** In a single Qwen4-35B-A3B session, [pairing positions](docs/qwen4-odd201.md) reduces the down and injection blocks from 165 to 99 at five positions and from 231 to 132 at seven. The [grid diagram](docs/img/qwen4-odd201.svg) includes the unchanged stages. Eight CPU comparisons matched. Dynamic shared memory rises from 10 to 16 KiB per block. Four-position windows use the original path.

**29 Dec · Invalid router input.** In [180 CPU reproductions](docs/qwen4-finite196.md), a malformed row reused old expert IDs and the all-resident verifier accepted the resulting plan. An isolated fix rejected all 180, preserved 258 controls and passed the Linux compile checks. The frequency of this fault in live traffic is unknown. The patch is disabled by default.

**29 Dec · Expert selection.** [Combining routing and planning for one position](docs/qwen4-single189.md) removes one launch per eligible layer. The [32 and 64 lane selectors](docs/qwen4-select194.md) and [DPP variants](docs/gfx906-dpp195.md) matched the original in 2,304 simulated positions. With DPP and 32 lanes, [compiler counts](docs/img/gfx906-dpp195.svg) fell from 81 to 45 wait sites for selection and from 102 to 63 with planning. Timing and energy are pending.

**29 Dec · Qwen4 experts.** The [staged expert test](docs/qwen4-staged154.md) reduces the launch grid from 1,536 to 768 blocks across two kernels at four positions for the partially resident UD-IQ4_XS model. All 9,071 CPU plans preserved the active work. The compiled device code was identical. Hardware timing is pending.

**29 Dec · Qwen4 vocabulary head.** Two independent trials keep the original Q6_K weights. [Sharing high bits](docs/qwen4-head.md) avoids a second 397.85 MiB copy. [Splitting the reduction between two rows](docs/qwen4-pair163.md) halves the exchange instructions for 1–6 columns. At four columns the [revised schedule](docs/img/qwen4-pair163.svg) cuts the number of wait instructions on the full path from 133 to 30. Both versions issue 16 full vector memory waits. All 993,670 and 42,735 synthetic outputs respectively matched. [Alignment-safe reads](docs/qwen4-pair163.md#experiment-173--read-packed-records-as-bytes) preserved all 2,158 device bodies. Hardware timing and energy remain unmeasured.

**29 Dec · Qwen4 offline tests.** [Four full HIP builds of the narrow kernels](docs/qwen4-hip.md) confirmed that [the three-column candidate](docs/qwen4-offline.md) cuts static dot instructions by 25% on matching shapes. In a separate four-column Q4_K case, the compiler reported 114 vector registers instead of 128 and zero spills. The [alignment fix](docs/qwen4-alignment.md) changed instruction bytes only for IQ4_XS. The [earlier Q6_K layout experiment](docs/qwen4-q6.md) added wait sites in 19 of 24 compiler probes. These experiments are separate from the hardware table above.

### Several agents at once (patch 0067, off by default)

| Agents | Total, tok/s | | Median wait | Worst wait | Per agent, wait included | Worst wait, first turn |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 127 -> **172** | +35 % | 2.2 -> 1.5 s | 3.8 -> **1.7 s** | 33 -> 44 | 8.0 -> 3.6 s |
| 8 | 131 -> **184** | +41 % | 4.2 -> 2.6 s | 7.7 -> **3.0 s** | 17 -> 24 | 16.3 -> 5.4 s |
| 16 | 156 -> **254** | +63 % | 8.2 -> 5.3 s | 16.4 -> **6.1 s** | 10 -> 16 | 34.5 -> 10.2 s |

Agents with 4500 shared tokens and about 500 new ones per turn; Qwen4 IQ2_S on the Radeon VII, medians of three rounds. Settings, output checks and limits: `docs/report-phase14-gfx906.md`.

### Several conversations at once (patches 0062-0063)

| Users | Total before | Total now | | All generating, before -> now | Per user | Worst time to first token |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 144 | **190** | +31 % | 175 -> 223 | 40 -> 53 | 1.5 -> 1.0 s |
| 8 | 154 | **217** | +41 % | 191 -> 260 | 22 -> 30 | 3.2 -> 1.9 s |
| 16 | 194 | **322** | +66 % | 262 -> 428 | 14 -> 24 | 6.8 -> 3.9 s |

Qwen4 IQ2_S on the Radeon VII, tokens per second, new prompts, medians of three rounds. Details and limits: `docs/report-phase12-gfx906.md`.

### Prompt processing with and without this work (Radeon VII, one session)

Same three arms, 2048-token chunks, median of two interleaved runs, tokens per second.

| Model | Prompt | Image | Series | Series + overdrive | Speed-up |
|---|---|---:|---:|---:|---|
| Qwen4-35B-A3B UD-IQ4_XS | 512 | 208 | 582 | 597 | 2.80x / 2.87x |
| Qwen4-35B-A3B UD-IQ4_XS | 4K | 507 | 1274 | 1346 | 2.51x / 2.65x |
| Qwen4-35B-A3B UD-IQ4_XS | 32K | 500 | 1226 | 1291 | 2.45x / 2.58x |
| Qwen4-35B-A3B GSQ-RCO IQ2_S | 512 | 201 | 570 | 598 | 2.84x / 2.98x |
| Qwen4-35B-A3B GSQ-RCO IQ2_S | 4K | 497 | 1186 | 1256 | 2.38x / 2.53x |
| Qwen4-35B-A3B GSQ-RCO IQ2_S | 32K | 490 | 1179 | 1252 | 2.40x / 2.55x |

These tables use patches 0001-0037. Patches 0038-0045 came later: one run per build in the server protocol gives, at 512 / 4K / 32K tokens, IQ2_S 511 / 1474 / 1565 -> 585 / 1722 / 1773 and UD-IQ4_XS 537 / 1483 / 1505 -> 591 / 1688 / 1658 tok/s.

### Output, quality and concurrency (Qwen4)

- Decode kernel changes are bit-for-bit identical to the image (window hashes). The prompt paths that are not bitwise (int8 experts, W8A8 GEMM, tiled attention, CPU share) each have a switch.
- Quality with those paths on (measured on the phase 6 build, small sets): long-document QA 20/20 with KL inside the image's own run-to-run noise, GSM8K 0.95, HumanEval 0.927.
- 8 concurrent chats on IQ2_S (`"parallel": 8`): 163 tok/s aggregate.

### Against one RTX 3060 12 GB (Qwen3.8-Flash-Next Q2_0, the published single-3060 Strata protocol)

| Tokens per second, prompt length | 512 | 4K | 32K |
|---|---:|---:|---:|
| Decode, Radeon VII, patches 0001-0045 | 53.3 | 53.2 | 50.3 |
| Decode, RTX 3060 | 44.6 | 42.9 | 41.8 |
| Prompt, Radeon VII, patches 0001-0045 | **393** | **1002** | **1086** |
| Prompt, Radeon VII, patches 0001-0037 | 278 | 832 | 942 |
| Prompt, Radeon VII, community image (earlier session) | 154 | 497 | 533 |
| Prompt, RTX 3060 | 418 | 882 | 981 |

Medians of five interleaved server runs at stock clocks. Against the RTX 3060, decode is 1.20x / 1.24x / 1.20x and prompt speed 0.94x / 1.14x / 1.11x: ahead at 4K and 32K, still behind at 512 tokens. The RTX 3060 figures are the published community run (engine 0.1.41, October 2026; Core i7-12700, DDR4-3200, PCIe 4.0, Windows). The Radeon table uses a fine-tuned derivative of the model.

In two of the five runs of the new build the engine's start-up trial chose its slower expert-swapping mode and decode fell to 46-51 tok/s. Both sessions started just as another job on the machine ended, and a repeat on a quiet machine did not show it, but the cause is not proven. All ten runs are in `docs/data/flash-q20-3060-protocol-2026-12-22.tsv`.

**Repeated with the original file** (same model file as the published run, checked by hash, same launch arguments; Radeon median and range of three server starts):

| Tokens per second | RTX 3060 | Radeon VII | Difference |
|---|---:|---:|---:|
| Prompt, 512 tokens | 418 | 411 (406-420) | -2 % |
| Prompt, 4K tokens | 882 | 1001 (1001-1001) | +13 % |
| Prompt, 32K tokens | 981 | 1083 (1082-1084) | +10 % |
| Decode after 512 / 4K / 32K | 44.6 / 42.9 / 41.8 | 53.5 / 52.9 / 49.1 | +20 / +23 / +17 % |

The RTX 3060 ran an engine from October (0.1.41), ours is 0.1.80 with this repository's patches, so this compares two published setups, not only two cards.

### Against one RTX 3090 24 GB (Qwen3.8-Flash-Next UD-Q4_K_XL, same files and benchmark)

| Tokens per second | RTX 3090 | Radeon VII, same settings (two starts) | Radeon / RTX 3090 | Radeon VII, all experts in RAM (not like for like) |
|---|---:|---:|---:|---:|
| Decode, short prompt | 68.7 | 22.1 / 22.4 | 0.32x | 28.3 |
| Decode after 4K tokens | 65.5 | 20.6 / 21.7 | 0.32x | 26.0 |
| Decode after 16K tokens | 64.8 | 20.7 / 21.9 | 0.33x | 28.1 |
| Prompt, 4K tokens | 1384 | 441 / 431 | 0.32x | 541 |
| Prompt, 16K tokens | 2899 | 699 / 694 | 0.24x | 1024 |

The RTX 3090 is about three times as fast here. The experts of this model take 72 GiB and the Radeon VII holds 8.4 GiB of them, so most of the work falls on the CPU, the RAM and PCIe 3.0. The last column (median of three starts, `--resident-budget-gib 80`, `STRATA_SSD_GBPS=1.6`) is the better setting for a machine with enough RAM.

- Same: the published model files (checked by hash), engine arguments, requests and sampling of the community run of 2026-11-20.
- Different: host (Threadripper PRO 3945WX there), engine version (0.1.63 there), and the RTX 3090 used a learned expert profile that was not published; ours is the stock one.
- Correction (2026-12-24): this table first showed three starts. In one of them a container memory limit made the engine lower its RAM budget and prompt chunk, so it was not like for like and is left out.

### Against one RTX 3060 12 GB (Qwen4-35B-A3B GSQ-RCO IQ2_S, same quantization and benchmark suite)

| Measure | RTX 3060 | Radeon VII through 0050 | Radeon VII through 0061 | 0061 vs RTX 3060 |
|---|---:|---:|---:|---:|
| Chat decode, tok/s | 121.5 | 115.4 | 114.9 | -5.4 % |
| Agent session decode, tok/s | 113.6 | 109.2 | 108.6 | -4.4 % |
| Prompt, 4K tokens, tok/s | 2357 | 1686.0 | 2481.5 | +5.3 % |
| Prompt, 16K tokens, tok/s | 2466 | 1834.1 | 2579.3 | +4.6 % |

**Rerun (2026-12-25).** The Radeon reads prompts faster than the published RTX 3060 result but trails it in decode. On the Radeon alone, prompt speed rose 47.2 % at 4K and 40.6 % at 16K. Median agent time to first token fell from 2.19 to 1.51 s; chat stayed near 0.32 s.

[Six starts](docs/data/qwen4-iq2s-suite.csv), alternating base (0050) and p5 (0061) on the official pack with `strata_bench.py` from PR 8211, DFlash2, 262144 context and 4096 resident cells. Figures are medians of three suite medians per engine. One agent request returned no token in base start 3 and another in p5 start 2. Both starts are included; rates describe measured turns, not a clean reliability pass.

The earlier +9 % and +6 % claims remain withdrawn. Those runs used a community fine-tune, MTP, different context settings and a different benchmark. See the [original Radeon-only A/B](docs/report-phase11-gfx906.md).

- Source: [vmsysadm's test](https://github.com/Niko1221/Strata/pull/8211#issuecomment-7464478375) of an experimental NVIDIA-tuned Strata branch (pull request 8211, not merged as such), so each card runs an engine tuned for it.
- Both use the DFlash2 drafter and a 256K context. The RTX 3060 host is faster (Ryzen 9 7950X, PCIe 4.0).
- The published test does not state the PLE table type, the draft length or the file revision; we assumed IQ4_NL, 6 and the revision current on its date.

### Against one RTX 3060 12 GB (Qwen4-35B-A3B UD-Q4_K_XL, same quantization and benchmark suite)

| Measure | RTX 3060 | Radeon VII | Reading |
|---|---:|---:|---|
| Chat decode, tok/s | 88.2 | 87.1 (85.9-88.9) | tie |
| Agent session decode, tok/s | 94.2 | 95.0 (91.9-97.7) | tie |
| Prompt, 4K tokens, tok/s | 2201 | 1563 (1558-1565) | RTX 3060 1.41x faster |
| Prompt, 16K tokens, tok/s | 2312 | 1666 (1663-1666) | RTX 3060 1.39x faster |

Same source and host as above. The RTX 3060 used a learned expert profile, ours a uniform one; the Radeon VII holds 5877 experts in VRAM, the RTX 3060 3499. The draft length, prefill setting and file revision are not stated there; we assumed 6, `auto` and the revision of that date. Radeon figures: median and range of three server starts.

### Against one RTX 3060 12 GB (Qwen4-35B-A3B GSQ-RCO IQ3_XXS, same quantization and benchmark suite)

| Tokens per second | RTX 3060, DFlash2 | Radeon VII, DFlash2 | RTX 3060, MTP | Radeon VII, MTP |
|---|---:|---:|---:|---:|
| Chat decode | 112.5 | 101.3 (99.9-103.8) | 109.2 | 97.7 (97.2-101.3) |
| Agent session decode | 118.1 | 102.6 (96.3-103.9) | 110.1 | 109.8 (105.7-110.0) |
| Prompt, 4K tokens | 2431 | 1685 (1679-1692) | 2406 | 1717 (1698-1718) |
| Prompt, 16K tokens | 2475 | 1837 (1829-1838) | 2433 | 1833 (1824-1836) |

The RTX 3060 wins here: decode is 10-13 % faster there (a tie for agent sessions with MTP) and prompts are 1.33-1.44 times as fast. Its engine checked up to 64 tokens per pass; ours, with patches 0001-0045, 8 or 12. Same host and assumptions as above ([source](https://github.com/Niko1221/Strata/pull/8211#issuecomment-7470498538)); median and range of three server starts.

### Against our own RTX 3090 24 GB (Qwen3.8-Flash-Next IQ3_S, same virtual machine and settings)

| Tokens per second | RTX 3090 | Radeon VII | Radeon / RTX 3090 |
|---|---:|---:|---:|
| Decode, one request | 100.5 (97.2-102.3) | 39.5 (39.3-40.9) | 0.39x |
| Prompt, 4K tokens | 939 (929-945) | 785 (776-817) | 0.84x |
| Prompt, 32K tokens | 2619 (2596-2646) | 946 (944-947) | 0.36x |

Same host, drafter file, expert profile, context and client. Different: the RTX 3090 ran Strata engine 0.1.59, ours is 0.1.80 with patches 0001-0045, and the hash of the model file used on the RTX 3090 could not be checked any more. Ten runs there, three server starts here.

Raw figures and the settings read back from the engine logs: `docs/data/matched/`.

### Rule for comparisons with other cards

A row compares two cards only if the model, the quantization and the protocol are the same; the host differs unless it says otherwise. An earlier version of this page (2026-12-22, for about an hour) had an RTX 3090 table that mixed quantizations and checkpoints, and a llama.cpp row that set Qwen4 on the Radeon against published RTX 3060 runs of Qwen3.6. Both are withdrawn. More matched pairs are being measured.

### Against one RTX 3090 24 GB (Qwen4-35B-A3B UD-Q4_K_XL, same quantization and benchmark suite)

| Measure | RTX 3090 | Radeon VII | Radeon / RTX 3090 |
|---|---:|---:|---:|
| Chat decode, tok/s | 165.0 | 84.9 (80.9-85.6) | 0.51x |
| Agent session decode, tok/s | 161.9 | 96.3 (96.1-96.6) | 0.59x |
| Prompt, 4K tokens, tok/s | 3216 | 1554 (1540-1559) | 0.48x |
| Prompt, 16K tokens, tok/s | 3730 | 1643 (1639-1647) | 0.44x |

The RTX 3090 is about twice as fast on this model. It holds 8056 of the 10 240 experts in VRAM, the Radeon VII 4394; the rest are computed on the CPU.

- Same: `strata_bench.py` suite and document corpus, engine arguments (1M context, int8 KV, MTP `--spec 2`), MTP file.
- Different: the RTX 3090 figures are the published Strata community run of 2026-12-04 (Ryzen 5 9600X, PCIe 4.0, engine 0.1.73, 280 W); ours use a Xeon E5-2697 v4, PCIe 3.0 and engine 0.1.80 with patches 0001-0045 at stock clocks. Our first model shard is the upload of 2026-12-07, which upstream states has the same layers.
- Radeon figures are the median and range of three server starts with three suite runs each.

**Correction (2026-12-22).** Until patch 0034, an image built from scratch with `docker/strata-gfx906/build.sh` compiled the Qwen4 engine without its optimized paths because of a CMake configure-order bug: Qwen4 prompt speed was about half of what the series gives (decode kernels were unaffected, two decode switches were off). Results published here before that date came from incrementally rebuilt binaries, which did not have the bug; the three-arm tables above use from-scratch builds. Rebuild with the current series; a correct engine prints "11 exact speed switches" at start-up. Details: `docs/report-phase8-gfx906.md`.

### llama.cpp (HIP, `engines/llama.cpp/patches`)

| Qwen4-35B-A3B | master | With the patches |
|---|---:|---:|
| IQ2-class GGUF in VRAM, chat with MTP (Radeon VII) | 61.6-66.9 tok/s | 71.7-76.4 tok/s |
| UD-Q4_K_XL, experts partly on the CPU, MTP | not measured | 42-47 tok/s |

`test-backend-ops` passes on HIP (19 743 cases) and on Vulkan with the one-line fix in `engines/llama.cpp/vulkan/`.

### DeepSeek-V4.1-Flash-1214 (Radeon VII)

The newest DeepSeek V4.1 Flash checkpoint (December 14), in a mixed 1- to 2-bit GGUF (Mix-128G, 225 GB on disk with its Engram table). About 100 GB of experts stay in system RAM and are computed on the CPU. Upstream Strata removed its DeepSeek engine; `engines/strata-dsv41` recovers it for gfx906. Tokens per second, interleaved runs, median and range.

| Measure | Runs per arm | Engine port | + int8 prompt sets | + overdrive |
|---|---:|---:|---:|---:|
| Decode, 256 tokens after a 28-token prompt | 3 | 12.5 (12.0-12.5) | 11.7 (10.3-12.5) | 11.8 (9.6-12.6) |
| Prompt, 4K tokens | 3 | 95.9 (95.5-96.7) | 129.8 (129.3-151.0) | 155.6 (152.3-156.5) |
| Prompt, 30K tokens | 2 | 178.3 (172.7-183.9) | 256.7 (251.3-262.1) | 245.9 (240.9-251.0) |

- llama.cpp HIP on the same model and card with `--cpu-moe` (its own server harness, an earlier session): 6.4 tok/s decode, 146 tok/s for a 4K prompt.
- In the initial Strata experiment, decode was limited by the CPU (about 52 ms per token there against 6 ms on the GPU), so neither the GPU patch nor the overdrive point changes it: the three arms differ by less than their spread.

**Faster CPU experts (patches dsv41-0003 to -0007).** New AVX2 kernels and a lossless recoding of the hottest experts in spare RAM. Same 256 forced tokens in every run, stock clocks, medians of three; the last column is free greedy decode of three prompts outside the routing profile, two runs each:

| Decode, tok/s | Benchmark prompt | Other prompts |
|---|---:|---:|
| Before | 12.3 | 12.3-13.8 |
| New CPU kernels | 15.7 | not measured |
| + recoded copies (default) | **17.6** | **17.2-18.4** |

**Stalls explained and fixed (2026-12-24).** The speeds of 2026-12-22 did not repeat the next night. The driver's own counter shows why: the kernel moves host pages that the GPU has mapped, and the driver then evicts the GPU queues for seconds at a time. The recoded copies leave little free RAM, which makes it worse. Two environment variables for the engine's process stop it:

```sh
HSA_USERPTR_FOR_PAGED_MEM=0 HSA_USE_SVM=0
```

| DeepSeek 1214 Mix-128G, 6 interleaved runs each | Decode, tok/s, median (range) | Slowest token | GPU queues evicted, per run |
|---|---:|---:|---:|
| Without patches 0003-0007 | 12.3 (11.8-12.3) | 113-856 ms | 14.8-41.9 s |
| Patches 0003-0007 | 16.7 (13.6-17.3) | 76-2713 ms | 25.3-54.2 s |
| + `HSA_USERPTR_FOR_PAGED_MEM=0` | 16.8 (16.4-17.2) | 80-181 ms | 1.9-9.6 s |
| + `HSA_USERPTR_FOR_PAGED_MEM=0 HSA_USE_SVM=0` | **17.2 (17.1-17.4)** | 75-98 ms | 0.0-0.0 s |

Patch 0008 applies both flags before ROCm starts. A [separate batch](docs/data/dsv41-1214-evictions-2026-12-24.tsv) gave **17.46 tok/s** (17.45–17.52, three runs, zero evictions). The two batches test the same fix. After a 30K prompt, three pairs gave 9.3 tok/s without patches 0003–0008 and 13.8 with them.

Patch 0009 limits how long the prompt dominates the GPU expert cache. [Questions after 2K tokens](docs/data/dsv41-1214-sessions-2026-12-24.tsv) improved from 13.2 to 15.6 tok/s. Answers about a 4K document lost about 4%. Fresh questions measured 15.0–15.8.

The [CPU quality checks](docs/report-dsv41-cpu-lane.md#quality) matched 256 greedy tokens on each of three prompts. Decode perplexity was 14.9447 before and after. Some forced timing runs had different output hashes. The copies used about 44 GB of spare RAM here. The quality checks apply to these Strata experiments only.

- The int8 prompt sets add 35 % at 4K and 44 % at 30K. Overdrive shows no gain at 30K, and the 4K runs are too scattered to quote one.
- Quality of the int8 path: perplexity 9.75 against 9.81, top-1 agreement inside the FP32 path's own run-to-run noise.

Another engine, Project Maya, runs this checkpoint on gfx906 without patches. With its Maya-XS quantization and the DSpark drafter its short benchmark decodes at 13.3 tok/s as shipped and 19.8-20.9 with switches it leaves off on AMD, 62-65 % of the published run of the same benchmark on an RTX 5070 (32.0; our runs use another file's Engram tables). See [benchmark settings](docs/report-maya-gfx906.md) and [live agent checks](docs/report-maya-gfx906.md#live-tools-and-resumed-generation).

Raw data: `docs/data/dsv41-1214-table-2026-12-22.tsv`; analysis: `docs/report-dsv41-gfx906.md`.

### GPU energy on the Radeon VII

**DeepSeek 1214, A1 repeat.** The GPU sensor averaged 140.3 W after the first token across requests 3–18. Together those requests consumed 20.73 Wh including first-token waits. Measurement started during request 2, so full task energy is unknown. [Scope and method](docs/report-maya-gfx906.md#gpu-energy).

#### Qwen4 IQ2_S, board power

| Setting | Decode | Power | Tokens per joule |
|---|---:|---:|---:|
| Defaults | 113 tok/s | 188 W | 0.60 |
| sclk 1683 MHz, mclk 1000 MHz, 190 W cap | 108 tok/s | 151 W | 0.71 |
| 4 concurrent chats, same clocks | 146 tok/s aggregate | - | 1.14 |

On Flash-Next Q2_0 (0001-0019 build) the Radeon VII decodes at 0.32-0.46 tok/J against at least 0.30 for the published RTX 3060 run of the same quantization; at that time the RTX 3060 was about twice as efficient at prompt processing.

### Overdrive (Radeon VII)

A validated point (1900 MHz shader clock, 1200 MHz memory clock, 1130 mV) adds about 6 % to decode and prompt speed for about 14 % more board power: Qwen4 IQ2_S 140.3 -> 148.9 tok/s, 32K prompt 1148 -> 1225 tok/s. Every point is gated on bit-identical engine output and a VRAM pattern test under a hot prefill load; failing points are silent (same exit code, different hash). Details and the voltage edges: `docs/report-overdrive.md`.

### What the hardware cannot do

- No matrix cores, BF16 or FP8. The own int8 GEMM reaches 38 TOPS; an RTX 3060 has about 100. Careful scheduling still puts long prompts ahead of the published RTX 3060 run on Flash-Next Q2_0.
- Decode is at 20-30 % of the bandwidth ceiling. The remaining time is inside the expert kernels (instruction-bound), not in launches or paging; nine bitwise rewrites did not beat the current kernel (`docs/report-decode-kernels.md`). The realistic headroom is 1.5-2x on that phase, not orders of magnitude.

## Quick start

1. Host: `host/proxmox/README.md` to pass the card through to a Linux VM, or bare metal with the in-kernel `amdgpu` driver.
2. Build the engine image: `docker/strata-gfx906/build.sh` (about 20 minutes with 8 jobs).
3. Validate the card and the stack: `host/validate-radeon-vii.sh` (every gfx906 card).
4. Serve: `serve/README.md` (systemd + Docker, OpenAI API).
5. Benchmark and check output parity: `bench/README.md`.

To skip the build, take the prebuilt engines from the [releases](https://github.com/labteral/gfx906-stack/releases) (`engines/README.md`).

## Use it as an agent skill

`skills/gfx906/` is a skill for coding agents (Claude Code and other agents that read `SKILL.md`). With it, an agent on a machine with one of these cards knows how to validate it, pick and build the engine, apply the patch series, serve a model and run measured A/B optimizations, and it knows what was already tried and did not help.

```sh
git clone https://github.com/labteral/gfx906-stack
mkdir -p ~/.claude/skills
cp -r gfx906-stack/skills/gfx906 ~/.claude/skills/
```

Then ask, for example: "I have a Radeon VII; set up Qwen4-35B-A3B and make it as fast as possible."

## Layout

| Directory | Contents |
|---|---|
| `engines/strata/` | 67 patches on the pinned Strata commit, one change each, with its measurement and parity status (`engines/strata/README.md`) |
| `engines/llama.cpp/` | Rows-per-wavefront MMVQ for MoE experts on GCN, test cases, a Vulkan fix, PR and issue drafts |
| `engines/strata-dsv41/` | The DeepSeek V4.1 engine built for gfx906, int8 prompt kernels and faster AVX2 CPU experts |
| `docker/` | Reproducible Strata image: pinned upstream + patch series + strata-dsv41 |
| `serve/` | Production service (systemd + Docker) and a wrapper to run benchmarks on a card that is serving |
| `host/` | Proxmox passthrough (vfio, vendor-reset, boot framebuffer) and card validation |
| `rocm/` | Target-ID tools: `sramecc+` / `sramecc-` scan, retarget, rocBLAS rebuild for gfx906 |
| `bench/` | A/B harness, parity tools, long-document quality probe, serving and energy sweeps, overdrive sweep with a bitwise gate, microbenchmarks |
| `profiling/` | A rocprofv3 recipe that works with Strata, a minimal deadlock reproducer, a bug report draft |
| `ci/` | Nightly tests on the real card: HIP and Vulkan correctness, Strata output parity, GPU health, performance |
| `skills/gfx906/` | The agent skill |
| `docs/` | Reports (`docs/README.md` is the index) |
| [`tools/package-maya.sh`](engines/maya/README.md) | Builds a standalone Maya DS4 HIP candidate from pinned sources and checks the archive |
| `tools/package-engines.sh` | Packs the engines of a built image for a release |
| `tools/charts.py` | Draws the README charts from `docs/data/` |
| `tools/check.sh` | Checks that need no GPU: script syntax, patch files, privacy patterns, and that every series applies on its pinned upstream commit (run by GitHub Actions) |

## Way of working

- No diverging forks: patches on a pinned upstream commit. On a version bump the series is rebased and accepted patches are dropped.
- Every change is measured with interleaved A/B runs and checked for output parity; anything not bitwise gets a switch and a quality check.
- Every accepted improvement adds a milestone to `docs/data/milestones.tsv` and redraws the charts.
- Negative results are written down (`skills/gfx906/references/levers.md`), so nobody repeats them.
- Nothing has been sent upstream yet; PR and issue drafts are kept next to the patches.

## License

MIT (see `LICENSE`). Patches under `engines/` modify third-party projects and follow their licenses.
