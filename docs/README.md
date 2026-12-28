# Reports

Read in this order for the full story; each report states its method, repetitions and what was not verified.

## Start here

- [DeepSeek 1214 progress through 28 Dec](img/milestones-deepseek-decode.svg) · [Results and sources](decode-table.md#later-deepseek-measurements) · [Live sessions including failures](report-maya-gfx906.md#session-log) · [Per-turn rates](report-maya-gfx906.md#decode-by-turn) · [Date replay](report-maya-gfx906.md#frozen-date-replay). The next target is 30 tok/s on each task with quality checks. The stretch goal is 50.

- [Decode and prompt speed with and without this work](decode-table.md): one session, three arms (community image, patch series, patch series + overdrive), four models.

## Platform

- [Platform](report-stack.md): target-ID compatibility (`sramecc+` / `sramecc-`), the Radeon VII on real hardware, CI, rocprofv3, driver notes.
- [Overdrive](report-overdrive.md): clock and voltage points on a Radeon VII validated with a bitwise gate, voltage edges under decode and hot prefill loads.
- [Serving and energy](report-serving-power.md): tokens per joule against power cap and clocks, concurrency with Strata batch slots and llama.cpp `-np`.

## Strata

- [Qwen4-35B-A3B on a Radeon Pro VII](report-qwen4-gfx906.md): first profile, roofline and patches 0001-0007.
- [Phase 0](report-phase0-flash-deepseek.md): baselines for Qwen3.8-Flash-Next and DeepSeek V4.1 Flash; the DeepSeek engine recovered for gfx906.
- [Phase 1](report-phase1-gfx906.md): patches 0008-0011, Qwen4 variants that fit in 16 GB, the single-RTX-3060 protocol, system knobs.
- [Phase 2](report-phase2-gfx906.md): patches 0012-0015 (Q6_K and Q5_K head kernels, IQ2_XXS experts, long-prompt GEMMs), DFlash2 diagnosis.
- [Phase 3](report-phase3-gfx906.md): patches 0016-0018 (int8 prefill for experts, QSA defaults), CPU pool analysis.
- [Phase 4](report-phase4-gfx906.md): patches 0019-0020 (prefill CPU share), long-document quality check, Radeon VII against Radeon Pro VII.
- [Decode kernel fusion](report-decode-fusion.md): 1249 -> 784 graph nodes per verify window, bitwise.
- [Prefill GEMM](report-prefill-gemm.md): own FP16 `v_dot2` and W8A8 `v_dot4` GEMMs, tiled QSA attention.
- [Phase 5](report-phase5-gfx906.md): integration of the two series above as patches 0021-0029.
- [Phase 6](report-phase6-gfx906.md): patches 0030-0033, W8A8 and tiled attention by default, quality checks.
- [Phase 7](report-phase7-gfx906.md): real decode profile with the fixed rocprofiler-sdk (GPU busy 84 %, per-stage shares), speculation sweep, MTP drafter experiments.
- [DeepSeek V4.1 Flash on a Radeon VII](report-dsv41-gfx906.md): baselines, where the time goes, int8 prompt sets (+36-42 % prompt speed).
- [Phase 8](report-phase8-gfx906.md): a configure-order bug that made from-scratch builds slower (fixed by 0034), W8A8 at two waves per SIMD, Flash-Next short prompts (patches 0034-0037).
- [Phase 14](report-phase14-gfx906.md): several agents read together, 16 agents 156 -> 254 tok/s in total (patch 0067, option).
- [Phase 13](report-phase13-gfx906.md): new text in one conversation 127 -> 145 tok/s on Qwen4 IQ2_S (patches 0064-0066).
- [Phase 12](report-phase12-gfx906.md): several conversations at once, 16 users 194 -> 322 tok/s in total (patches 0062-0063).
- [Phase 11](report-phase11-gfx906.md): Qwen4 prompts at 16K 1848 -> 2604 tok/s on IQ2_S and 1719 -> 2522 on UD-IQ4_XS (patches 0052-0061).
- [Phase 10](report-phase10-gfx906.md): 64-token verify windows; file edits on Qwen4 IQ2_S at twice the speed (patches 0046-0050).
- [Phase 9](report-phase9-gfx906.md): prompt scheduling, copies and GDN (patches 0038-0045); Flash-Next prompts pass a single RTX 3060 at 4K and 32K.
- [Project Maya on a Radeon VII](report-maya-gfx906.md) · DeepSeek V4.1 Flash 1214 with DSpark. [Live tools](report-maya-gfx906.md#live-tools-and-resumed-generation) cleared 20 tok/s with live validation in 11 of 28 general agent sessions and 4 of 9 coding sessions.
- [DeepSeek decode on the CPU](report-dsv41-cpu-lane.md): AVX2 kernels for 1-bit experts and lossless recoded copies, 12.3 tok/s initially, 17.2 with ROCm flags and 17.46 with patch 0008 in a separate batch.
- [Decode kernels](report-decode-kernels.md): multi-column IQ4_XS GEMV; nine grouped-expert kernel designs that did not win; memory-layout microbenchmark.

## llama.cpp

- [llama.cpp on gfx906](report-llamacpp.md): HIP against Vulkan, the rows-per-wavefront MMVQ series, single-RTX-3060 references, prefill analysis, the Vulkan batch-stride bug.
