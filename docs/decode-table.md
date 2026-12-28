---
title: "Decode speed with and without this repository's work"
date: "2026-12-22"
lang: en
---

> [DeepSeek progress through 28 Dec](img/milestones-deepseek-decode.svg) · [Strata stability tests](report-dsv41-cpu-lane.md) · [Maya agent and coding results](report-maya-gfx906.md#live-tools-and-resumed-generation). The Mix-128G measurements here use a different protocol from Maya-XS with live tools.

# Decode before and after, one session

One Radeon VII (gfx906, 16 GB HBM2) in a Proxmox VM, Xeon E5-2697 v4 (15 cores for the VM), PCIe 3.0. All runs on 2026-12-22 in one session, three interleaved repetitions per arm (A B C, A B C, A B C); cells are the median with the range in parentheses, in tokens per second.

- **Community image:** `mixa3607/strata-gfx906:v0.2.31-rocm-10.1` as shipped (Strata engine 0.1.80 built for gfx906, no patches from this repository).
- **Patch series:** the same Strata commit with `engines/strata/patches` 0001-0037, built from scratch, stock clocks (1801 MHz shader, 1000 MHz memory, 1110 mV).
- **Patch series + overdrive:** the same binary with the validated overdrive point (1900 MHz, 1200 MHz, 1130 mV; `docs/report-overdrive.md`).

| Model | Harness | Community image | Patch series | Patch series + overdrive | Gain |
|---|---|---:|---:|---:|---|
| Qwen4-35B-A3B UD-IQ4_XS | bench: 62-token prompt, 256 tokens | 85.7 (85.7-86.3) | 113.1 (112.5-113.7) | 118.3 (117.4-118.6) | x1.32 / x1.38 with overdrive |
| Qwen4-35B-A3B UD-IQ4_XS | bench: 4K-token prompt, 256 tokens | 36.7 (36.6-36.8) | 83.8 (63.5-84.3) | 87.4 (66.8-87.7) | x2.29 / x2.38 with overdrive |
| Qwen4-35B-A3B UD-IQ4_XS | server: 6 chats x 512 tokens (median request) | 96.2 (95.0-98.0) | 123.5 (121.1-124.0) | 125.0 (122.8-128.1) | x1.28 / x1.30 with overdrive |
| Qwen4-35B-A3B GSQ-RCO IQ2_S | bench: 62-token prompt, 256 tokens | 111.8 (111.7-113.3) | 138.4 (138.1-138.4) | 147.9 (147.3-148.0) | x1.24 / x1.32 with overdrive |
| Qwen4-35B-A3B GSQ-RCO IQ2_S | bench: 4K-token prompt, 256 tokens | 84.1 (84.1-84.1) | 123.9 (123.9-124.0) | 131.2 (130.8-131.7) | x1.47 / x1.56 with overdrive |
| Qwen4-35B-A3B GSQ-RCO IQ2_S | server: 6 chats x 512 tokens (median request) | 109.5 (109.5-109.7) | 145.7 (145.6-145.8) | 156.4 (156.0-156.7) | x1.33 / x1.43 with overdrive |
| Qwen3.8-Flash-Next Q2_0 | bench: 62-token prompt, 256 tokens | 45.7 (45.6-45.8) | 50.6 (50.2-50.9) | 52.5 (52.3-52.8) | x1.11 / x1.15 with overdrive |
| Qwen3.8-Flash-Next Q2_0 | server: 6 chats x 512 tokens (median request) | 47.8 (47.5-48.0) | 52.2 (50.6-53.2) | 53.4 (52.9-54.3) | x1.09 / x1.12 with overdrive |
| Qwen3.8-Flash-Next IQ3_S | bench: 62-token prompt, 256 tokens | 36.1 (34.2-36.1) | 37.9 (36.3-39.0) | 39.7 (39.4-40.1) | x1.05 / x1.10 with overdrive |
| Qwen3.8-Flash-Next IQ3_S | server: 6 chats x 512 tokens (median request) | 39.5 (38.5-40.2) | 40.9 (40.8-41.0) | 42.2 (42.1-43.0) | x1.03 / x1.07 with overdrive |

Harnesses:

- **bench, 62-token prompt:** the engine's bench mode, one chat-formatted 62-token prompt, 256 generated tokens, greedy, MTP drafting with `--spec 4`, 262 144-token context, Q4_0 KV. The decode rate is the engine's own figure.
- **bench, 4K-token prompt:** the same after a 4096-token prompt (Qwen4 only).
- **server, 6 chats:** the engine in `--serve` mode, one warm-up request and six 512-token chat answers; each repetition contributes the median request.

Notes:

- UD-IQ4_XS keeps about 40 % of its experts in RAM and computes them on the CPU; IQ2_S holds all 10 240 experts in VRAM. Flash-Next Q2_0 and IQ3_S hold a minority of their experts in VRAM, so their decode depends mostly on the CPU expert pool and gains less from GPU kernel work.
- UD-IQ4_XS after a 4K prompt is bimodal in the patched arms (63.5 and 84 tok/s at stock, 66.8 and 87.5 with overdrive): the cause was not investigated. A likely one is that the generated text differs between runs after a long prompt (the patched prompt path includes a CPU share), which changes the draft acceptance. The community image's lower figure is stable.
- Decode output of the patch series at stock clocks is bit-for-bit identical to the community image when the prompt-path switches are off; with overdrive the same hashes were verified (`docs/report-overdrive.md`).
- Raw data: `docs/data/decode-table-2026-12-22.tsv` (one line per run); the table is produced by `bench/decode_table_summary.py`. The runs were driven by a site-specific wrapper around `bench/ab_run.sh`, `bench/serve_chat.sh` and `bench/run_flash.sh` with the three engine binaries.

# What moves the served-chat figure

Qwen4-35B-A3B GSQ-RCO IQ2_S, all experts in VRAM, stock clocks, 2026-12-23. Each row changes one thing from the row above; three interleaved rounds, each the median of six answers of up to 512 tokens.

| Step | tok/s, median (range) |
|---|---:|
| Setup of the table above (engine `--serve`, greedy, `chat7` prompts, Q4_0 KV), patches 0001-0037 | 146.6 (146.6-146.6) |
| Patches 0001-0045 | 146.6 (146.3-146.6) |
| Original model files | 145.4 (145.3-145.5) |
| int8 KV with 20 480 resident cells instead of Q4_0 | 140.0 (140.0-140.1) |
| Serving arguments (`--spec-min-p 0.5`, ranked expert profile, `--prefill auto:16384`) | 143.0 (142.8-143.0) |
| Through the HTTP server, temperature 0 | 150.6 (146.1-150.6) |
| Six other prompts | 134.8 (134.7-134.8) |
| Temperature 0.6 | 126.1 (125.1-128.1) |

The prompts matter most: the first set yields 2.68 tokens per round, the second 2.28. It was not checked that the HTTP server's chat template gives exactly the same token IDs, so its row is not evidence of a gain.

# Prompt processing, same three arms

Bench mode, 2048-token chunks in every arm, two interleaved repetitions (not three), median and range in tokens per second.

| Model | Prompt | Image | Series | Series + overdrive | Speed-up |
|---|---|---:|---:|---:|---|
| Qwen4-35B-A3B UD-IQ4_XS | 512 | 208 (208-208) | 582 (577-586) | 597 (594-600) | 2.80x / 2.87x |
| Qwen4-35B-A3B UD-IQ4_XS | 4K | 507 (507-507) | 1274 (1273-1275) | 1346 (1344-1347) | 2.51x / 2.65x |
| Qwen4-35B-A3B UD-IQ4_XS | 32K | 500 (500-501) | 1226 (1225-1227) | 1291 (1289-1294) | 2.45x / 2.58x |
| Qwen4-35B-A3B GSQ-RCO IQ2_S | 512 | 201 (201-201) | 570 (569-572) | 598 (592-604) | 2.84x / 2.98x |
| Qwen4-35B-A3B GSQ-RCO IQ2_S | 4K | 497 (496-498) | 1186 (1184-1187) | 1256 (1256-1256) | 2.38x / 2.53x |
| Qwen4-35B-A3B GSQ-RCO IQ2_S | 32K | 490 (490-491) | 1179 (1178-1180) | 1252 (1252-1252) | 2.40x / 2.55x |

The patched prompt paths are not bitwise; switches and quality checks are in `engines/strata/README.md`. Raw data: `docs/data/prefill-table-2026-12-22.tsv`. Earlier reports show other absolute values for the same models: they used other chunk sizes, another expert profile for IQ2_S, or the server protocol.

# Other engines (measured in earlier sessions)

| Model | Engine and harness | Without | With | Notes |
|---|---|---:|---:|---|
| Qwen4-35B-A3B UD-IQ2_XXS | llama.cpp HIP, server chat of 512 tokens with MTP | 66.9 | 76.4 | master against `engines/llama.cpp/patches` |
| Qwen4-35B-A3B GSQ-RCO IQ2_S | llama.cpp HIP, server chat with MTP | 61.6 | 71.7 | same |

# DeepSeek-V4.1-Flash-1214 (Mix-128G), strata-dsv41

Radeon VII, 2026-12-22, `--experts 6 --dspark none --cpu-threads 15`, interleaved arms, median and range in tokens per second. "Engine port" is patch dsv41-0001 only, "+ int8 prompt sets" adds dsv41-0002, "+ overdrive" is the same binary at 1900 / 1200 MHz, 1130 mV.

| Measure | Runs per arm | Engine port | + int8 prompt sets | + overdrive |
|---|---:|---:|---:|---:|
| Decode, 256 tokens after a 28-token prompt | 3 | 12.5 (12.0-12.5) | 11.7 (10.3-12.5) | 11.8 (9.6-12.6) |
| Prompt, 4K tokens | 3 | 95.9 (95.5-96.7) | 129.8 (129.3-151.0) | 155.6 (152.3-156.5) |
| Prompt, 30K tokens | 2 | 178.3 (172.7-183.9) | 256.7 (251.3-262.1) | 245.9 (240.9-251.0) |

The prompt runs generate only 16 tokens, so their decode figures (in the raw data) are not a decode measurement. Generated text differs between runs of the same binary. Raw data: `docs/data/dsv41-1214-table-2026-12-22.tsv`.

## Later DeepSeek measurements

| Date | Experiment | Result in tok/s | Evidence |
|---|---|---|---|
| 22 Dec | Strata, same 256 forced tokens | 12.34 engine port → 15.66 AVX2 → 17.56 adaptive copies, stalls observed later | [CPU rows](data/dsv41-1214-cpu-lane-2026-12-22.tsv) |
| 24 Dec | Strata, fixed text with eviction fix | 17.2 with process flags (6 runs), 17.46 built in (3 runs) | [Separate batches](data/dsv41-1214-evictions-2026-12-24.tsv) |
| 24 Dec | Strata, questions after 2K prompt | 13.2 → 15.6 after capping prompt influence | [Cache tests](data/dsv41-1214-sessions-2026-12-24.tsv) |
| 25 Dec | Maya-XS + DSpark, first completed sessions | A1 18.13, B1 19.88 | [A1](data/maya-a1.csv) · [B1](data/maya-b1.csv) |
| 28 Dec | Maya-XS + DSpark, best sessions passing live checks | A1 22.61, B1 23.92 | [Timing](data/maya-resume.csv) · [Checks](data/maya-outcomes.tsv) |

The 25 Dec client timings and 27–28 Dec engine timings cover different tool paths. In the later series only 11 of 28 A1 and 4 of 9 B1 sessions passed live checks at ≥20 tok/s. The next target is 30 tok/s per task. The stretch goal is 50.
