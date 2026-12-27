---
title: "DeepSeek-V4.1-Flash-1214 (Mix-128G) decode on a Radeon VII and a Broadwell Xeon: the CPU lane"
date: "2026-12-22"
lang: en
---

> [DeepSeek progress through 27 Dec](img/milestones-deepseek-decode.svg) · [Maya agent and coding results](report-maya-gfx906.md#live-tools-and-resumed-generation). The Mix-128G measurements here use a different protocol from Maya-XS with live tools.

> In this repository `patches/0001` to `0005` are `engines/strata-dsv41/dsv41-efa9d6dbe-0003` to `-0007`. The run tables are in `docs/data/dsv41-1214-cpu-lane-2026-12-22.tsv`; other paths are local to the run.

> **Update (2026-12-24).** The speeds below are right when the engine does not stall; the next night it did. Cause: the kernel compacts memory and moves host pages mapped by the GPU, and the amdgpu driver evicts and restores the GPU queues. The driver counts it in `/sys/class/kfd/kfd/proc/<pid>/stats_*/evicted_ms`. `HSA_USERPTR_FOR_PAGED_MEM=0` removes most of it and `HSA_USE_SVM=0` the rest. The engine without the copies is evicted too, but rarely during decode.

| DeepSeek 1214 Mix-128G, 6 interleaved runs each | Decode, tok/s, median (range) | Slowest token | GPU queues evicted, per run |
|---|---:|---:|---:|
| Without patches 0003-0007 | 12.3 (11.8-12.3) | 113-856 ms | 14.8-41.9 s |
| Patches 0003-0007 | 16.7 (13.6-17.3) | 76-2713 ms | 25.3-54.2 s |
| + `HSA_USERPTR_FOR_PAGED_MEM=0` | 16.8 (16.4-17.2) | 80-181 ms | 1.9-9.6 s |
| + `HSA_USERPTR_FOR_PAGED_MEM=0 HSA_USE_SVM=0` | **17.2 (17.1-17.4)** | 75-98 ms | 0.0-0.0 s |

Patch 0008 sets both variables before the ROCm runtime starts and keeps values set by the user. Engine built with it, three interleaved runs: 17.45-17.52 tok/s, slowest token 74-77 ms, no eviction; without patches 0003-0008: 10.8-12.4 tok/s. After a 30K-token prompt, three pairs: 13.8 against 9.3 tok/s, prompt 235-236 against 232-234 tok/s.

**These speeds are for one forced benchmark text in a fresh process.** In sessions through the server protocol (2K prompt, three unrelated questions of 256 tokens, a question about a 4K document, an unrelated question; two sessions each, means in tok/s):

| Request | 0001-0008 | 0001-0009 |
|---|---:|---:|
| Three unrelated questions after the 2K prompt | 13.2 | 15.6 |
| Unrelated question after the 4K document | 13.8 | 16.6 |
| Question about that document | 13.7 | 13.1 |

A prompt added its raw routing counts to the ranking of the VRAM expert cache (12 288 per layer for 2048 tokens, against 6 per token of an answer), so the cache stayed fitted to the prompt. Patch 0009 caps what a prompt adds at 512 per layer and the total at 2048. `DS4_PROMPT_HEAT=-1 DS4_HEAT_CAP=0` restores the old rule. Without any prompt before, the same questions give 15.0-15.8 tok/s. Raw figures: `docs/data/dsv41-1214-sessions-2026-12-24.tsv`.

DSpark, the draft model of this checkpoint, does not help this engine yet (one exploratory run per arm): on a code prompt 17.2 tok/s without it, 15.9 with it (3.5 tokens per round) and 17.7 when only confident drafts are checked; on a Spanish text 17.5, 17.1 and 16.7. A verify window needs more different experts than one token, and they are read on the CPU.

Known limit of patch 0002: the engine's own test of the int8 prompt kernels is slightly over its tolerance for one format, IQ1_M gate/up experts (1.1-1.3 % against 1 %). `STRATA_DS4_SET_I8=0` passes. The perplexity comparison of that patch showed no loss.

Open question: one early run with both variables took 244 s to load, against 89-121 s for the others.


# Result

Decode of 256 tokens after a 28-token prompt, `--experts 6 --dspark none --cpu-threads 15`. Every run decodes the same 256 tokens (`DS4_FORCE_IDS`), so every arm computes the same 27 977 CPU experts.

| Arm | tok/s, median (range), 3 runs | CPU lane, ms a token | Batch |
|---|---:|---:|---|
| Before (`DS4_GG_IQ1=0 DS4_LANE_BATCH=0`, no copies) | 12.34 (11.96-12.40) | 52.9 | b2 |
| New rows, one batch | 15.66 (15.65-15.67) | 35.9 | b2 |
| + fast copies made at load | 17.17 (16.98-17.22) | 30.0 | b2 |
| + fast copies made at load, second batch | 17.17 (15.28-17.19) | 30.1 | b5 |
| **+ copies that follow the text (default)** | **17.56 (17.55-17.57)** | 28.1 | b5 |
| the same, 24 threads with SMT | 17.81 (17.75-17.86) | 27.1 | b5 |
| copies made at load, 30 threads | 12.14 (12.13-12.37) | 49.9 | b2 |
| No CPU lane at all (oracle, wrong answers), 1 run | 28.13 | 0 | b2 |

The target was 16 tok/s. The oracle is the most that work on the CPU lane alone can give with this placement: the other 35 ms of a token are GPU work, kernel launches and waits.

**Prompts that are not in the profile** (free greedy decode, 2 runs each, batch b6):

| Prompt | Before | Copies at load | Copies following the text | Share of CPU experts from a copy (at load / following) |
|---|---:|---:|---:|---:|
| Spanish history essay | 12.54 / 12.79 | 17.16 / 17.19 | 17.75 / 17.73 | 45 % / 71 % |
| German short story | 13.71 / 13.70 | 17.88 / 17.84 | 18.44 / 18.45 | 38 % / 67 % |
| English maths problem | 12.33 / 12.40 | 16.69 / 16.63 | 17.17 / 17.21 | 45 % / 71 % |

The benchmark prompt itself has 53 % at load and 73 % following. The estimate from the profile alone had been 72-75 % at load: too optimistic.

# What bounded the decode

- RAM: 60-63 GB/s on 15 cores (reads). The IQ1_S dot consumed 16-17 GB/s on 15 cores: the lane was bound by the kernel, not by memory.
- An IQ1_S expert (6.9 MB) on 15 cores, weights from RAM:

| Rows | ms an expert | GB/s read |
|---|---:|---:|
| ggml's dot | 0.41-0.42 | 17 |
| New rows on the file's format | 0.30 | 23 |
| Fast copies | 0.204 | 40 |

- 2 MB pages and the software prefetch distance changed these by 3 % or less.
- IQ1_M (4 of the 40 layers): 51 -> 31 ns a block on one core. IQ2_XXS (the down matrices of 3 layers) was left as it was.

# What changed

1. **One-token rows** for IQ1_S and IQ1_M.
2. **One batch a call:** no barrier between gate/up and down.
3. `DS4_FORCE_IDS` for tests.
4. **A fix:** inside a container the engine counted pinned GPU memory (cgroup `shmem`) as reclaimable.
5. **Fast copies:** a lossless recoding of the hottest IQ1_S experts, five ternary values a byte, 1.2 x the bytes, kept in spare RAM beside the originals. `--fast-copies auto|off|<GB>`.

# Quality

The [timing log](data/dsv41-1214-cpu-lane-2026-12-22.tsv) contains two hashes for the forced workload. Batch b2 fast repetition 3 and the first adapt+smt24 repetition in b3 and b5 recorded `ef1d5cb5` instead of `2076ac4f`. The table alone cannot explain this difference. The token comparison below uses separate free generations.

- The new rows and the copies give ggml's bits: checked on random rows, on 120 IQ1_S and 12 IQ1_M experts of this model, and by the engine itself at every start.
- Free greedy decode of the three prompts above: the same 256 tokens before and after, in every run compared.
- Two answers were read (Spanish essay, maths problem): coherent and correct as far as 256 tokens go.

| `--score` | Before | After |
|---|---:|---:|
| 2048 positions, windows of 1 (the decode path), 2 runs each | ppl 14.9447, top-1 45.95 % | ppl 14.9447, top-1 45.95 % |
| ditto, time | 190 / 188 s | 131 / 133 s |
| 8191 positions, windows of 4096 (the prompt path) | ppl 9.738 / 9.739, top-1 51.48 / 51.50 % | ppl 9.742, top-1 51.50 % |

The prompt path is not deterministic from run to run (see the previous report).

# Memory

**The defect.** The first version kept 16 GiB of the machine free at load but reserved nothing for later. `--score --window 4096` then allocated 4.24 GB of logits (all rows, twice) and the kernel killed the engine at its container's limit (19:04:50 UTC). The limit protected the VM. The check that should have released copies watched only the machine's memory, and only in the CPU lane, which a chunked prompt hardly uses.

**The fix.** A prompt asks for its memory before it allocates, and copies are given back in part until 13 GiB of the machine and 3 GiB of the process's own limit are free. They are made again on demand.

| Run (limit: MemAvailable - 12 GiB, sampled every 0.5 s) | Lowest MemAvailable | Result |
|---|---:|---|
| `--score --window 4096`, before this work | 52.1 GiB | 92 s |
| `--score --window 4096`, now | 14.95 GiB | 92 s; copies 5283 -> 4900 -> 4828 |
| 30 192-token prompt + decode, before this work | 56.0 GiB | prompt 241.0 tok/s, decode 8.35 |
| 30 192-token prompt + decode, now | 16.18 GiB | prompt 232.4 tok/s, decode 13.45 |

The prompt read 3.6 % slower in this single pair. Repetitions are pending.

# The Engram table and the disk

Each token waits for rows of the 110 GB n-gram table on the model disk. When they are in the page cache or the disk is free the wait is 0.3-1.6 ms a token. When they are not it was 11-29 ms: the same arm fell from 17.2 to 12.1-12.2 tok/s. Loading the model reads 100 GB through the page cache, so whether the rows are still there varies from run to run.

# Runs that do not count

Another job downloaded to the model disk from 17:49 to 18:09 UTC and hashed files at the end.

- **b2** ran from 17:24 to 17:51. All the runs of the first three arms ended by 17:47:39, before the window. `fast+noahead-3` ended 17:49:27 and `fast+smt-3` (30 threads) 17:51:27, inside it; their Engram waits (1.1 and 2.9 ms) and speeds are those of their other repetitions, so the medians stand.
- **b3** (17:58-18:28) is void as a batch: 12 of its 16 completed runs waited more than 3 ms a token for the table, several of them after the window. b5 and b6 repeat all of it. Raw rows, kept in `logs/b3.tsv`:

| Run | tok/s | Engram wait, ms | | Run | tok/s | Engram wait, ms |
|---|---:|---:|---|---|---:|---:|
| static-1 | 12.11 | 22.4 | | de_story-static-1 | 14.64 | 13.3 |
| adapt-1 | 6.51 | 22.4 | | de_story-adapt-1 | 15.67 | 11.2 |
| adapt+smt24-1 | 17.76 | 1.4 | | math-today-1 | 9.60 | 24.4 |
| es_hist-today-1 | 12.67 | 1.2 | | math-static-1 | 11.87 | 25.0 |
| es_hist-static-1 | 17.05 | 1.2 | | math-adapt-1 | 12.59 | 22.2 |
| es_hist-adapt-1 | 14.40 | 14.5 | | static-2 / static-3 | 12.16 / 12.17 | 24.8 / 24.7 |
| de_story-today-1 | 9.92 | 28.9 | | adapt-2 / adapt-3 | 17.55 / 12.74 | 0.3 / 22.5 |

- `adapt-1` (6.51) also had a head wait of 125 ms a token that the disk does not explain. It did not happen again in 8 later runs of that arm.
- `static-3` of b5 (15.28 against 17.17 and 17.19) has a normal Engram wait and lane time, and a longer head wait. Unexplained; kept in the median.

# What did not help

- **30 threads:** the lane's spinning workers take the cores of the threads that launch GPU work. A lane-only simulation had predicted a gain.
- **24 threads** gives 1.4 % more. Not made the default: measured on this machine only.
- **Lookahead off (`DS4_AHEAD=0`):** no difference.
- **Hugepages, prefetch distances, vpgatherdq in place of loads** at 15 threads: no difference.

# Not verified

- Patches 0001-0004 were not compiled one by one. The tree after 0005 is byte for byte the one built and measured for the memory table; the decode and quality tables were measured with earlier builds of the same rows (v4, v5), before the memory fix.
- Long sessions of the server (`--serve`), and several conversations at once.
- VRAM expert placement from a larger routing profile was not tried.
- Any other CPU.

# Files

- `patches/`: `git format-patch` on top of `68b448ef2` (the tree with the two existing dsv41 patches). Checked with `git am` on a clean clone.
- `logs/b2.tsv`, `b3.tsv`, `b5.tsv`, `b6.tsv`, `b4.txt`, `m1.txt`; the logs of each run in the directories of the same name.
- `bench/`: the scripts and microbenchmarks.
