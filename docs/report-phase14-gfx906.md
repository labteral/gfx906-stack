---
title: "Phase 14: several agents read together on gfx906 (patch 0067)"
date: "2026-12-25"
lang: en
---

# Summary

**Model files (correction, 2026-12-25).** These runs used a community fine-tune of Qwen4-35B-A3B in the same architecture, quantization format and file size, not the official file. The effect of the patches (before against after) is measured on equal files and stands.

Radeon VII, stock clocks, Qwen4-35B-A3B GSQ-RCO IQ2_S, 8K context per slot, medians of three rounds on a build from scratch. Every agent has its own conversation of four turns: about 4500 tokens of instructions shared by all, about 500 new tokens per turn, answers of up to 250 tokens; all agents send at the same moment. Before -> with patch 0067; turns 2 to 4, with the conversation already cached, and the first turn in the last column:

| Agents | Total, tok/s | | Median wait | Worst wait | Per agent, wait included | Worst wait, first turn |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 127 -> **172** | +35 % | 2.2 -> 1.5 s | 3.8 -> **1.7 s** | 33 -> 44 | 8.0 -> 3.6 s |
| 8 | 131 -> **184** | +41 % | 4.2 -> 2.6 s | 7.7 -> **3.0 s** | 17 -> 24 | 16.3 -> 5.4 s |
| 16 | 156 -> **254** | +63 % | 8.2 -> 5.3 s | 16.4 -> **6.1 s** | 10 -> 16 | 34.5 -> 10.2 s |

The wait is the time to the first token. The engine before is the same program with the option off.

# What it does

A turn of an agent is short, and each one was read alone while the others waited. With patch 0067 one prompt chunk holds rows of several conversations: dense products, hyper-connections, router and experts run once for all rows; recurrence, attention and KV run per conversation. Instructions shared by all agents are read once.

It is **off by default**. The measured settings:

```
STRATA_COALESCE_PREFILL=16 STRATA_COALESCE_TOKENS=8192 STRATA_COALESCE_WAIT_MS=20
```

With 16 agents also `--vram-reserve-mib 450`, which keeps every expert in VRAM.

# Output

- **State:** 39 prompts read in groups were compared with the same prompts read alone on the same kernels: recurrent state and KV are exactly equal in all 39.
- **An earlier run of this check failed** (two of 39 differed). The cause, shown on one chunk: a short last slice of the chunk went to another kernel. Groups now keep one kernel for the whole chunk.
- **A turn of 500 tokens read alone uses the FP16 prompt kernels; inside a group of 1024 rows or more it uses the int8 ones.** The answers can differ by what `docs/report-phase11-gfx906.md` gives for the int8 path (about as much as a Q4_0 KV cache). This is why it is an option.
- **Answers:** automatic checks on all 672 answers, half with each setting, found no empty or looping ones; facts that belong to another agent only: 0 of 517 with grouped reads, 1 of 371 without; closed Python blocks that compile: 50 of 50 and 63 of 64. A sample of them was read by hand and is coherent.

# Limits

- The gain needs agents that send at about the same time. A single request on an idle server waits 20 ms longer.
- A group of 8192 tokens stops the conversations that are writing for about 3.7 s; with others writing, groups are limited to 4096 tokens.
- Measured with IQ2_S only. It does not work together with drafts per conversation yet.

Raw figures: `docs/data/qwen4-iq2s-agents-2026-12-25.tsv`.
