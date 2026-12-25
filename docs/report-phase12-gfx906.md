---
title: "Phase 12: several conversations at once on gfx906 (patches 0062-0063)"
date: "2026-12-25"
lang: en
---

# Summary

**Model files (correction, 2026-12-25).** These runs used a community fine-tune of Qwen4-35B-A3B in the same architecture, quantization format and file size, not the official file. The effect of the patches (before against after) is measured on equal files and stands.

Radeon VII, stock clocks, Qwen4-35B-A3B GSQ-RCO IQ2_S, server with batch slots, 8K context per slot, new prompts of about 57 tokens, 300-token answers, builds from scratch, medians of three interleaved rounds (tokens per second):

| Users | Total before | Total now | | All generating, before -> now | Per user | Worst time to first token |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 144 | **190** | +31 % | 175 -> 223 | 40 -> 53 | 1.5 -> 1.0 s |
| 8 | 154 | **217** | +41 % | 191 -> 260 | 22 -> 30 | 3.2 -> 1.9 s |
| 16 | 194 | **322** | +66 % | 262 -> 428 | 14 -> 24 | 6.8 -> 3.9 s |

The spread between rounds is under 1 %. The 16-user figures of the new engine use `--vram-reserve-mib 450`, which keeps every expert in VRAM; the engine before ran with its default.

# What changed

- **0062:** the state of each conversation (GDN recurrence, KV, attention) was launched row by row. Every row now finds its state in a table in VRAM, so each stage is one launch for all conversations. In a deterministic run with 8 conversations, all 8 texts are identical with the patch on and off. `STRATA_GFX906_BATCH_ROWS=0` turns it off.
- **0063:** a new request stops the others for less time: slot copies stay on the card, the last part of a prompt and its first token share a window, and graphs are captured at start-up. Parallel branches inside a layer are on for batches. 8 of 8 texts identical in a deterministic run; 24 of 24 slot copies equal byte for byte.

# How many conversations fit

A conversation takes about 60 MiB of recurrent state plus about 12 KB per context token. With every expert of IQ2_S in VRAM, calculated: about 48K tokens each for 4 users, 21K for 8 and 7.6K for 16.

# Limits

- **Prompts dominate real use.** A prompt of 500 tokens takes about 0.8 s, almost as long as one of 1500, because chunks under 1024 rows do not use the int8 kernels. With 16 users and new 500-token prompts at the same moment, the last one waits 12.6 s for its first token.
- A 6000-token prompt stops the other conversations for about 2.5 s.
- Drafts per conversation, prompts read together and a fix for the RAM conversation cache are being measured.
- UD-IQ4_XS, other cards and pictures were not measured with batch slots.

Raw figures: `docs/data/qwen4-iq2s-batch-2026-12-25.tsv`.
