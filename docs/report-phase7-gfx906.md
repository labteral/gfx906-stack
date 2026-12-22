---
title: "gfx906 phase 7: Qwen4 decode on the Radeon VII, a real profile and the speculation settings"
date: "2026-12-22"
lang: en
---

# Summary

- **Build:** phase-6 (`strata.phase6`, 0001-0033), the binary in production. No new patch in this phase.
- **First decode profile that keeps the overlap:** it used the fixed rocprofiler-sdk built by `profiling/newer-sdk/` (no `DEBUG_HIP_FORCE_GRAPH_QUEUES`).
  - The GPU is busy 84 % (IQ2_S) and 72 % (UD-IQ4_XS) of the decode time, and its kernels overlap only x1.14-1.18.
  - For IQ2_S, three kernels are 45 % of its time: the fused hyper-connection read (17 %), the dense MMVQ rows (29 %).
- **Speculation settings on the 6-chat `--serve` workload:**
  - `--spec 3` and `--spec 4` are best; 5 and above lose 10-30 %.
  - `--spec 4 --spec-min-p 0.5` is the best measured setting for IQ2_S (+1.4 % on the median), and within the run-to-run spread for UD-IQ4_XS.
  - `--lookup-chain 4`, turning the suffix drafts off, and a high-priority MTP stream (an opt-in I wrote for gfx906, reverted) change nothing measurable.
- **Invalid measurements:** batch A's two profile runs fell into the 950 mV window (22:29:13-22:30:30 UTC, wrong hashes) and are discarded. Its sweep started right after; batch B repeated the settings that matter.

# Profile (rocprofv3 `--kernel-trace`, bench mode, 192 tokens, MTP `--spec 4`)

The decode window is the part of the trace after the last gap of more than 200 ms (the prompt and the MTP prompt come first). Tool: `<WORK_DIR>/tools/stages.py`.

| | IQ2_S (all experts resident) | UD-IQ4_XS (CPU expert pool) |
|---|---:|---:|
| decode window | 1586 ms, 61 765 kernels | 2186 ms, 84 561 kernels |
| GPU busy (union of the kernel intervals) | 83.7 % | 72.0 % |
| overlap (kernel time / busy time) | x1.18 | x1.14 |
| dense rows (MMVQ: Q8_0, Q5_K, IQ4_XS, Q6_K) | 28.8 % | 22.5 % |
| hyper-connection read/write (`gr_read_one_kernel<2>` and others) | 18.8 % | 14.6 % |
| routed experts (fused gate/up, LDS down; IQ4_XS: `fetch_blobs`) | 16.7 % | 24.2 % |
| QSA attention | 7.1 % | 5.5 % |
| GDN | 6.7 % | 5.3 % |
| norm / quantize / small | 5.5 % | 6.8 % |
| device-flag waits (`wait_flag_ge`: the CPU pool, the doorbells) | 4.9 % | 11.5 % |
| router / plan | 4.6 % | 2.7 % |
| BF16 / F32 mat-vec | 3.7 % | 4.4 % |

**Biggest single kernels (IQ2_S):**

| Kernel | Share | Per call |
|---|---:|---:|
| `gr_read_one_kernel<2>` | 16.7 % | 51.6 us, 80 calls a round |
| `native_mmvq_wave_kernel<Q8_0>` | 11.4 % | 10-12 us |
| `q5k_wide_kernel<4,1>` | 8.7 % | 69.7 us |
| `iq4xs_mc_kernel<4,16,2>` | 8.2 % | 37.8 us |
| `router_top10_plan_kernel` | 4.3 % | |

The remaining time is spread thinly.

**What this means:**
- **No slack left for overlap tricks:** with 84 % busy and little overlap, the IQ2_S round is a sequence of small latency-bound kernels.
- **Where the time goes:** the hyper-connection read and the Q5_K/Q8_0/IQ4_XS row kernels are 45 % of it.
- **UD-IQ4_XS:** 11.5 % of its kernel time waits on the CPU pool, the same picture as phase 3 (the pool is ~3 ms of a ~33 ms round).

# Speculation sweep (6 chats x 512 tokens, `--serve`, strata.phase6, sorted tok/s of the 6 requests)

## IQ2_S (deterministic enough that one run per setting suffices; s3/s4 measured twice)

| Setting | Requests (sorted) | Median |
|---|---|---:|
| `--spec 3` | 117.4 144.8 145.4 147.9 148.1 152.4 / 114.4 145.0 145.3 146.8 147.7 152.3 | 146.7 / 146.1 |
| `--spec 4` (production) | 106.5 139.3 146.8 148.3 148.7 149.3 (x2, identical) | 147.6 |
| `--spec 5` | 87.5 123.0 129.3 129.3 136.4 139.7 | 129.3 |
| `--spec 6` | 82.8 116.8 128.6 129.6 137.4 140.5 | 129.1 |
| `--spec 8` | 61.7 94.1 100.9 102.9 107.3 111.8 | 101.9 |
| `--spec 6 --spec-min-p 0.5` | 105.0 134.5 141.5 143.7 147.9 156.9 | 142.6 |
| `--spec 4 --spec-min-p 0.5` | 115.1 145.0 148.6 150.4 152.6 156.1 | 149.5 |
| `--spec 3 --spec-min-p 0.5` | 120.2 142.5 146.5 149.4 150.3 153.6 | 148.0 |
| `--spec 4 --lookup-chain 4` | 106.6 138.7 147.8 148.3 149.3 150.0 | 148.1 |
| `--spec 4 --suffix-draft 0` | 106.5 138.9 147.8 148.2 149.4 151.3 | 148.0 |
| `--spec 4`, MTP stream at high priority (opt-in build) | 106.5 139.0 147.1 148.1 149.3 149.5 / 106.0 139.0 147.4 148.2 149.2 149.6 | 147.6 / 147.8 |

## UD-IQ4_XS (the CPU pool makes the text and the speed vary by run)

| Setting | Medians |
|---|---|
| `--spec 3` | 123.4 / 121.3 |
| `--spec 4` | 125.7 / 121.4 |
| `--spec 4`, high-priority MTP stream | 127.9 / 125.8 |
| `--spec 4 --spec-min-p 0.5` | 127.9 |
| `--spec 3 --spec-min-p 0.5` | 121.1 |
| `--spec 4 --lookup-chain 4` | 123.1 |
| `--spec 4 --suffix-draft 0` | 125.4 |
| `--spec 5 / 6 / 8` (batch A) | 115 / 110 / 90.5 |

**Recommendation:**
- Keep `--spec 4`. Adding `--spec-min-p 0.5` is a small, consistent gain on IQ2_S (+1.3 %) and no loss on UD-IQ4_XS.
- Not worth a code change: the MTP stream priority (`STRATA_MTP_HIP_PRIO` for gfx906, opt-in, measured and reverted), `--lookup-chain` and the suffix drafts.

# Not done (the next steps from the profile)

- **The hyper-connection read** (`gr_read_one_kernel<2>`, 51.6 us a call, 17 %): the largest single kernel. Its weights are small and read 80 times a round, so it is a latency and occupancy problem. That is the decode-fusion agent's area.
- **The Q5_K 4-column rows of the IQ2_S file** (69.7 us a call), below the bandwidth the same kernel reaches on the 2048 -> 8192 shape.
- **Overlapping the MTP draft with the verification:** it would need a speculative draft on the expected acceptance, since the draft needs the verified hidden state. With the GPU 84 % busy and overlap at x1.18, there is little idle capacity to absorb it.
