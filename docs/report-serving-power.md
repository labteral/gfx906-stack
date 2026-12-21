---
title: "gfx906 (Radeon VII): energy per token, power knobs and concurrent serving"
date: "2026-12-21"
lang: en
---

# Summary

AMD Radeon VII (gfx906, 16 GB HBM2) in the test VM, Strata `strata.c25` (v0.2.31 + patches 0001-0019, q4lite engine) in the
image `mixa3607/strata-gfx906:v0.2.31-rocm-10.1`, launched through Strata's own OpenAI server (`serve.server`) with the
RTX 3060 community launch settings (INT8 KV, expert cache auto, prefill auto, MTP `--spec 4`). Board power is
`hwmon power1_input` sampled at 10 Hz (it reacts within 0.1 s: 18 W idle -> 180 W in one sample) and integrated
(trapezoid) over each request's interval. Only the GPU board is counted; CPU and DRAM power could not be read in the VM
(no RAPL), which flatters UD-IQ4_XS and the llama.cpp `--n-cpu-moe` runs slightly (they compute some experts on the CPU).

| | Default (auto, 250 W) | Proposed "efficient" (sclk state 5 = 1683 MHz, mclk 1000 MHz, cap 190 W) | Proposed "max tok/J >= 89 % speed" (sclk state 4 = 1546 MHz) |
|---|---|---|---|
| IQ2_S decode | 113 tok/s, 188 W, **0.60 tok/J** | 107.6 tok/s (95 %), 151 W, **0.71 tok/J** (+18 %) | 101 tok/s (89 %), 118 W, **0.86 tok/J** (+43 %) |
| IQ2_S prefill 8K | 1078 tok/s, 218 W, **4.95 tok/J** | 1016 tok/s (94 %), 171 W, **5.96 tok/J** (+20 %) | 1000 tok/s (93 %), 154 W, **6.52 tok/J** (+32 %) |
| UD-IQ4_XS decode | 104 tok/s, 179 W, **0.58 tok/J** | 101.6 tok/s (97 %, sclk 5 only), 145 W, **0.70 tok/J** | 96.9 tok/s (93 %), 114 W, **0.85 tok/J** |
| UD-IQ4_XS prefill 8K | 1049 tok/s, 218 W, **4.79 tok/J** | 1031 tok/s (98 %, sclk 5 only), 196 W, **5.26 tok/J** | 970 tok/s (93 %), 153 W, **6.34 tok/J** |
| IQ2_S, 4 concurrent chats (parallel 4) | 153 tok/s aggregate, 159 W, **0.97 tok/J** | 145.6 tok/s (95 %), 128 W, **1.14 tok/J** (+17 %, sclk 5 only) | - |

Main findings:

1. **Decode is clock-bound and burns almost prefill-level power.** At default settings the card sits at 1801 MHz,
   99 % `gpu_busy` and **188 W during decode** (prefill: 218 W) although decode reads only a fraction of the HBM bandwidth.
   Speed scales weakly with the shader clock (1801 -> 1134 MHz: -30 % tok/s) while power scales strongly (188 -> 71 W:
   -62 %), so tokens per joule rise monotonically as the clock drops. mclk 800 vs 1000 MHz changes nothing useful
   (decode slightly slower, same tok/J); `low` (700/350 MHz) is worse than sclk state 2 on both axes.
2. **Best tok/J at >= 95 % of max decode speed: manual sclk state 5 (1683 MHz) with mclk state 2 (1000 MHz):** 0.71 tok/J
   on IQ2_S (+18 %), 0.70 on UD-IQ4_XS (+21 %), confirmed in three separate sweeps (0.709 / 0.711 / 0.713). Adding
   `power1_cap` 190 W keeps decode identical and makes prefill +20 % tok/J for -6 % speed. A cap alone is a coarser
   version of the same thing (cap 150 W: 106.5 tok/s, 0.72 tok/J; cap 100 W: 93.5 tok/s, 0.94 tok/J); `high` = `auto`.
3. **Fan / thermals:** junction peaks at 93-96 C in 8K prefills at default (edge 50-60 C), 82-86 C in decode; no clock
   throttling was observed (sclk median 1801 MHz in every default run). Fan forced to 100 % (pwm 255, 3850 rpm) drops
   prefill junction 93 -> 88 C and power 218 -> 213 W (+2-3 % tok/J, leakage), decode unchanged. Not worth the noise.
4. **Concurrent serving (Strata `--batch`)**: best aggregate on IQ2_S is **163 tok/s with 8 slots and 8 clients**
   (+56 % over one-at-a-time 104 tok/s, 1.03 tok/J), but only when the slot sessions are small (`--max-context 8192`:
   8 x 0.16 GiB); at 32K context 8 slots take 3.5 GiB, evict 19 % of the experts and lose 15 % single-stream speed.
   `--batch-mtp` wins only at 2 clients (132 vs 115 tok/s) and loses from 4 clients on. UD-IQ4_XS saturates at
   ~137 tok/s from 4 clients.
5. **gfx906 bottleneck for kernel work:** a batch window costs about 9.5 ms + 4.6 ms per row (2 rows 16.7 ms,
   4 rows 24.6 ms, 7.9 rows 45.5 ms; GDN commit alone grows 0.65 ms per row), i.e. the extra routed-expert bytes of a row
   (well under 1 ms of HBM time) are not what limits it: the multi-row expert/attention path does not amortize. Details below.
6. **llama.cpp** (`llama-server -np N`, HIP build with the RPW mmvq patches 0001-0002, same GSQ-RCO IQ2_S class):
   57-66 tok/s single stream with MTP (Strata 105-109), 129-133 tok/s aggregate with 8 clients (Strata 163); it draws
   130-160 W, so its single-stream tok/J (0.37-0.47) is below Strata's 0.60.
7. **RTX 3060:** on the same model as the published single-3060 Strata run (Qwen3.8-Flash-Next Q2_0) the Radeon VII
   decodes faster (51.4 vs 45.3 tok/s) with similar tok/J at default (0.32 vs >= 0.30) and clearly better tok/J at
   1546 MHz (0.46 at 47.4 tok/s, still faster than the 3060). Prompt processing per joule is about half the 3060's.

Nothing was made persistent: every setting was written with `sudo` through `knob.sh`, reset to the defaults
(`power1_cap` 250 W, `power_dpm_force_performance_level` auto which also clears the sclk/mclk masks, `pwm1_enable` 2)
after every setting and in an EXIT trap; the final state was checked (`cap=250 lvl=auto pwm_enable=2`).

# Method

- **Engine and launch.** `<BUILD_DIR>/strata.c25`, server config from `mkcfg.py`: `--expert-cache auto --prefill auto
  --spec 4 --kv int8 --max-context 131072 --kv-resident 32768 --conversation-cache-mib 0` plus the model files
  (IQ2_S: `iq2s-pack`, `iq2s-trunk40.gguf` as native and native dense, uniform expert profile, `iq2s-mtp-rt`;
  UD-IQ4_XS: `<QWEN4_DIR>/{pack,trunk40.gguf,mtp}`; PLE Q4 GGUF in RAM). IQ2_S keeps all 10240 experts in
  VRAM; UD-IQ4_XS keeps 7052 of them (the rest on the CPU pool / PCIe). Serving runs use `--max-context 32768` (no KV
  streaming) unless marked c8k (8192).
- **Power sweep (`sweep.sh`).** One server per chunk; for each setting: reset, apply, settle 5 s, then a decode block
  (3 sequential long-essay chats, 1024 generated tokens each, `reasoning_effort: none`, temperature 0; energy from the
  first token to the end of each request) and a prefill block (2 fresh synthetic-code prompts of 8002 tokens with a unique
  nonce first, `max_tokens 1`; energy from request send to end). The same prompts in every setting, so the work is the same across settings (every request produced 1024 tokens; MTP
  drafts accepted per request agree within 0.5 %, e.g. 556-558 of 1393-1396, across all clock settings). Controls
  (`default`) are interleaved in every chunk: 11 default decode measurements span 113.0-113.3 tok/s and 0.595-0.606
  tok/J, so differences above ~1 % are real.
- **Serving (`serve_batch.sh`).** Server with `"parallel": N` (engine `--batch N`) and optionally `--batch-mtp`; then 2
  bursts of C concurrent chats (C distinct essay prompts, 512 tokens each; all requests returned 512 tokens).
  Aggregate tok/s = all generated tokens / burst wall time; per-request tok/s = (tokens-1)/(end - first token);
  energy over the whole burst.
- **llama.cpp (`llama_np.sh`).** Snapshot of the CI HIP build (llama.cpp 8142a9c76 + RPW patches `engines/llama.cpp/patches/0001-0002`,
  `GGML_HIP_MMVQ_RPW_DENSE=0` = the "p12" arm that won the earlier A/B), `llama-server -ngl 99 -fa on -np N -c 4096*N -t 14`,
  same client with `ignore_eos` and thinking off. GSQ-RCO IQ2_S GGUF (a sibling of Strata's file in the same quantization class),
  MTP through its built-in head (`--spec-type draft-mtp --spec-draft-n-max 3`); 4-bit class: UD-Q4_K_XL with
  `--n-cpu-moe 20` (UD-IQ4_XS has no plain GGUF here and no 4-bit file fits in 16 GB).
- **Locks.** GPU lock for every run, CPU lock too for UD-IQ4_XS, Flash and `--n-cpu-moe` runs; one server per lock hold.
- Files: scripts in `bench/serving-power/` (see its README), raw rows in `res/*.jsonl` (one JSON per block with every request), 10 Hz power
  traces in `logs/pmon-*.txt`, engine logs `logs/*.engine.log`; tables made with `summarize.py`.

# 1. Energy per token versus power knobs

## Qwen4-35B-A3B GSQ-RCO IQ2_S (all experts in VRAM)

Decode (3 x 1024 tokens; tok/s over the energy window; medians where a setting was repeated):

| Setting | sclk / mclk (MHz) | Decode tok/s | % of max | Board W | tok/J | Tj max C |
|---|---|---:|---:|---:|---:|---:|
| default (`auto`, 250 W) = `high` = cap 210 | 1801 / 1000 | 113.1 | 100 | 188 | 0.600 | 79-86 |
| cap 190 | 1801 / 1000 | 112.1 | 99 | 184 | 0.612 | 85 |
| cap 170 | 1773 / 1000 | 109.8 | 97 | 169 | 0.652 | 79 |
| cap 160 | 1749 / 1000 | 108.5 | 96 | 159 | 0.682 | 77 |
| **sclk 5, mclk 2** (+/- cap 170-190) | 1683 / 1000 | **107.7** | **95** | **151** | **0.711** | 74-81 |
| sclk 5, mclk 1 | 1683 / 800 | 105.1 | 93 | 149 | 0.707 | 75 |
| cap 150 | 1683 / 1000 | 106.5 | 94 | 148 | 0.719 | 77 |
| cap 140 | 1683 / 1000 | 104.9 | 93 | 140 | 0.752 | 74 |
| cap 125 | 1546 / 1000 | 101.2 | 89 | 124 | 0.815 | 73 |
| **sclk 4, mclk 2** | 1546 / 1000 | **101.0** | **89** | **118** | **0.859** | 74 |
| sclk 4, mclk 1 | 1546 / 800 | 98.5 | 87 | 116 | 0.849 | 71 |
| cap 100 | 1372 / 1000 | 93.5 | 83 | 100 | 0.935 | 66 |
| sclk 3, mclk 2 | 1372 / 1000 | 92.1 | 81 | 94 | 0.985 | 67 |
| sclk 3, mclk 1 | 1372 / 800 | 90.1 | 80 | 90 | 1.000 | 65 |
| sclk 2, mclk 2 | 1134 / 1000 | 78.6 | 70 | 71 | 1.109 | 66 |
| `low` | 700 / 350 | 46.4 | 41 | 47 | 0.988 | 61 |
| fan 100 % (pwm 255) | 1801 / 1000 | 113.1 | 100 | 188 | 0.601 | 82 |
| idle, engine loaded | 700 / 350 | - | - | 18 | - | - |

Prefill (2 x 8002-token prompts):

| Setting | sclk median | Prefill tok/s | % of max | Board W | tok/J | Tj max C |
|---|---:|---:|---:|---:|---:|---:|
| default / `high` | 1801 | 1078 | 100 | 218 | 4.95 | 89-96 |
| fan 100 % | 1801 | 1078 | 100 | 213 | 5.09 | 88 |
| sclk 5, mclk 2 | 1683 | 1059 | 98 | 193-197 | 5.44 | 88-93 |
| cap 210 | 1749 | 1046 | 97 | 184 | 5.70 | 85 |
| cap 190 | 1683 | 1020 | 95 | 174 | 5.87 | 86 |
| **cap 190 + sclk 5** | 1683 | **1016** | **94** | **171** | **5.96** | 79 |
| sclk 4, mclk 2 | 1546 | 1000 | 93 | 154 | 6.52 | 86 |
| cap 170 (+/- sclk 5) | 1546 | 991-993 | 92 | 156 | 6.33 | 77-80 |
| cap 160 | 1546 | 973 | 90 | 151 | 6.45 | 79 |
| cap 150 | 1546 | 951 | 88 | 141 | 6.74 | 77 |
| cap 140 | 1372 | 924 | 86 | 132 | 7.04 | 74 |
| sclk 3, mclk 2 | 1372 | 911 | 85 | 118 | 7.76 | 74 |
| cap 125 | 1372 | 888 | 82 | 119 | 7.50 | 73 |
| sclk 2, mclk 2 | 1134 | 783 | 73 | 88 | 8.92 | 67 |
| cap 100 | 1134 | 777 | 72 | 97 | 8.03 | 66 |
| `low` | 700 | 471 | 44 | 58 | 8.17 | 59 |

Pareto fronts (tok/s versus tok/J, all settings): decode: default -> cap 190 -> cap 170 -> cap 160 -> sclk 5 -> cap 150 ->
cap 140 -> cap 125 -> sclk 4 -> cap 100 -> sclk 3 -> sclk 2; prefill: default -> sclk 5 -> cap 210 -> cap 190 (+sclk 5) ->
sclk 4 -> cap 150 -> sclk 3 -> sclk 2. Manual clock states dominate caps for prefill below 1546 MHz (sclk 3: 7.76 tok/J at
911 tok/s versus cap 125: 7.50 at 888); in decode they are equivalent (the firmware picks the same states under a cap).

**Best setting at >= 95 % of max decode speed:** `manual`, `pp_dpm_sclk` = 5, `pp_dpm_mclk` = 2: 107.7 tok/s (95.2 %),
0.711 tok/J (+18.5 %). With `power1_cap` 190 W added it is the best compromise for a chat server (decode unchanged,
prefill 94 % speed at +20 % tok/J).

## Qwen4-35B-A3B UD-IQ4_XS (7052 of 10240 experts in VRAM)

| Setting | Decode tok/s | Board W | tok/J | Prefill tok/s | Board W | tok/J |
|---|---:|---:|---:|---:|---:|---:|
| default (3 runs, median) | 104.4 | 179 | 0.580 | 1049 | 218 | 4.79 |
| cap 190 | 104.4 | 176 | 0.593 | 988 | 181 | 5.46 |
| cap 150 | 97.7 | 150 | 0.651 | 928 | 138 | 6.75 |
| cap 125 | 92.5 | 123 | 0.750 | 874 | 116 | 7.49 |
| cap 100 | 87.7 | 99 | 0.884 | 764 | 97 | 7.88 |
| **sclk 5, mclk 2** | **101.6** | **145** | **0.703** | **1031** | 196 | 5.26 |
| sclk 4, mclk 2 | 96.9 | 114 | 0.847 | 970 | 153 | 6.34 |
| sclk 3, mclk 2 | 86.9 | 91 | 0.958 | 892 | 119 | 7.52 |
| sclk 2, mclk 2 | 75.7 | 71 | 1.071 | 766 | 90 | 8.54 |
| `low` | 43.7 | 47 | 0.932 | 453 | 57 | 8.01 |

Same picture: best at >= 95 % of max decode is sclk state 5 (97 %, 0.70 tok/J, +21 %). (GPU board only: this model also
runs about 3 % of its routed experts on the CPU, whose energy is not in these numbers.)

# 2. Comparison with the RTX 3060 (170 W)

Sources: NVIDIA lists the GeForce RTX 3060 at **170 W graphics card power**
([NVIDIA RTX 3060 family specifications](https://www.nvidia.com/en-us/geforce/graphics-cards/30-series/rtx-3060-3060ti/));
the only published 3060 run of the models used here is Strata's community benchmark
`docs/bench-results/2026-10-09-community-rtx-3060-0141` (one RTX 3060 12 GB, driver 610.62, `power.limit` 170 W, Strata
0.1.41, Windows; `measurements.csv` gives `gpu_power_w_max` per condition from 1 Hz `nvidia-smi` samples). There is no
published 3060 run of Qwen4-35B-A3B IQ2_S / UD-IQ4_XS (the IQ2_S file, 13.4 GB, does not fit in 12 GB).

Like-for-like model (Qwen3.8-Flash-Next Q2_0, MTP, 3060-protocol launch settings; our build `strata-flash.p4`; decode:
3 x 256 tokens after a short prompt; prefill: 4011-token prompts):

| | RTX 3060 (published) | Radeon VII default | Radeon VII sclk 5 | Radeon VII sclk 4 | Radeon VII cap 150 |
|---|---:|---:|---:|---:|---:|
| Decode tok/s | 45.3 (128-token prompt) | 51.4 | 49.9 | 47.4 | 51.0 |
| Decode board W | max 149 (limit 170) | 162 | 127 | 103 | 140 |
| Decode tok/J | >= 0.30 (0.27 at 170 W) | 0.32 | 0.39 | **0.46** | 0.37 |
| Prefill 4K tok/s | 882 | 558 | 543 | 511 | 486 |
| Prefill board W | max 167 | 214 | 194 | 153 | 141 |
| Prefill tok/J | >= 5.3 (5.2 at 170 W) | 2.6 | 2.8 | 3.3 | 3.4 |

The 3060 figures use its maximum 1 Hz power sample, so they are lower bounds of its tok/J; for decode its true average
could be lower than 149 W. To match the Radeon VII at sclk 4 (0.46 tok/J) while decoding 45 tok/s, the 3060 would have
to average 99 W.

For the Qwen4 models, expressed against a 3060 drawing its 170 W: the Radeon VII decode efficiency is equivalent to a 3060
running IQ2_S at **102 tok/s** (default, 0.60 tok/J), **121 tok/s** (sclk 5, 0.71) or **146 tok/s** (sclk 4, 0.86); with 4
concurrent chats at sclk 5 (1.14 tok/J) to 193 tok/s. Prefill at 8K (4.95-6.5 tok/J) corresponds to a 3060 reading
840-1110 tok/s at 170 W.

# 3. Concurrent serving with Strata batch slots

IQ2_S, 512-token chats, 2 bursts per point (median [range]); `pN` = `"parallel": N`, `m1` = `--batch-mtp`:

| Config | Clients | Aggregate tok/s | Per-request tok/s (min) | TTFT med / max s | Last request done s | Board W | tok/J |
|---|---:|---:|---:|---:|---:|---:|---:|
| p1 (one at a time) | 1 | 104.9 [102.0-107.8] | 108.8 | 0.19 / 0.34 | 5.0 | 191 | 0.57 |
| p1 | 2 | 103.0 | 108.9 | 2.65 / 5.25 | 9.9 | 185 | 0.56 |
| p1 | 4 | 104.8 | 110.7 | 7.66 / 15.3 | 19.5 | 188 | 0.56 |
| p1 | 8 | 104.3 | 111.3 | 17.9 / 34.6 | 39.3 | 188 | 0.56 |
| p2 | 2 | 114.7 | 58.6 (58.0) | 0.20 / 0.30 | 8.9 | 152 | 0.76 |
| p2 m1 | 2 | **131.7** | 67.4 (66.5) | 0.18 / 0.32 | 7.8 | 164 | 0.81 |
| p4 | 4 | **153.2** | 39.5 (38.7) | 0.38 / 0.72 | 13.4 | 159 | 0.97 |
| p4 m1 | 4 | 142.9 | 37.3 (35.8) | 0.38 / 0.75 | 14.4 | 162 | 0.88 |
| p4, sclk 5 | 4 | 145.6 | 37.5 (36.7) | 0.41 / 0.75 | 14.1 | 128 | **1.14** |
| p8 (32K ctx: 19 % experts evicted) | 1 / 4 / 8 | 91.6 / 141.8 / 150.1 | 93.1 / 36.6 / 19.5 | 0.92 / 1.87 (8) | 27.4 | 150 | 1.00 |
| p8 m1 (32K) | 1 / 4 / 8 | 91.8 / 130.8 / 130.0 | - / 34.3 / 17.1 | | 31.5 | 152 | 0.86 |
| **p8, 8K ctx** | 1 / 4 / 8 | 108.7 / 152.7 / **163.4** [162.8-164.0] | 110.6 / 39.4 / 21.2 (20.7) | 0.84 / 1.71 (8) | 25.2 | 159 | **1.03** |
| p8 m1, 8K ctx | 1 / 4 / 8 | 108.4 / 143.1 / 142.0 | 110.3 / 37.2 / 18.5 | 0.89 / 1.79 (8) | 28.9 | 162 | 0.88 |

UD-IQ4_XS:

| Config | Clients | Aggregate tok/s | Per-request tok/s (min) | TTFT max s | Board W | tok/J |
|---|---:|---:|---:|---:|---:|---:|
| p1 | 1 / 2 / 4 / 8 | 100.1 / 97.0 / 101.3 / 97.8 | 103.9 / 102 / 111 / 107 | 0.36 / 5.8 / 16.0 / 37.7 | 180-183 | 0.54-0.57 |
| p2 m1 | 2 | 120.7 | 62.6 (60.4) | 0.35 | 157 | 0.78 |
| p4 | 4 | **136.4** | 35.3 (34.5) | 0.87 | 154 | 0.89 |
| p4 m1 | 1 / 4 | 93.3 / 133.5 | 94.8 / 35.1 | 0.87 | 157 | 0.85 |
| p8 m1 (32K) | 1 / 4 / 8 | 89.8 / 129.1 / 131.8 | 91.3 / 33.7 / 17.4 | 1.95 | 153 | 0.86 |
| p8 m1, 8K ctx | 1 / 4 / 8 | 96.6 / 137.2 / 136.9 | 98.3 / 35.9 / 18.0 | 1.94 | 157 | 0.87-0.90 |

Notes:

- With one slot (the default) Strata serves strictly one request at a time: aggregate stays at the single-stream speed
  and the eighth client waits 35 s for its first token.
- Every slot is a full session (0.44 GiB at 32K, 0.16 GiB at 8K context). On IQ2_S 2-4 slots at 32K still leave all 10240
  experts in VRAM, 8 slots at 32K do not (8281 slots: single-stream 109 -> 92 tok/s). On UD-IQ4_XS every slot costs expert
  cache (7052 -> 6432 -> 5810 -> 4565 slots for p1/p2/p4/p8 at 32K), so its single-stream speed drops 4-10 %.
- `--batch-mtp` adds one MTP proposal per slot and window: windows grow from ~2 to ~3.3 rows (2 slots) and from ~8 to
  ~6.7 rows with 69 % accepted (8 slots), but a window's cost grows almost linearly with its rows (next section), so the
  draft only pays at 2 clients.
- Batching also lowers energy per token: 4 clients on p4 at sclk 5 give 1.14 tok/J, 1.9x the single-stream default.

**Best configuration:** IQ2_S `"parallel": 4` at 32K context without `--batch-mtp` (153 tok/s for 4 chats, single
stream unchanged), or `"parallel": 8` only with a short context (`--max-context` 8192-16384: 163 tok/s for 8 chats,
TTFT under 1.8 s instead of 35 s). For exactly two users `--batch-mtp` with 2 slots (132 tok/s). UD-IQ4_XS: `"parallel": 4`
(136 tok/s), more slots do not add throughput.

## gfx906 bottleneck in batched decode (for kernel work)

Engine `strata batch:` lines (per verify window, IQ2_S, all experts resident, no CPU or PCIe experts):

| Rows per window | ms / window | of which run | commit (GDN state) | ms per row | rows/s |
|---:|---:|---:|---:|---:|---:|
| 1 (solo, MTP off) | ~14 | | | 14 | ~70 |
| 1.99 | 16.7 | 15.3 | 1.35 | 8.4 | 117 |
| 3.97 | 24.6 | 21.9 | 2.61 | 6.2 | 161 |
| 7.89 | 45.5 | 40.3 | 5.13 | 5.8 | 173 |
| 6.7 (8 slots + MTP, 69 % accepted) | 45.1 | 38.7 | 2.84 (+3.6 emit) | 6.7 | 149 |

- Window time is about 9.5 ms fixed + 4.6 ms per row: the dense weights are shared, but the routed experts (8 of 256
  per token per layer, mostly distinct between conversations) are re-read per row; the bytes of one row's experts at
  IQ2_S are a few hundred MB, i.e. well under 1 ms at the card's ~0.8 TB/s, so the per-row cost is 5x+ the bandwidth floor:
  the multi-row expert and attention kernels on gfx906 process rows without enough reuse or parallelism (launch- and
  latency-bound, like the single-stream window measured in `report-qwen4-gfx906.md`: ~1650 kernels per window).
- The GDN commit grows linearly (0.65 ms per row, 11 % of an 8-row window); `STRATA_BATCH_SELF_COMMIT=1` (documented
  opt-in: a one-row-per-slot window advances the GDN state itself) and `STRATA_QSA_SLOTS=1` (one QSA launch over all rows)
  are untested candidates.
- Throughput therefore saturates at ~165-175 rows/s, and per-request speed with 8 clients is 21 tok/s.
- Separately, single-stream decode keeps the GPU at 99 % busy and 188 W at 1801 MHz: the power is spent by many short,
  latency-bound kernels at top clock/voltage. Fewer, fused kernels would raise both speed and tok/J; until then, a lower
  sclk state is free efficiency.

# 4. llama.cpp `llama-server -np N`

Same client, same prompts (with `ignore_eos`), 2 bursts per point; per-request tok/s matches the server's own
`predicted_per_second`:

| Engine / config | Clients | Aggregate tok/s | Per-request tok/s | TTFT max s | Board W | tok/J |
|---|---:|---:|---:|---:|---:|---:|
| llama.cpp IQ2_S, `-np 1`, MTP (draft-mtp, n-max 3) | 1 | 56.6 / 63.4 | 58.7 / 66.4 | 0.38 | 154-161 | 0.37-0.43 |
| same | 4 (queued) | 64.4 / 67.6 | 66.9 / 70.8 | 24.1 | 154-162 | 0.42 |
| llama.cpp IQ2_S, `-np 8`, no MTP | 1 | 56.2 [56.1-56.2] | 60.2-62.0 | 0.88 | 130-132 | 0.47 |
| same | 2 | 49.2 / 50.1 | 25.4-25.8 | 0.67 | 107 | 0.46 |
| same | 4 | 124.6 / 128.4 | 32.9-33.9 | 0.89 | 149-154 | 0.84 |
| same | 8 | 129.0 / 133.3 | 17.0-17.5 | 1.63 | 136-141 | 0.95 |
| llama.cpp IQ2_S, `-np 4`, MTP | 4 | 87.5 / 68.9 | 19.7-23.7 | 1.35 | 105-127 | 0.66-0.69 |
| llama.cpp IQ2_S, `-np 8`, MTP | 8 | 102.9 / 104.6 | 14.5 | 2.44 | 120-126 | 0.83-0.86 |
| llama.cpp UD-Q4_K_XL `--n-cpu-moe 20`, `-np 8` | 1 / 4 / 8 | 35.5 / 68.7 / 72.9 | 38.5 / 18.0 / 9.5 | 2.56 | 62-76 (+CPU) | 0.51 / 1.02 / 1.16* |
| **Strata IQ2_S p1 / p4 / p8 8K** | 1 / 4 / 8 | **104.9 / 153.2 / 163.4** | 108.8 / 39.5 / 21.2 | 0.34 / 0.72 / 1.71 | 159-191 | 0.57 / 0.97 / 1.03 |
| **Strata UD-IQ4_XS p1 / p4** | 1 / 4 | **100.1 / 136.4** | 103.9 / 35.3 | 0.36 / 0.87 | 154-183 | 0.57 / 0.89 |

\* GPU board only; this configuration runs 20 of 40 layers' experts on the CPU, whose power is not counted, so its tok/J is
not comparable.

- Single stream: Strata is 1.7-1.9x faster than llama.cpp on the same IQ2_S class (105-109 vs 57-66 tok/s with MTP);
  llama.cpp draws less (130-160 W), so its tok/J is 0.37-0.47 versus Strata's 0.57-0.60 (0.71 at sclk 5).
- With 8 clients llama.cpp reaches 129-133 tok/s aggregate (0.95 tok/J), Strata 163 tok/s (1.03 tok/J, 8 slots at 8K).
  llama.cpp's MTP hurts under concurrency (8 clients: 104 tok/s with MTP vs 131 without), like Strata's `--batch-mtp`.
- Oddity: llama.cpp with `-np 8` and 2 clients is slower in aggregate (50 tok/s) than one client (56 tok/s), in both bursts;
  not investigated (two-row MUL_MAT_ID path of this build).
- With `-np 1` llama.cpp queues requests like Strata p1: with 4 clients the last one waits 24 s for its first token.


# Recommended settings (proposals; nothing was made persistent)

For a decode-dominated chat server on this card (run as root, revert with `echo auto > .../power_dpm_force_performance_level`
and `echo 250000000 > .../power1_cap`):

```
D=/sys/class/drm/card1/device; H=$(ls -d $D/hwmon/hwmon*)
echo manual > $D/power_dpm_force_performance_level
echo 5 > $D/pp_dpm_sclk          # 1683 MHz (state 4 = 1546 MHz for max tok/J at ~90 % speed)
echo 2 > $D/pp_dpm_mclk          # 1000 MHz HBM (800 MHz saves nothing)
echo 190000000 > $H/power1_cap   # 190 W: prefill -6 % speed, +20 % tok/J
```

- Expected: decode -5 %, +18 % tok/J; prefill -6 %, +20 % tok/J; 4 concurrent chats +17 % tok/J.
- Leave the fan on auto (100 % fan: +2-3 % prefill tok/J only).
- Strata: `"parallel": 4` (IQ2_S and UD-IQ4_XS) at 32K context, no `--batch-mtp` unless traffic is exactly two users;
  `"parallel": 8` only with a context of 8-16K.

# Not verified / limits

- CPU and DRAM energy (no RAPL in the VM): UD-IQ4_XS, Flash Q2_0 and llama.cpp `--n-cpu-moe` use CPU experts.
- Decode tok/J with long contexts (all decode measurements start from a ~70-token prompt).
- Output equality across clock settings was not hashed (MTP acceptance agrees within 0.5 %; clocks do not change the
  arithmetic, but the engine is not run with `--deterministic` here).
- Settings were applied at runtime on a loaded server; long-term stability of manual clock states (hours) not tested.
- llama.cpp `-np 2` with MTP (queued run lost to a library-path error, not repeated); `STRATA_BATCH_SELF_COMMIT`, `STRATA_QSA_SLOTS`, `--batch` with prompt-heavy traffic, and `"parallel": 8` without
  `--batch-mtp` on UD-IQ4_XS at 8K were not measured.
