# Measured results (see the repository's docs/ for methods)

Host: Xeon E5-2697 v4 (VM with 15 cores, AVX2), DDR4-2400 4 channels, X99 board (PCIe 3.0), Proxmox VM, Ubuntu 26.04, kernel 7.0, ROCm 10.1 community build.

## Decode with and without the patch series (Radeon VII, one session, tok/s)

Median of three interleaved runs per arm; full ranges and method in the repository's `docs/decode-table.md`.

| Model | Harness | Community image | Patch series 0001-0037 | + overdrive (1900 / 1200 MHz, 1130 mV) |
|---|---|---:|---:|---:|
| Qwen4-35B-A3B UD-IQ4_XS | bench, short prompt | 85.7 | 113.1 | 118.3 |
| Qwen4-35B-A3B UD-IQ4_XS | bench, after a 4K prompt | 36.7 | 83.8 | 87.4 |
| Qwen4-35B-A3B UD-IQ4_XS | 6 served chats | 96.2 | 123.5 | 125.0 |
| Qwen4-35B-A3B GSQ-RCO IQ2_S (all experts in VRAM) | bench, short prompt | 111.8 | 138.4 | 147.9 |
| Qwen4-35B-A3B GSQ-RCO IQ2_S | bench, after a 4K prompt | 84.1 | 123.9 | 131.2 |
| Qwen4-35B-A3B GSQ-RCO IQ2_S | 6 served chats | 109.5 | 145.7 | 156.4 |
| Qwen3.8-Flash-Next Q2_0 | bench, short prompt | 45.7 | 50.6 | 52.5 |
| Qwen3.8-Flash-Next Q2_0 | 6 served chats | 47.8 | 52.2 | 53.4 |
| Qwen3.8-Flash-Next IQ3_S | bench, short prompt | 36.1 | 37.9 | 39.7 |
| Qwen3.8-Flash-Next IQ3_S | 6 served chats | 39.5 | 40.9 | 42.2 |

Other Qwen4 figures (Radeon VII, patch series): prompt 1267 / 1288 tok/s at 4K / 32K on UD-IQ4_XS and 1268 / 1374 on IQ2_S (community image on a Pro VII: about 590 / 700); 8 concurrent chats on IQ2_S: 163 tok/s aggregate. The same UD-IQ4_XS model on two RTX 3060 served a production median of 124 tok/s (another harness).

Quality of IQ2_S against UD-IQ4_XS on a small set: GSM8K 0.975 vs 0.950, HumanEval 0.927 vs 0.951; long-document QA 20/20 for both.

## Qwen3.8-Flash-Next Q2_0 under the single-RTX-3060 community protocol (512 / 4K / 32K prompts)

| | Radeon VII (series) | Community image | RTX 3060 12 GB (published) |
|---|---|---|---|
| Decode tok/s | 53.3 / 53.2 / 50.3 | 38.7 / 37.9 / 35.4 (Pro VII) | 44.6 / 42.9 / 41.8 |
| Prompt tok/s (patches 0001-0045) | 393 / 1002 / 1086 | 148 / 431 / 459 (Pro VII) | 418 / 882 / 981 |
| Decode tok/J | 0.32 (default), 0.46 (sclk 1546 MHz) | - | at least 0.30 |
| Prompt tok/J | 2.6-3.3 | - | at least 5.3 |

## llama.cpp, Qwen4-35B-A3B

- IQ2-class GGUFs fully in VRAM: decode 60-66 tok/s with the patches, chat with MTP 71.7-76.4 (Radeon VII).
- UD-Q4_K_XL with `--n-cpu-moe 16-20`: 42-47 tok/s (MTP), against 20-28 (30-35 with MTP) published for one RTX 3060 with more experts on the CPU.

## Energy (Radeon VII, Qwen4 IQ2_S)

| Setting | Decode tok/s | W | tok/J |
|---|---:|---:|---:|
| Default (auto, 250 W) | 113 | 188 | 0.60 |
| sclk 1683 MHz + mclk 1000 MHz + 190 W | 108 | 151 | 0.71 |
| sclk 1546 MHz | 101 | 118 | 0.86 |
| 4 concurrent chats, sclk 1683 MHz | 146 aggregate | - | 1.14 |

## Radeon VII vs Radeon Pro VII

Same binaries and window hashes. The Radeon VII is 4-5 % faster in decode at equal acceptance (higher clocks), 812-824 vs 765 GB/s HBM copy, 12.6 vs 11.2 TFLOPS SGEMM.
