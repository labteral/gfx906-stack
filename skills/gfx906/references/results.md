# Measured results (see the repository's docs/ for methods)

Host: Xeon E5-2697 v4 (VM with 15 cores, AVX2), DDR4-2400 4 channels, X99 board (PCIe 3.0), Proxmox VM, Ubuntu 26.04, kernel 7.0, ROCm 10.1 community build.

## Qwen4-35B-A3B, Strata, one card

| Model / mode | Community image | With the patch series | Reference |
|---|---:|---:|---|
| UD-IQ4_XS, bench, MTP spec 4 (Pro VII) | 78.4 | 94.9 | - |
| UD-IQ4_XS, bench (Radeon VII) | 80.8 | 113-115 | - |
| UD-IQ4_XS, served 512-token chats (Radeon VII) | 76-107 | 120-142 | same model on 2x RTX 3060: median 124 |
| GSQ-RCO IQ2_S, all experts in VRAM, bench (Radeon VII) | 114 | 138-143 | - |
| Prompt 32K, UD-IQ4_XS / IQ2_S (Radeon VII) | ~700 | 1259 / 1343 | - |
| 8 concurrent chats, IQ2_S, `parallel 8` (Radeon VII) | - | 163 tok/s aggregate | - |

Quality of IQ2_S against UD-IQ4_XS on a small set: GSM8K 0.975 vs 0.950, HumanEval 0.927 vs 0.951; long-document QA 20/20 for both.

## Qwen3.8-Flash-Next Q2_0 under the single-RTX-3060 community protocol (512 / 4K / 32K prompts)

| | Radeon VII (series) | Community image | RTX 3060 12 GB (published) |
|---|---|---|---|
| Decode tok/s | 52-56 | 38.7 / 37.9 / 35.4 (Pro VII) | 44.6 / 42.9 / 41.8 |
| Prompt tok/s | 278 / 832 / 939 | 148 / 431 / 459 (Pro VII) | 418 / 882 / 981 |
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
