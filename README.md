# gfx906-stack

Support, recipes and optimization for AMD **gfx906** GPUs (Vega 20): Radeon VII, Radeon Pro VII and Instinct MI50/MI60.

Goal: make these cards run modern quantized MoE models well (Qwen4-35B-A3B, Qwen3.8-Flash, DeepSeek V4.1 Flash) and perform above an RTX 3060 where their hardware allows it. Text generation is bandwidth-bound, and here there is ~1 TB/s of HBM2.

| Directory | Contents |
|---|---|
| `host/` | Passthrough on Proxmox (vfio, vendor-reset, framebuffer) and validation of the Radeon VII |
| `rocm/` | ROCm for gfx906: `sramecc+` and `sramecc-` objects (TheRock#9127), rocBLAS rebuild |
| `engines/strata/` | Patch series on top of the Strata commit pinned in `UPSTREAM`, one per change, each measured with A/B and parity |
| `engines/strata-dsv41/` | DeepSeek V4.1 (ds4) engine recovered and built for gfx906 |
| `engines/llama.cpp/` | gfx906 tweaks for llama.cpp (HIP and Vulkan) |
| `bench/` | A/B harness, parity check (`--window-hashes`) and microbenchmarks |
| `ci/` | Nightly tests on real hardware: HIP and Vulkan correctness, GPU health, performance |
| `docs/` | Reports and compatibility matrix |

## Current results

One Radeon Pro VII, Strata v0.2.31 with patches 0001-0011.

| Model | Before | Now | Output |
|---|---:|---:|---|
| Qwen4-35B-A3B UD-IQ4_XS, generation with MTP (spec 4) | 78.4 tok/s | 92-93 tok/s | bit-for-bit identical |
| Qwen4-35B-A3B GSQ-RCO IQ2_S, all in VRAM | 107.8 tok/s | 123-126 tok/s | bit-for-bit identical |
| Qwen4, 32K prompt | 426 tok/s | 764 tok/s | with `--prefill auto:16384` |

Details and methodology are in `docs/`:

- [Qwen4-35B-A3B on Radeon Pro VII with Strata: profiling, A/B and optimizations](docs/report-qwen4-gfx906.md)
- [Phase 0: Qwen3.8-Flash-Next and DeepSeek-V4.1-Flash on Radeon Pro VII](docs/report-phase0-flash-deepseek.md)

## Way of working

- No diverging forks: patches on top of a pinned commit. When moving to a new version the series is rebased and the patches accepted upstream are dropped.
- Each patch carries its measurement (before, after and repetitions) and the parity test.
- Whatever is useful to everyone is sent to Strata, llama.cpp or ML-gfx906.
