# gfx906-stack

Support, recipes and optimization for AMD **gfx906** GPUs (Vega 20): Radeon VII, Radeon Pro VII and Instinct MI50/MI60.

Goal: make these cards run modern quantized MoE models well (Qwen4-35B-A3B, Qwen3.8-Flash, DeepSeek V4.1 Flash) and perform above an RTX 3060 where their hardware allows it. Text generation is bandwidth-bound, and here there is ~1 TB/s of HBM2.

| Directory | Contents |
|---|---|
| `skills/gfx906/` | Agent skill (SKILL.md + references) that teaches a coding agent to set up, validate and optimise inference on gfx906 cards with this repository |
| `host/` | Passthrough on Proxmox (vfio, vendor-reset, framebuffer) and validation of the Radeon VII |
| `rocm/` | ROCm for gfx906: `sramecc+` and `sramecc-` objects (TheRock#9127), rocBLAS rebuild |
| `engines/strata/` | Patch series on top of the Strata commit pinned in `UPSTREAM`, one per change, each measured with A/B and parity |
| `engines/llama.cpp/` | llama.cpp patches for GCN/gfx906 (multi-row MMVQ for MoE experts) and benchmark scripts |
| `engines/strata-dsv41/` | DeepSeek V4.1 (ds4) engine recovered and built for gfx906 |
| `bench/` | A/B harness, parity check (`--window-hashes`), server benchmarks and microbenchmarks (see `bench/README.md`) |
| `docker/` | Reproducible Strata image for gfx906: pinned upstream + this patch series + strata-dsv41 (`docker/strata-gfx906/`) |
| `serve/` | Production recipe: systemd + Docker service running the optimized Strata engine with an OpenAI API, and a wrapper to run benchmarks on the same card |
| `profiling/` | Working rocprofv3 recipe for Strata, minimal deadlock reproducer and draft upstream bug report |
| `ci/` | Nightly tests on real hardware: HIP and Vulkan correctness (`test-backend-ops`), Strata output parity, GPU health, performance (see `ci/README.md`) |
| `docs/` | Reports |

## Quick start

1. Host: follow `host/proxmox/README.md` to pass the card through to a Linux VM (or use bare metal with the in-kernel `amdgpu` driver).
2. Build the engine image: `docker/strata-gfx906/build.sh` (about 20 minutes with 8 jobs).
3. Check the card and the stack: `host/validate-radeon-vii.sh` (works for Radeon VII and Radeon Pro VII / MI50).
4. Benchmark and verify parity: see `bench/README.md`.

## Current results

One Radeon Pro VII (16 GB HBM2), Strata v0.2.31 with patches 0001-0033 ("own build"; Flash-Next and DeepSeek rows were measured with 0001-0007) against the released image (engine 0.1.80). Decode in tok/s, single user.

| Model | Harness | Image | Own build | Reference | Output |
|---|---|---:|---:|---|---|
| Qwen4-35B-A3B UD-IQ4_XS (CPU expert pool) | bench mode, 62-token prompt, 256 tokens, MTP `--spec 4` | 77.9 | 94.9 | - | bit-for-bit identical |
| same | `--serve`, 6 chat prompts x 512 tokens (median, phase 1 build) | 93.0 | 115.0 | 2x RTX 3060: 124 (HTTP, other harness) | - |
| Qwen4-35B-A3B GSQ-RCO IQ2_S (all experts in VRAM) | bench mode, as above | 108.8 | 132.6 | - | bit-for-bit identical |
| same | `--serve`, 6 chat prompts (phase 1 build) | 105.5 | 124.3 | - | - |
| Qwen3.8-Flash-Next Q2_0 | single-RTX-3060 community protocol, 512 / 4096 / 32768 prompt | 38.7 / 37.9 / 35.4 | 53.1 / 52.4 / 48.8 | 1x RTX 3060: 44.6 / 42.9 / 41.8 | - |
| DeepSeek-V4.1-Flash Mix-128G (experts on the CPU) | 256 tokens | llama.cpp 6.1 | strata-dsv41 (gfx906 port) 13.1 | RTX 3090 strata-dsv41: 13.5 | - |

- Phase 3 (server, single-RTX-3060 protocol at 512 / 4K / 32K): Flash-Next Q2_0 decode 58.6 / 57.4 / 52.4 tok/s against 44.6 / 42.9 / 41.8 on one RTX 3060 (+31-37 %); prefill 150 / 491 / 528 against 418 / 882 / 981. Qwen4 UD-IQ4_XS prefill 447 / 915 / 920 and IQ2_S 464 / 915 / 943 tok/s with the int8 expert paths (0017, 0018: not bitwise, switchable).
- In production (Radeon VII, `serve/`, Qwen4 UD-IQ4_XS with MTP): 512-token chat answers decode at 120-142 tok/s; the same model on two RTX 3060 served a median of 124 tok/s.
- Phase 6 (Radeon VII, patches 0030-0033): prefill +16-28 % over phase 5. Qwen4 UD-IQ4_XS 1244 / 1259 tok/s at 4K / 32K, IQ2_S 1264 / 1343, Flash-Next Q2_0 under the single-RTX-3060 protocol 221 / 776 / 863 tok/s at 512 / 4K / 32K (0.53x / 0.88x / 0.88x of the RTX 3060, up from 0.36-0.56x), while its decode stays at 52-56 tok/s against 42-45. Decode is bitwise against phase 5; prompts of 512 tokens or more change bits through the W8A8 GEMM (`STRATA_GFX906_GEMM=1` restores the FP16 path). Quality: long-document QA 20/20 with KL within run-to-run noise, GSM8K 0.95, HumanEval 0.927.
- Phase 5 (Radeon VII, patches 0021-0029, decode bitwise against 0020): Qwen4 GSQ-RCO IQ2_S decode 133.4 -> 137.9 tok/s, UD-IQ4_XS 112.4 -> 114.0; prefill +5-7 % at 4K and 32K on Qwen4 and +10 % on Flash-Next Q2_0 (620 / 679 tok/s at 4K / 32K) with the own FP16 GEMM. The opt-in W8A8 path (`STRATA_GFX906_GEMM=2`) adds +23-30 % prompt speed and is not on by default until its long-prompt quality is measured.
- Phase 4 (Radeon VII): short-prompt prefill on Flash-Next Q2_0 rises from 176 to 260 tok/s at 512 tokens and on Qwen4 UD-IQ4_XS from 437 to about 590 (experts used by few tokens are computed on the CPU instead of being copied over PCIe 3.0; `STRATA_PREFILL_CPU_SHARE=0` disables it). Single-RTX-3060 protocol on Flash-Next Q2_0 at 512 / 4K / 32K: decode 56.0 / 58.9 / 53.0 tok/s against 44.6 / 42.9 / 41.8; prefill 224 / 565 / 616 against 418 / 882 / 981. Long-document QA (8K and 17K tokens, 20 questions): 20/20 correct, KL against the community image within its own run-to-run noise.
- Correction: patches 0017 and 0018 also change the path of short prompts (window hashes differ from the image; top-1 agreement 92-93 %, the same range as `--kv int8`). Their switches `STRATA_GFX906_I8_Q4K=0` and `STRATA_GFX906_I8_IQDOWN=0` restore the bitwise image behaviour.
- Prefill: Qwen4 32K prompt 426 -> 811 tok/s with `--prefill auto:16384` and patch 0015 (long-prompt BF16 GEMMs through FP16; not bitwise, top-1 agreement 61/64 after a 32K prompt). On Flash-Next Q2_0 the RTX 3060 still wins prefill by 2-3x (418 / 882 / 981 against 148-152 / 431 / 459 tok/s at 512 / 4096 / 32768 tokens): gfx906 has no tensor cores.
- llama.cpp master + `engines/llama.cpp` patch 0001 (HIP): Qwen4-35B-A3B decode 60-63 tok/s for IQ2-class GGUFs fully in VRAM (+9-16 %), 42-47 tok/s for UD-Q4_K_XL with experts on the CPU; public single-RTX-3060 figures for the same model class are 20-28 tok/s (30-35 with MTP), see `docs/report-llamacpp.md`.
- With the own build (patches 0001-0007 for this model), Flash-Next Q2_0 decode on the Pro VII beats one RTX 3060 by 19-24 %.
- Energy (Radeon VII, board power at 10 Hz, `docs/report-serving-power.md`): Qwen4-35B-A3B IQ2_S decode gives 0.60 tok/J at the default settings, 0.71 tok/J with sclk state 5 + a 190 W cap at 95 % of the speed, and 1.14 tok/J with 4 concurrent clients (Strata `"parallel": 4`). On Flash-Next Q2_0 the Radeon VII decodes at 51.4 tok/s and 0.32 tok/J against 45.3 tok/s and >= 0.30 tok/J for the published RTX 3060 run; for prefill the RTX 3060 is about 2x more efficient per joule.

Details and methodology are in `docs/`:

- [Qwen4-35B-A3B on Radeon Pro VII with Strata: profiling, A/B and optimizations](docs/report-qwen4-gfx906.md)
- [Phase 0: Qwen3.8-Flash-Next and DeepSeek-V4.1-Flash on Radeon Pro VII](docs/report-phase0-flash-deepseek.md)
- [Phase 1: more kernels, Qwen4 variants that fit in 16 GB, single-RTX-3060 protocol, system knobs](docs/report-phase1-gfx906.md)
- [Phase 2: Q6_K and Q5_K head kernels, IQ2_XXS experts on the fused kernel, long-prompt GEMMs, DFlash2 diagnosis](docs/report-phase2-gfx906.md)
- [llama.cpp on gfx906: HIP vs Vulkan, MoE expert MMVQ patch, single-RTX-3060 references](docs/report-llamacpp.md)
- [Phase 3: int8 prefill for IQ4_XS and IQ2/IQ3 experts, QSA attention defaults, CPU pool analysis](docs/report-phase3-gfx906.md)
- [Phase 4: prefill CPU share on gfx906, long-document quality check, Radeon VII vs Radeon Pro VII](docs/report-phase4-gfx906.md)
- [Phase 6: W8A8 prefill GEMM and tiled QSA attention by default, multi-column IQ4_XS GEMV (patches 0030-0033)](docs/report-phase6-gfx906.md)
- [Phase 5: integration of decode kernel fusion and the own prefill GEMM (patches 0021-0029)](docs/report-phase5-gfx906.md)
- [Decode kernels: multi-column IQ4_XS GEMV and grouped-expert latency analysis](docs/report-decode-kernels.md)
- [Decode kernel fusion: 1249 -> 784 graph nodes per verify window, bitwise](docs/report-decode-fusion.md)
- [Prefill GEMM for gfx906: FP16 v_dot2 (1.36-1.43x rocBLAS) and opt-in W8A8 v_dot4 (2.5-2.6x)](docs/report-prefill-gemm.md)
- [Platform: target-ID compatibility (sramecc+ / sramecc-), CI on real hardware, rocprofv3, driver notes](docs/report-stack.md)
- [Serving and energy: tokens per joule vs power cap and clocks, concurrency with Strata batch slots and llama.cpp -np](docs/report-serving-power.md)

## Use it as an agent skill

`skills/gfx906/` is a skill for coding agents (Claude Code and other agents that read `SKILL.md`). With it, an agent on a machine with a Radeon VII, Radeon Pro VII, MI50 or MI60 knows how to validate the card, pick and build the engine, apply the patch series, serve a model and run measured A/B optimisations, and it knows what was already tried.

```sh
git clone https://github.com/labteral/gfx906-stack
mkdir -p ~/.claude/skills
cp -r gfx906-stack/skills/gfx906 ~/.claude/skills/
```

Then ask the agent, for example: "I have a Radeon VII; set up Qwen4-35B-A3B and make it as fast as possible."

## Way of working

- No diverging forks: patches on top of a pinned commit. When moving to a new version the series is rebased and the patches accepted upstream are dropped.
- Each patch carries its measurement (before, after and repetitions) and the parity test.
- Whatever is useful to everyone is sent to Strata, llama.cpp or ML-gfx906.

## License

MIT (see `LICENSE`). Patches under `engines/` modify third-party projects and follow their licenses.
