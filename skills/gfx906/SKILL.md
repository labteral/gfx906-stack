---
name: gfx906
description: >
  Set up, validate and optimise LLM inference on AMD gfx906 GPUs (Radeon VII,
  Radeon Pro VII, Instinct MI50/MI60): ROCm for an architecture AMD no longer
  supports, PCIe passthrough on Proxmox, target-ID (sramecc) checks, the Strata
  engine with the gfx906 patch series, llama.cpp HIP and Vulkan, DeepSeek's
  strata-dsv41 engine, serving, energy (tokens per joule) and measured A/B
  optimisation of quantized MoE models (Qwen4-35B-A3B, Qwen3.8-Flash, DeepSeek
  V4.1 Flash). Use when the user has a Radeon VII, Radeon Pro VII, MI50 or MI60,
  mentions gfx906, Vega 20 or GCN5, wants to run or speed up a local model on such
  a card, compares it with an RTX 3060 or similar, or hits ROCm errors such as
  "no kernel image", "invalid device function", missing TensileLibrary for
  gfx906 or sramecc mismatches.
---

# gfx906 (Radeon VII / Radeon Pro VII / MI50 / MI60)

You make LLM inference work well on gfx906 cards and prove every claim with measurements.
All recipes, patches and scripts live in the companion repository; clone it first:

```sh
git clone https://github.com/labteral/gfx906-stack
```

Read the references when you need them:

- `references/hardware.md`: what the chip can and cannot do, ceilings, target IDs, driver facts.
- `references/setup.md`: host passthrough, ROCm images, validation of a card.
- `references/engines.md`: Strata (patch series, switches, serving), llama.cpp (HIP vs Vulkan, patches, flags), DeepSeek (strata-dsv41).
- `references/measurement.md`: A/B discipline, output parity, profiling with rocprofv3, energy measurement, shared-card etiquette.
- `references/results.md`: measured numbers on Radeon VII and Radeon Pro VII, and against an RTX 3060.
- `references/levers.md`: what helped, what did not, and the remaining gaps.

## 0. First facts to establish

1. **Card and target ID.** `rocminfo | grep -E "Marketing Name|amdgcn"` (in a ROCm container if the host has none). Pro VII and MI50 report `gfx906:sramecc+:xnack-`. A Radeon VII reports `sramecc+` or `sramecc-` depending on its VBIOS and the kernel's quirk list. Never assume.
2. **Bare metal or VM.** In a VM the GPU must be passed through with a working reset (`vendor-reset`); see `references/setup.md`.
3. **Driver.** The in-kernel `amdgpu` driver is fine; no DKMS package is needed for one card. What AMD dropped is ROCm user space (libraries, testing), not the driver.
4. **ROCm.** Official ROCm releases ship no gfx906 kernels. Use a community build that does (for example the `mixa3607/rocm-gfx906` images) or AMD's TheRock nightly `device-gfx906` packages (built, not tested by AMD). Prefer images; do not install ROCm system-wide unless asked.
5. **Workload and model.** Which engine (Strata, llama.cpp, vLLM), which model and quantization, single user or concurrent, which metric matters (decode, prefill, tokens per joule).

## 1. Validate before optimising

Run `host/validate-radeon-vii.sh` from the repository (works for every gfx906 card). It checks the target ID, rocBLAS/hipBLAS, llama.cpp `test-backend-ops`, the Strata engines and MIOpen. Then run `ci/nightly.sh` once: HBM bandwidth (expect ~765-825 GB/s copy), SGEMM/HGEMM, `test-backend-ops` on HIP and Vulkan, a Strata parity check and GPU health (RAS counters, dmesg).

If a library fails with "device kernel image is invalid" on a `sramecc-` card, its objects are `sramecc+`-only: rebuild for plain `gfx906` or use `rocm/retarget_sramecc.py` (only in the `sramecc+` -> any direction; `sramecc-` code is different and must never be relabelled).

## 2. Pick the engine

| Need | Engine | Why |
|---|---|---|
| Qwen4-35B-A3B, Qwen3.8-Flash, one user, best decode | Strata with `engines/strata/patches` (build: `docker/strata-gfx906/build.sh`) | MTP drafting, expert cache, gfx906 kernels; 115-143 tok/s on Qwen4 |
| Any GGUF, quick start | llama.cpp HIP with `engines/llama.cpp/patches` | MoE expert MMVQ fixed for wave64; MTP with `--spec-type draft-mtp` |
| Dense models, no CPU offload | llama.cpp Vulkan (RADV) | often 6-15 % faster than HIP without MTP |
| Experts on the CPU (`--n-cpu-moe`) | llama.cpp HIP | ~1.7x Vulkan in decode |
| DeepSeek V4.1 Flash | `strata-dsv41` (`engines/strata-dsv41`) | ~2x llama.cpp with experts on the CPU |
| Production API | `serve/` (systemd + Docker, OpenAI API) | pinned engine binary, `gpu-exclusive.sh` for benchmarks on the same card |

## 3. Optimise with evidence

Follow `references/measurement.md`:

1. Compute the ceiling: decode bytes per token / ~0.82 TB/s; prefill FLOPs / ~15-20 TFLOPS FP16 or ~28 TOPS int8 with the repository's own kernels.
2. Measure the baseline with the repository harness (`bench/ab_run.sh`, `bench/matrix.sh`), interleaved, at least 3 repetitions, recording sclk, mclk, power and temperature.
3. Change one thing. Check output parity: `--deterministic --window-hashes` must match (`bench/whcmp.py`); if a change cannot be bitwise, measure teacher-forced top-1 agreement and KL, run `bench/longqa.py`, and put it behind a switch.
4. Keep or reject, write it down with the numbers.

Start from the levers that paid off most (`references/levers.md`): the Strata patch series as a whole (decode +15-25 %, prefill up to 2.5x), `--prefill auto:16384`, a quantization whose experts fit in 16 GB (Qwen4 GSQ-RCO IQ2_S), batch slots for concurrent users, and the energy setting (sclk 1683 MHz, mclk 1000 MHz, 190 W cap: 95 % of the speed for +18-21 % tokens per joule).

Do not spend time on: hugepages, `power_dpm_force_performance_level=high` or `profile_peak`, `HIP_FORCE_DEV_KERNARG`, `GPU_MAX_HW_QUEUES`, rocBLAS solution tuning (the default is already the best), or fusing more Strata decode launches (each node costs ~1.5 us; the remaining time is inside the kernels).

## 4. Report honestly

- Say what the hardware cannot do: no matrix cores, so prompt processing is hard work (on Flash-Next Q2_0 it passes a published RTX 3060 run only on longer prompts), and models that need more than 16 GB depend on the CPU; decode is where gfx906 wins (1 TB/s HBM2).
- Quote measured numbers with method, repetitions and ranges; label anything not measured.
- Never change host settings, power limits or services persistently without the user's permission; revert sysfs knobs after experiments.
- Compare with another card only on the same model, quantization and protocol; otherwise say there is no comparable measurement.
