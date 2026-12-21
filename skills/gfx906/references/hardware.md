# gfx906 hardware facts

| | Radeon VII | Radeon Pro VII | Instinct MI50 / MI60 |
|---|---|---|---|
| PCI ID | 1002:66af | 1002:66a1 | 1002:66a1 |
| VRAM | 16 GB HBM2 | 16 GB HBM2 | 16 or 32 GB HBM2 |
| Bandwidth (spec / measured copy) | ~1 TB/s / 812-824 GB/s | ~1 TB/s / 765 GB/s | ~1 TB/s |
| Shader clock (max) | 1801 MHz | 1700 MHz | 1725-1800 MHz |
| Board power cap | 250 W | 190 W | 225-300 W |
| Memory ECC | no | yes | yes |
| FP64 | 1:4 | 1:2 | 1:2 |
| PCIe | 3.0 x16 | 4.0 x16 | 4.0 x16 |
| Infinity Fabric link | no | yes (bridge between two cards) | yes |

Common to all: 60 CUs (MI60: 64), wave64, 64 KB LDS per CU, no matrix cores (no MFMA/WMMA), no BF16 or FP8 hardware. Useful instructions: `v_dot2_f32_f16` (FP16 pairs with FP32 accumulation), `v_dot4_i32_i8` (int8), `v_pk_fma_f16`, DPP and `ds_swizzle` for cross-lane reductions.

## Ceilings

- Decode is bandwidth- and latency-bound. Ceiling tokens/s = 0.82 TB/s / bytes read per token (active expert weights + dense weights + KV). In practice Strata reaches 20-30 % of that on Qwen4 because each verify window launches hundreds of small kernels (~1.5 us each) and the expert kernels are instruction-bound.
- Prefill is compute-bound: rocBLAS FP16 GEMM 9.5-11.2 TFLOPS; the repository's own FP16 `v_dot2` GEMM 14.3-20 TFLOPS; int8 W8A8 `v_dot4` ~28-29 TOPS. An RTX 3060 has ~100 int8 TOPS on tensor cores, so prefill cannot fully catch up.
- PCIe 3.0 x16 measures ~13 GB/s host to device: experts streamed from RAM cost ~1 ms per 13 MB.

## Target IDs and the sramecc trap

ROCm code objects carry a target ID such as `gfx906`, `gfx906:sramecc+` or `gfx906:sramecc-`. A card loads plain `gfx906` objects and objects whose feature flags match its own. Official rocBLAS packages have shipped `sramecc+`-only objects for gfx906 (TheRock#9127); a card that reports `sramecc-` then segfaults or fails with "device kernel image is invalid".

What decides the flag is the driver, not the model: amdgpu forces GFX RAS on for some VBIOS families (`D16406*`, `D36002*`), KFD then advertises SRAM EDC and ROCr reports `sramecc+`. A Radeon VII with VBIOS `113-D3600200-105` reports `sramecc+` even though dmesg says "MEM ECC is not presented" and "SRAM ECC is not presented".

Safe rules: build everything for plain `gfx906`; relabel `sramecc+` objects to plain only after checking that the disassembly is identical (it is for the kernels tested); never relabel `sramecc-` objects (they use different instructions, for example `global_load_short_d16_hi`).

## Driver notes

- The in-kernel `amdgpu` driver (Linux 6.x-7.x) works; no AMD DKMS driver is needed for a single card. Reports suggest the DKMS driver is needed for multi-GPU peer-to-peer with RCCL.
- "Failed to read EEPROM table header" at boot: the I2C read of the RAS EEPROM fails (seen on both Radeon VII and Pro VII in a VM). Bad-page retirement still works in memory but is not persisted across reboots.
- `svm_range_restore_work ... hogged CPU` workqueue warnings are harmless.
- The power profile switches to COMPUTE automatically while ROCm work runs; this is normal.
