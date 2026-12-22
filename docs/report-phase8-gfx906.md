---
title: "Phase 8: a build-order bug in the reproducible recipe, W8A8 at two waves per SIMD, Flash-Next short prompts (patches 0034-0037)"
date: "2026-12-22"
lang: en
---

# Summary

Radeon VII (gfx906) at stock clocks. Strata v0.2.31 + patches 0001-0037.

1. **Correction to earlier results.** A from-scratch build of the series (which is what `docker/strata-gfx906/build.sh` does) produced a slower Qwen4 engine than the incrementally rebuilt binaries all Qwen4 prompt numbers were measured with. The cause is a CMake configure-order bug, fixed by patch 0034. Until this commit, an image built with the recipe from patches 0001-0033 had the q4_lite paths compiled out: its Qwen4 prompt speed was about half of the intended one (IQ2_S, 4K prompt: 575 tok/s against 1181 tok/s for the fixed recipe image in the same test), with the window hashes of the community image. Decode kernels were present; the q4_lite decode switches were not all on (9 of 11).
2. Patches 0035-0037 (prefill): W8A8 GEMM at two waves per SIMD, int8 expert tiles at two blocks per CU, and a 256-row threshold for the own GEMMs and the tiled attention in Flash-Next builds.
3. Flash-Next Q2_0 under the single-RTX-3060 protocol: prompt 278 / 832 / 939 tok/s at 512 / 4K / 32K (RTX 3060: 418 / 882 / 981), decode 55.1 / 54.3 / 50.3 tok/s (RTX 3060: 44.6 / 42.9 / 41.8).

# The build-order bug (patch 0034)

With `-DSTRATA_HIP_GFX906=ON` the top-level `CMakeLists.txt` forces `STRATA_ENABLE_CUDA=ON`, but `strata_geometry.cmake` was included earlier and defines `STRATA_Q4_OPT` only when `STRATA_ENABLE_CUDA` or `STRATA_ENABLE_HIP` is already set. On the first configure of a build directory the cache did not hold `STRATA_ENABLE_CUDA` yet, so the q4_lite geometry compiled without `STRATA_Q4_OPT`. Any later configure (CMake re-runs itself in an incremental build when a `CMakeLists.txt` changes) read the cached value and defined it. One source, two engines:

| | First configure (from scratch) | Re-configured (incremental) |
|---|---|---|
| Start-up line | 9 exact speed switches | 11 exact speed switches |
| Prompt expert path | "40 of 40 layers on the FP16 path" | "40 of 40 layers on the int8 kernels" |
| Window hashes (IQ2_S / UD-IQ4_XS) | `8afa218b` / `ba3c82ef` (the community image's) | `8d028ea4` / `b15bb384` |
| IQ2_S prompt at 4K | 575-930 tok/s | 1180-1460 tok/s |

Patch 0034 moves the gfx906 block right after `project()`, before every include, so the first configure equals every later one.

Verification after the fix:

| Build | IQ2_S hash | UD-IQ4_XS hash | Switches | Prompt path |
|---|---|---|---|---|
| From scratch (ccache off) | `8d028ea4` | `b15bb384` | 11 | int8 kernels |
| Incremental | `8d028ea4` | `b15bb384` | 11 | int8 kernels |
| Image built by `docker/strata-gfx906/build.sh` with 0001-0037 | `8d028ea4` | `b15bb384` | 11 | int8 kernels |
| Image built by the recipe with 0001-0033 (control, the bug) | `8afa218b` | `ba3c82ef` | 9 | FP16 path |

How to check a binary: its start-up log must say "11 exact speed switches" and "prompt kernels: every chunk runs 40 of 40 layers on the int8 kernels" for a Qwen4 model.

# Patches 0035-0037

| Patch | Change | Effect | Bitwise | Switch |
|---|---|---|---|---|
| 0035 | W8A8 GEMM at two waves per SIMD | 29 -> 38 TOPS on the large shapes (3.0-3.4x rocBLAS); Flash-Next protocol prompt 768 / 856 -> 806 / 905 at 4K / 32K | same bits as before | - |
| 0036 | int8 expert tiles (`i8b_kernel`) at two blocks per CU, one LDS buffer (26 KB instead of 51) | +1.3 % on Flash-Next at 4K, none on IQ2_S | yes | `STRATA_GFX906_I8B_SPLIT=0` |
| 0037 | Flash-Next builds take the own GEMMs, the BF16-via-FP16 path and the tiled QSA attention from 256 prompt rows (was 1024) | 512-token prompt 263 -> 347 tok/s in bench mode with the same output tokens | no | `STRATA_GFX906_GEMM_MIN_T`, `STRATA_GFX906_BF16_VIA_F16_MIN_T`, `STRATA_GFX906_QSA_MIN_T` |

Quality of 0037 with short prompts (long-document QA at 600 and 900 tokens): Flash-Next 20/20, KL 0.0011 against 0.0008 of run-to-run noise. On Qwen4 IQ2_S the same threshold gave 19/20 and KL 0.40 against 0.18 of noise, so Qwen4 keeps the 1024-row threshold (the environment variables above would give 556 -> 645 tok/s there).

Tried and dropped in this round: QSA with a fused softmax (slower, 98.9 -> 112.8 ms), GDN recurrence in 16-column blocks (1 % slower).

# Measurements (from-scratch builds, stock clocks)

Prompt speed in bench mode, tok/s (phase 6 binary -> phase 8 from scratch):

| Model | 512 | 4K | 32K |
|---|---|---|---|
| Qwen4 UD-IQ4_XS | 578 -> 589 | 1237 -> 1267 | 1253 -> 1288 |
| Qwen4 GSQ-RCO IQ2_S | 564 -> 565 | 1244 -> 1268 | 1338 -> 1374 |

Decode in bench mode is unchanged: IQ2_S 139.2 -> 139.1 tok/s, UD-IQ4_XS 113.8 -> 113.0 (same text, same acceptance).

Flash-Next Q2_0 under the single-RTX-3060 protocol (server, median of 3):

| Prompt length | 512 | 4K | 32K |
|---|---:|---:|---:|
| Prompt tok/s, phase 6 | 221 | 776 | 863 |
| Prompt tok/s, phase 8 | 278 | 832 | 939 |
| Prompt tok/s, RTX 3060 | 418 | 882 | 981 |
| Decode tok/s, phase 8 | 55.1 | 54.3 | 50.3 |
| Decode tok/s, RTX 3060 | 44.6 | 42.9 | 41.8 |

Prompt speed is now 0.67x / 0.94x / 0.96x of the RTX 3060.

# Not verified

- 0034-0037 on DeepSeek.
- A long soak of the phase 8 binaries in production (the service still runs the phase 6 binary at the time of writing).
- What is left at 512 tokens on Flash-Next is expert streaming over PCIe 3.0 and the CPU share, not GPU kernels; no time profile of that prompt length was obtained.
