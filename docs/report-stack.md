---
title: "gfx906 platform/stack report: target IDs, ROCm recipes, Strata image, correctness CI, profiling, driver"
date: "2026-12-18"
lang: en
---

# Executive summary

- **Target IDs (task 1).** Every GPU code object we rely on is built for the
  feature-agnostic target `gfx906` (ELF `EF_AMDGPU_FEATURE_SRAMECC_ANY`, `XNACK_ANY`):
  ROCm 10.1 libraries (rocBLAS/Tensile, hipBLAS, MIOpen, rccl, rocFFT, rocRAND,
  rocSOLVER, rocSPARSE, hipSPARSELt -> 835 code objects in 7 `.kpack` archives, plus
  42 Tensile `.co` bundles and 74 `.hsaco`), llama.cpp image `libggml-hip.so`
  (160/160 bundles), the 3 Strata engines of image v0.2.31 and all 14 own Strata
  builds in `$BUILD_DIR`.  **None is sramecc+-only, so all of them load on
  `gfx906:sramecc-` agents** as well as on `sramecc+` ones; the TheRock#9127 failure
  mode does not apply to our images.  (Correction after installing the real card:
  our Radeon VII reports **`sramecc+`**, not `sramecc-` - see "Radeon VII on real
  hardware"; whether a Radeon VII is `sramecc-` depends on its VBIOS.)  Verified at runtime by presenting the Pro VII as `sramecc-` to ROCr
  (doctored KFD topology): rocBLAS/hipBLAS SGEMM/HGEMM/GemmEx, own kernels - all OK.
  For images that *are* affected, a retarget tool + image recipes + a one-command
  validation script are ready - both recipes now **built and verified**:
  `rocm/Dockerfile.retarget` (incl. compressed bundles) fixes an image with
  sramecc+-only objects, and `rocm/Dockerfile.rocblas-gfx906` turns the official ROCm
  7.1 image (whose rocBLAS has no gfx906 code and segfaults at the first SGEMM) into
  one that passes the smoke test on both `sramecc+` and `sramecc-`.
- **Reproducible Strata image.** `docker/strata-gfx906/build.sh` builds
  `local/strata-gfx906:53f58154d-p11` from the pinned upstream commit + the 11 patches
  (`git am`) + `strata-dsv41`, laid out like the community image: 92.0 tok/s
  (community image 77.9) on the Qwen4 IQ4_XS bench, `--deterministic` window hashes
  identical to the reference (`ba3c82ef`).  The nightly CI gained a Strata stage
  (short bench + window-hash comparison with a stored reference).
- **Correctness CI (task 2).** llama.cpp master `3ea58b123c` built from source for
  HIP (gfx906) and Vulkan (RADV): `test-backend-ops` **0 failures** on both
  (19 552 / 22 461 cases OK).  llama-bench Llama-3.1-8B Q4_K_M: HIP pp512 647 /
  tg128 84 tok/s, Vulkan 729 / 92; Qwen4-35B-A3B UD-Q4_K_XL with `--n-cpu-moe 16`:
  HIP 506 / 34.6, Vulkan 236 / 25.5.  ROCm smoke: HBM STREAM copy 765 GB/s,
  SGEMM 11.2 TFLOPS, HGEMM 17.0 TFLOPS, PCIe 4.0 x16 12.7/13.3 GB/s, all checks pass.
  No RAS/ECC errors, no resets or faults.  `ci/nightly.sh` + disabled systemd timer.
- **Profiling (task 3).** The `rocprofv3 --kernel-trace` hang with Strata is
  reproduced with a 250-line standalone HIP program: it needs a **HIP graph with a
  cross-stream fork/join** plus a kernel spinning on host-mapped memory.  Root cause
  is the fixed-size busy-waiting completion thread pool of rocprofiler-sdk 1.4.1
  (rev `7da43026`, predates the upstream fix rocm-systems#9984).
  Working recipe for Strata (verified, 445 082 dispatches traced):
  `DEBUG_HIP_FORCE_GRAPH_QUEUES=1` + `--kernel-trace`, engine in `--serve` mode,
  `SIGINT` once idle (a normal exit hits a second SDK bug that aborts/segfaults at
  teardown and writes nothing).  **The upstream fix works**: rocprofiler-sdk + ROCr
  built from rocm-systems at the #9984 merge and preloaded into the 10.1 stack trace
  Strata with its normal graph schedule and exit cleanly (50 809 dispatches, same
  output); public TheRock nightlies stop before that fix.  Bug report drafted/updated.
- **Driver (task 4).** "Failed to read EEPROM table header" on the Pro VII: the
  RAS EEPROM on the SMU I2C bus NAKs.  Consequence (from the amdgpu source):
  in-memory bad-page retirement still works, but nothing is persisted or reloaded
  across boots.  The Pro VII reports `sramecc+` only because of a driver quirk
  (VBIOS `113-D16406..` forces GFX RAS on); the kernel itself logs "SRAM ECC is not
  presented".  Clocks/power behave (1700/1000 MHz under load, 190 W cap, no throttling
  seen); recurring `svm_range_restore_work ... hogged CPU` workqueue warnings.

# Environment

| item | value |
|---|---|
| VM | Proxmox VM with the card passed through (VFIO), Ubuntu 26.04.1, kernel 7.0.0-48-generic (in-tree amdgpu/KFD), 30 vCPU, 157 GiB |
| GPU in VM | Radeon Pro VII `1002:66a1` (subsys `1002:081e`), VBIOS `113-D1640600-104`, 60 CU, 16 GB HBM2 (ECC), PCIe 16 GT/s x16, KFD `gfx_target_version 90006`, ISA `gfx906:sramecc+:xnack-` |
| ROCm image | `mixa3607/rocm-gfx906:10.1-complete` (`ROCM_BUILD=10.1.0-gfx906+20261018172427`, TheRock layout `/opt/rocm/core-10.1`, HIP 7.16.26385, rocprofiler-sdk 1.4.1 rev 7da43026) |
| other images | `mixa3607/llama.cpp-gfx906:v1.2.0-rocm-10.1`, `mixa3607/strata-gfx906:v0.2.31-rocm-10.1` (engine 0.1.80), `local/strata-gfx906-build:rocm10.1`; new `local/gfx906-vulkan-build:u2604` (Ubuntu 26.04, Mesa RADV 26.0.x, glslc) |
| images built here | `local/strata-gfx906:53f58154d-p11` (`docker/strata-gfx906`), `local/rocm-gfx906-rocblas:7.1.0` (`rocm/Dockerfile.rocblas-gfx906` over `rocm/dev-ubuntu-24.04:7.1-complete`), `local/gfx906-sramecc-plus-test[-anyecc]` (`rocm/test_retarget_image.sh`), `local/rocprofiler-sdk-new:6cdcc6a088-rocr1` (`profiling/newer-sdk`) |
| llama.cpp | master `3ea58b123c` (2026-12-18) |
| work dirs | scripts: this repository; results: `$CI_ROOT` |

All GPU work ran under `flock /tmp/gfx906-gpu.lock` (`bench/bin/gpu-run`).  From
01:25 UTC on, CPU-heavy work too (`nice 19`, CPUs 16-29, at most `-j8`); the
first llama.cpp build had started unlocked with `-j16` and was stopped and relaunched
under these rules (ccache kept the finished objects).

# Task 1 - target-ID compatibility matrix

## Method

- `rocm/tgtid_scan.py` walks files and classifies every AMDGPU code object:
  raw ELF (`e_machine = EM_AMDGPU`, decodes `e_flags`: MACH, COV, SRAMECC/XNACK
  setting `unsupported/any/off/on`), clang offload bundles (uncompressed and
  compressed `CCOB` v1-v3, listed with the image's `clang-offload-bundler`),
  bundles inside `.hip_fatbin` of host ELFs, the new offload format
  (`.llvm.offloading`), and TheRock **kpack** references (`.rocm_kpack_ref`).
  For each it applies the ROCr/CLR matching rule (feature `any` matches both
  variants; `+` only sramecc+ agents; `-` only sramecc- agents; `gfx9-generic`
  also matches).
- ROCm 10.1 (TheRock) strips device code out of the libraries: `librocblas.so`
  has an empty (`NOBITS`) `.hip_fatbin` and a `.rocm_kpack_ref` pointing to
  `../.kpack/blas_lib_@GFXARCH@.kpack`.  `rocm/kpack_ls.c` (links
  `librocm_kpack`) lists every archive and decodes the ELF header of each object.
- `rocm/run_matrix.sh` runs both over all images and the own builds ->
  `$CI_ROOT/matrix-run1/MATRIX.md`.

## Result

| component | where the gfx906 code lives | target ID(s) | loads on sramecc- agents | loads on sramecc+ agents (Pro VII, our Radeon VII) |
|---|---|---|---|---|
| rocBLAS (+hipBLAS, hipBLASLt host lib) | `blas_lib_gfx906.kpack` (66 objects) | `gfx906` (sramecc any, xnack any, COV6) | yes | yes |
| rocBLAS Tensile kernels | `lib/rocblas/library/gfx906/*.co` (42 CCOB v3 bundles, entry `hipv4-amdgcn-amd-amdhsa--gfx906`), 74 `.hsaco` (COV4/COV6), `TensileLibrary_lazy_gfx906.dat` | `gfx906` | yes | yes |
| hipBLASLt | no gfx906 Tensile library shipped (not supported on gfx906; hipBLAS falls back to rocBLAS) | - | n/a | n/a |
| MIOpen | `miopen_lib_gfx906.kpack` (70) + perf DBs `gfx906_60.*`, `gfx906_64.*`, `gfx906.kdb` | `gfx906` | yes | yes |
| rccl | `rccl_lib_gfx906.kpack` (85) | `gfx906` | yes | yes |
| rocFFT / rocRAND / rocSOLVER / rocSPARSE+hipSPARSELt | `fft` (1) / `rand` (15) / `solver` (255) / `sparse` (343) kpacks | `gfx906` | yes | yes |
| other ROCm bits (rpp, rocjpeg, roctracer tests) | `.hip_fatbin` | `gfx906` | yes | yes |
| llama.cpp image v1.2.0 `libggml-hip.so` | `.hip_fatbin`, 160 bundles | `gfx906` | 160/160 | 160/160 |
| Strata image v0.2.31: `engine/.../strata`, `q4_lite/.../strata`, `strata-q4-lite` | `.hip_fatbin`, 52 / 54 / 34 bundles | `gfx906` | all | all |
| own Strata builds (`strata.base`, `.c3`..`.c12`, `.final`, `.mmvq`, `.tg`, `strata-flash.final`, `build-final/strata`) | `.hip_fatbin`, 52-54 bundles | `gfx906` (built with `CMAKE_HIP_ARCHITECTURES=gfx906`) | all | all |
| own llama.cpp master build `libggml-hip.so` | `.hip_fatbin`, 160 bundles | `gfx906` (`AMDGPU_TARGETS=gfx906`) | 160/160 | 160/160 |

Only exceptions found: `rocprofiler-compute` test binaries (gfx942 only) and
the per-arch rocshmem bitcode - irrelevant for us.

## Runtime check without a Radeon VII

`bench/bin/fake-kfd-topology` copies `/sys/devices/virtual/kfd/kfd/topology` and clears
`HSA_CAP_SRAM_EDCSUPPORTED` (`0x04000000`) in the GPU node's `capability`
(`0xac73a280 -> 0xa873a280`); bind-mounted over the KFD topology in a container,
ROCr reports `amdgcn-amd-amdhsa--gfx906:sramecc-:xnack-` and HIP
`gcnArchName=gfx906:sramecc-:xnack-`, while the hardware keeps ECC on.  This
tests code-object *selection and loading* for the Radeon VII variant, not the
Radeon VII silicon.

`ci/rocm_smoke` with that topology: identical results to the real `sramecc+`
view (rocBLAS/hipBLAS SGEMM, HGEMM, GemmEx and Tensile kernels loaded from the
kpack, HBM STREAM), see ``$CI_ROOT/manual/``.

## Reproducing the TheRock#9127 failure mode and the fix (`rocm/test_retarget.sh`)

Own probe (`rocm/sramecc_probe.hip`: a fat-binary kernel plus a `hipModuleLoad`
code object, i.e. the rocBLAS/Tensile path), built for `gfx906`,
`gfx906:sramecc+`, `gfx906:sramecc-`, and the `sramecc+` build retargeted with
`rocm/retarget_sramecc.py` (log: `$CI_ROOT/retarget-run1/runtime.txt`):

| binary / code object | real agent `gfx906:sramecc+` | fake agent `gfx906:sramecc-` |
|---|---|---|
| `gfx906` (feature-agnostic) | OK / OK | OK / OK |
| `gfx906:sramecc+` | OK / OK | **FAIL** `device kernel image is invalid` (both paths) |
| `gfx906:sramecc-` | **FAIL** (both paths) | OK / OK |
| `gfx906:sramecc+` **retargeted** (uncompressed bundles) | OK / OK | **OK / OK** |
| `gfx906:sramecc+` compressed bundle (`--offload-compress`), retargeted | OK | fat binary still FAIL (CCOB not rewritten, by design); module OK |

With this HIP the mismatch is a clean `hipErrorInvalidImage`, not the segfault
reported upstream for other library versions.

ISA identity (`rocm/isa_norm.py`: disassembly normalised - functions sorted,
comments and PC-relative constants masked), device-only compiles of the probe and
of llama.cpp master `ggml-cuda/{mmvq,convert,getrows}.cu`:

| source | functions | normalised lines | diff `gfx906` vs `gfx906:sramecc+` | diff `gfx906` vs `gfx906:sramecc-` |
|---|---:|---:|---:|---:|
| probe | 2 | 86 | 0 | 0 |
| mmvq.cu | 363 | 351 270 | 0 | 0 |
| convert.cu | 97 | 14 886 | 0 | 0 |
| getrows.cu | 113 | 25 144 | 0 | 22 (`global_load_ushort` -> `global_load_short_d16_hi`) |

So `sramecc+` code is bit-identical to feature-agnostic code (relabelling it is
safe), while `sramecc-` code really differs (relies on D16 loads preserving the
high half) and must never be relabelled to run on ECC-enabled Pro VII/MI50.


## Fix tooling (for affected images)

- `rocm/retarget_sramecc.py`: rewrites gfx906 `sramecc+` code objects to
  feature-agnostic `gfx906` (`.orig` backup): raw ELF `e_flags` SRAMECC `ON -> ANY`;
  uncompressed bundle entry IDs `...gfx906:sramecc+:xnack- -> ...gfx906:xnack-` plus
  the embedded ELF flags (in place: the header shrinks, objects are addressed by
  absolute offsets); compressed bundles (CCOB v2/v3, e.g. rocBLAS Tensile `.co` files
  and `--offload-compress` fat binaries) are unbundled, patched and re-bundled with
  `clang-offload-bundler` - a standalone bundle file is replaced, a bundle embedded in
  a host ELF is written back in place when the new blob fits (it always did in the
  tests; otherwise it is reported).  Refuses to relabel `sramecc-` objects (unsafe).
  **Soundness**: for gfx906 the only codegen use of SRAMECC is
  `GCNSubtarget::d16PreservesUnusedBits() = hasD16LoadStore() && !isSramEccOnOrAny()`;
  `sramecc+` and `any` make the same (conservative) assumption, so `sramecc+` code
  is correct on both variants (ISA identity table above).
- `rocm/Dockerfile.retarget`: fix layer for any image.  The rewrite runs in a tools
  stage (ROCm image with the bundler), so the base needs no toolchain, and only the
  changed files are copied back.  **Built and verified** with
  `rocm/test_retarget_image.sh` on an image that really has the problem (the ROCm 10.1
  image plus `sramecc_probe` built only for `gfx906:sramecc+` as an uncompressed fat
  binary, a compressed fat binary and a compressed standalone code object loaded with
  `hipModuleLoad`, like Tensile):

  | probe | before, real `sramecc+` | before, fake `sramecc-` | after, real `sramecc+` | after, fake `sramecc-` |
  |---|---|---|---|---|
  | uncompressed fat binary | OK | FAIL `device kernel image is invalid` | OK | **OK** |
  | compressed fat binary (CCOB) | OK | FAIL | OK | **OK** |
  | compressed standalone `.co` (`hipModuleLoad`) | OK | FAIL | OK | **OK** |

  Retarget log: 3 files changed, 3 ELF headers patched, 2 compressed bundles
  re-bundled; `tgtid_scan.py` reports `gfx906:sramecc+` before and `gfx906` after.
- `rocm/Dockerfile.rocblas-gfx906`: rebuilds rocBLAS + Tensile for `GPU_TARGETS=gfx906`
  over an upstream ROCm image and overlays it (`LD_LIBRARY_PATH`,
  `ROCBLAS_TENSILE_LIBPATH`).  Upstream ROCm 7.1 is the relevant case: its rocBLAS
  package (`rocblas_5.1.0.70100`) ships **no gfx906 code at all** - no gfx906 entry in
  the 64 bundles of `librocblas.so.5.1.70100` and no `*gfx906*` Tensile file (it has
  gfx908/90a/942/950 and RDNA only).
  **Built and verified** with `rocm/test_rocblas_image.sh` over
  `rocm/dev-ubuntu-24.04:7.1-complete` (`rocm-libraries` tag `rocm-7.1.0`,
  `GPU_TARGETS=gfx906`, no hipBLASLt): 18.4 min of compile with `-j8` on CPUs 16-29;
  the overlay has 156 `*gfx906*` Tensile files and 64/64 `gfx906` (feature-agnostic)
  bundles in `librocblas.so.5.1`.  `ci/rocm_smoke` built with each image's own hipcc:

  | image | real `sramecc+` | fake `sramecc-` |
  |---|---|---|
  | `rocm/dev-ubuntu-24.04:7.1-complete` | own kernels/HBM/PCIe OK, then **SIGSEGV** at the first hipBLAS SGEMM | same SIGSEGV |
  | `local/rocm-gfx906-rocblas:7.1.0` | all checks PASS, SGEMM 11.27 / HGEMM 16.84 TFLOPS | all checks PASS, SGEMM 11.17 / HGEMM 16.81 TFLOPS |
- `host/validate-radeon-vii.sh`: one command for the day the Radeon VII is installed
  (per agent: target ID, own probe incl. the expected sramecc+-only failure and the
  retarget fix, rocm_smoke, llama.cpp image + master test-backend-ops subset +
  bench, Strata image/own build short decode, MIOpen conv with verification,
  health).  `FAKE_SRAMECC_MINUS=1` runs it as a dress rehearsal on the Pro VII.

## Dress rehearsal of the Radeon VII validation (fake `sramecc-` agent)

(Done before the card arrived, on the assumption - from public reports - that a Radeon
VII is `sramecc-`.  The real card turned out to report `sramecc+`; the rehearsal stays
valid for `sramecc-` boards.)

`FAKE_SRAMECC_MINUS=1 host/validate-radeon-vii.sh` on the Pro VII presented as
`gfx906:sramecc-:xnack-` (`$CI_ROOT/validate-rehearsal/VALIDATION.md`):

| test | result | detail |
|---|---|---|
| target ID | PASS | `amdgcn-amd-amdhsa--gfx906:sramecc-:xnack-` |
| probe `gfx906` | PASS | fat binary + module OK |
| probe `gfx906:sramecc+` | expected FAIL | `device kernel image is invalid` (the TheRock#9127 mode) |
| probe `sramecc+` retargeted | PASS | |
| rocm_smoke (rocBLAS/Tensile from kpack, hipBLAS, HBM) | PASS | copy 765 GB/s, SGEMM 11.3 TFLOPS, 0 failures |
| llama.cpp image v1.2.0 (`libggml-hip.so`) llama-bench 8B | PASS | tg64 83.0 tok/s (the image has no `test-backend-ops`) |
| llama.cpp master HIP, test-backend-ops subset (MUL_MAT, MUL_MAT_ID, FLASH_ATTN_EXT, GET_ROWS, CPY, SOFT_MAX, ROPE, RMS_NORM, ADD, MUL) | PASS | 11 299 / 11 299 |
| Strata image engine, 32-token decode | PASS | 58.2 tok/s |
| own Strata build `strata.final`, 32-token decode | PASS | 62.1 tok/s |
| MIOpen conv fwd with GPU verification | PASS | "Verifies OK" (5.7e-08) |
| health | PASS | |

Re-run with the version imported into this repository (repo-relative paths, CPU
lock for compiles, Strata variants: community image, `docker/strata-gfx906` image,
own binary): again 0 failures; 32-token Strata decode 60.2 (community image), 63.8
(`local/strata-gfx906:53f58154d-p11`) and 62.2 (own `strata.final`) tok/s on the card
presented as `sramecc-`.

When the Radeon VII is installed, run `host/validate-radeon-vii.sh` (no env var): it
loops over every gfx906 agent, so the same table is produced for the Radeon VII
(real `sramecc-` silicon) and the Pro VII side by side.


# CI results (task 2)

Runs: `$CI_ROOT/20261218-0235/` (full: smoke, test-backend-ops, benches)
and `$CI_ROOT/20261218-0349/` (benches after fixing a llama-bench flag, plus a
manual `--n-cpu-moe` sweep); each has `SUMMARY.md`.  llama.cpp master `3ea58b123c`
(build 13448), HIP build in the ROCm 10.1 image (`-DGGML_HIP=ON
-DAMDGPU_TARGETS=gfx906`), Vulkan build in `local/gfx906-vulkan-build:u2604`
(Mesa RADV 26.0, `RADV VEGA20`, fp16 dot2, int dot, no matrix cores).

## (a) test-backend-ops, mode `test`, vs CPU

Run per op in chunks of 10 ops (the lock is released between chunks), 124 ops.

| backend | cases OK | FAIL | not supported (skipped) | wall time |
|---|---:|---:|---:|---|
| ROCm0 (HIP, gfx906) | 19 552 | **0** | 7 340 (mostly FLASH_ATTN_EXT variants 1 691, OUT_PROD 1 472, CONV_2D 1 147, IM2COL_3D 1 024, SET_ROWS 664, MUL_MAT 553 - unsupported type combinations) | ~24 min |
| Vulkan0 (RADV) | 22 461 | **0** | 4 431 (OUT_PROD 1 472, CONV_2D 1 187, SET_ROWS 505, MUL_MAT 499, CPY 398, ...) | ~22 min |

No failures on either backend.

## llama-bench

`-ngl 99 -r 3 -t 14`, CPUs 16-29, pp512 / tg128 in tok/s:

| model | backend | FA | pp512 | tg128 |
|---|---|---|---:|---:|
| Llama-3.1-8B-Instruct Q4_K_M (4.58 GiB) | HIP | off | 640.5 ± 7.0 | 79.2 ± 0.1 |
| | HIP | on | 646.9 ± 2.6 | 84.1 ± 0.1 |
| | Vulkan | off | 721.5 ± 0.4 | 90.1 ± 0.3 |
| | Vulkan | on | 729.0 ± 0.3 | **92.4 ± 0.6** |
| Qwen4-35B-A3B UD-Q4_K_XL (33.7 GiB, `qwen4exp`), FA on, `-r 2` | HIP, `--n-cpu-moe 28` | on | 367.8 ± 17.8 | 27.6 ± 0.1 |
| | HIP, `--n-cpu-moe 24` | on | 390.3 ± 19.7 | 25.4 ± 2.4 |
| | HIP, `--n-cpu-moe 20` | on | 463.1 ± 27.6 | 32.9 ± 0.6 |
| | HIP, `--n-cpu-moe 16` | on | **506.3 ± 29.0** | **34.6 ± 0.1** |
| | HIP, `--n-cpu-moe 12` | on | OOM (19.0 GiB buffer) | - |
| | Vulkan, `--n-cpu-moe 28` | on | 170.8 ± 1.3 | 20.0 ± 0.1 |
| | Vulkan, `--n-cpu-moe 16` | on | 236.5 ± 5.1 | 25.5 ± 0.2 |

Observations: on the dense 8B model RADV beats HIP (+10 % tg, +13 % pp); on the
MoE model with expert offload HIP wins clearly (+36 % tg, 2.1x pp at `-ncmoe 16`).
`--n-cpu-moe 16` (experts of 24 of 40 layers in VRAM) is the largest offload that
fits at llama-bench defaults; `ci/nightly.sh` now tries 16, 20, 28, 99 in that order.
The 35B numbers are with the CPU half restricted to 14 threads on CPUs 16-29
(house rule); they are not comparable with Strata's ~95 tok/s (different quant
UD-IQ4_XS, MTP speculative decoding, GPU expert cache).

## (b) ROCm smoke test (`ci/rocm_smoke.cpp`)

| metric | Pro VII (`sramecc+`) | same card shown as `sramecc-` |
|---|---:|---:|
| HBM STREAM copy / scale / add / triad (GB/s) | 765.0 / 764.6 / 693.2 / 692.8 (75 % of 1 024 GB/s peak) | 764.3 / 764.3 / 693.0 / 692.1 |
| D2D `hipMemcpy` (GB/s, read+write) | 792.5 | 791.8 |
| pinned H2D / D2H (GB/s) | 12.7 / 13.3 | 12.8 / 13.3 |
| hipBLAS SGEMM 4096³ (TFLOPS) | 11.23 (86 % of 13.06 peak) | 11.18 |
| hipBLAS HGEMM 4096³ (TFLOPS) | 17.00 (65 % of 26.1 peak) | 16.96 |
| GemmEx f16 in / f32 out+compute 4096³ (TFLOPS) | 11.29 | 11.28 |
| correctness 1024³ (max rel. err vs fp64 CPU reference, 256 samples): hipBLAS SGEMM / rocBLAS SGEMM / GemmEx / HGEMM | 1.6e-5 / 1.3e-5 / 1.4e-5 / 9.0e-2 - all PASS | identical |

`hipblasHgemm` selects a Tensile `HB` kernel (fp16 accumulation), hence the 9e-2
relative error over K = 1024; its tolerance is 0.25 (detects garbage, not
precision).  The first nightly run reported it as FAIL because it still used a
binary built with the initial 2e-2 tolerance; fixed and re-run (both columns above).
`rocminfo` ISA: `gfx906:sramecc+:xnack-`; HIP `hipDeviceProp_t::ECCEnabled` reads 0
even with ECC active (not a reliable ECC indicator on this stack).

## (c) GPU health (`ci/gpu_health.sh`, before/after every CI run)

| item | value |
|---|---|
| RAS features | mask `0x105` (UMC, GFX, DF) |
| UMC / GFX errors | `ue 0 ce 0 de 0` / `ue 0 ce 0`, before and after all runs |
| retired VRAM pages | 0 |
| temperatures under load (edge / junction / mem) | ≤ 68 / 82 / 70 °C at 146-155 W; idle 57 °C |
| clocks | 1700 / 1000 MHz under load, 860 / 350 MHz idle, `power_dpm_force_performance_level=auto` |
| kernel log | no GPU reset, ring timeout, VM fault or RAS event; the only amdgpu "errors" are the boot-time I2C/EEPROM lines (see task 4); 0 new amdgpu lines during the CI runs |

## CI script

`ci/nightly.sh` (phases above, dated results dir, `SUMMARY.md`, `latest` symlink),
`ci/build_llama.sh`, `ci/run_in.sh`, `ci/summarize_ci.py`; systemd unit + timer in
`ci/systemd/` (04:30 daily, `CPUAffinity=16-29`, `Nice=19`) - **prepared, not
installed, not enabled**.  A full run takes ~70 min of wall time when the GPU is
shared (most of it test-backend-ops; the lock is released ~30 times).


# Task 3 - profiling Strata

## Standalone reproducer

`profiling/doorbell_repro.hip` reproduces Strata's pattern: per "layer" a `ring`
kernel writes `seq = L` into mapped, pinned, coherent host memory, a `wait` kernel
spins until the host writes `flag >= L`, the host polls `seq` (plus a non-blocking
`hipEventQuery`, as Strata does), does some CPU work and releases the flag
(directly, via `hipMemcpyAsync` + `hipLaunchHostFunc`, or via a copy kernel on a
second stream).  Options: stream vs captured graph, number of layers, number of
spinning kernels in flight, optional fork/join to a side stream.  A device-side
time-out (`wall_clock64`) guarantees that a hang never wedges the GPU; a host
watchdog prints where it is stuck.  `profiling/run_repro.sh` runs the matrix
(logs in `$CI_ROOT/profiling-run{2..7}`).

| configuration (10 layers, 5 iterations) | no profiler | `rocprofv3 --kernel-trace` |
|---|---|---|
| stream launches, any release mode, 1 or 8 spinning kernels in flight | OK | OK |
| graph, no fork/join | OK | OK |
| **graph + fork/join** (host / memcpy+hostfunc / copy-kernel release) | OK (3.0 ms/iter) | **HANG** at layer 1-4 |

Workarounds tried on the hanging case:

| variant | result |
|---|---|
| `ROCPROFILER_ASYNC_SIGNAL_HANDLER_THREADS=64` / `=1024` | OK, 604 dispatches (8.1 / 15.7 ms/iter) |
| `DEBUG_HIP_FORCE_GRAPH_QUEUES=1` | OK, 604 dispatches (3.3 ms/iter) |
| `ROCPROFILER_KFD_DISPATCH_LOG_SIGNAL_LESS=1`, `GPU_MAX_HW_QUEUES=1` or `8`, `DEBUG_CLR_AQL_BARRIER_OPT=0`, `DEBUG_HIP_GRAPH_CLASSIC_PATH=1`, `DEBUG_HIP_GRAPH_SEGMENT_SCHEDULING=0`, `ROC_SYSTEM_SCOPE_SIGNAL=0` | HANG |
| `--hip-runtime-trace`, `--hsa-core-trace --hsa-amd-trace`, `--memory-copy-trace` | OK |
| `rocprof-sys-sample` (default domains) / with `ROCPROFSYS_ROCM_DOMAINS=hip_runtime_api` | HANG / OK |
| `--pc-sampling-*` | not supported on gfx906 ("configuration is not supported on any of the agents") |
| `--kernel-serialization` | not an option of this rocprofv3 |

## Root cause

rocprofiler-sdk 1.4.1 in this image (rev `7da43026`, 2026-09-25, a branch that
does not contain rocm-systems#9984) completes every intercepted dispatch on a fixed
pool of `ROCPROFILER_ASYNC_SIGNAL_HANDLER_THREADS` (default `GPU_MAX_HW_QUEUES` = 4)
threads that busy-wait on the dispatch's completion signal
(`queue_interposition.cpp:470`, "Async signal handler still waiting on signal")
and only then release the application's own completion signal.  HIP spreads a
graph with parallel branches over several HW queues and joins them with
barrier-AND packets on those application signals.  When the pool is filled with
dispatches that cannot start (queued behind a join barrier or behind the
spinning kernel), the task that would release the barrier never runs: the next
`ring` kernel never executes, the host never sees `seq`, never raises `flag`.
On Strata the log shows exactly 4 (default) or 64 (with the env var) threads
parked; Strata has ~1 600-1 900 kernel nodes per verify window, so no reasonable
pool size suffices (64 threads: hang at layer 7 instead of layer 2).
Upstream fixed this class in #9984 (single monitor thread with
`hsa_amd_signal_wait_any`, 2026-09-15) and #15253/#11550; a newer
rocprofiler-sdk was **not** tested here.

A second SDK bug shows up once the hang is avoided: at engine exit
`hsa_amd_profiling_get_dispatch_time ... HSA_STATUS_ERROR_INVALID_SIGNAL` (fatal,
exit 134) or a SIGSEGV in `hsa_signal_wait_relaxed` (`--serve` exit), and rocprofv3
writes no output at all.

## Working recipe for Strata

See `profiling/README.md` and `profiling/strata_serve_prof.sh`.

Verified end to end on the image engine (Qwen4-35B-A3B UD-IQ4_XS, `--serve`,
2 x 256-token requests, `strata_serve_prof.sh`): 445 082 kernel dispatches written
(`$CI_ROOT/profiling-strata/serve-kt-int/`), decode 64.0 / 72.2 tok/s under
tracing, same per-request acceptance counts as the untraced run; SIGTERM works the
same way.  GPU time by kernel in that trace (8.37 s total):

| kernel | calls | avg µs | % GPU time |
|---|---:|---:|---:|
| `native_mmvq_wave_kernel<SmallTraits...>` | 45 260 | 31.4 | 17.0 |
| `wait_flag_ge_kernel` (doorbell spin-wait on host flags) | 25 560 | 51.0 | 15.6 |
| `native_gu_lds_kernel<23,1,true>` | 17 040 | 32.6 | 6.6 |
| `native_mmvq_wave_kernel<Q5KTraits,4,1>` | 10 920 | 46.0 | 6.0 |
| `gr_down_staged_kernel<4,true>` | 14 844 | 33.7 | 6.0 |
| `gr_up_fast_kernel` | 18 952 | 26.0 | 5.9 |
| `native_down_lds_kernel<12,256,...>` | 17 040 | 24.8 | 5.0 |
| `native_mmvq_wave_kernel<Q6KTraits,4,1>` (LM head) | 193 | 1 791 | 4.1 |
| `router_top10_wave_kernel` | 9 063 | 27.8 | 3.0 |

(`wait_flag_ge_kernel` time is time the GPU waits for the host's expert pool; it
is inflated by the serialised single-queue schedule and by tracing.)


| run (Qwen4-35B-A3B UD-IQ4_XS, image engine, 1024-token decode) | decode tok/s | output |
|---|---:|---|
| no profiler | 94.8 | `e776c04c` |
| `DEBUG_HIP_FORCE_GRAPH_QUEUES=1`, no profiler | 87.7 | identical |
| `DEBUG_HIP_FORCE_GRAPH_QUEUES=1` + `--kernel-trace` (aborted at exit, no output) | 52.1 | identical |
| default + `--kernel-trace` | hang (first verify window) | - |
| `ROCPROFILER_ASYNC_SIGNAL_HANDLER_THREADS=64` + `--kernel-trace` | hang (layer 7) | - |

Caveats: `DEBUG_HIP_FORCE_GRAPH_QUEUES=1` serialises the graph on one queue
(-7.5 % decode even without the profiler), so per-kernel durations are valid but
the overlap between branches is not; Strata's internal stamps
(`STRATA_VERIFY_PROFILE=1 STRATA_DECODE_TIMING=1`) remain the reference for the
real schedule.

## Upstream report

Draft: `profiling/BUGREPORT-rocprofv3-kernel-trace-deadlock.md` (reproducer,
matrix, analysis, asks: confirm #9984 covers it, add the reproducer as regression
test, document the env-var workaround, fix the teardown abort).  Not filed.


# Reproducible Strata image (`docker/strata-gfx906`)

`docker/strata-gfx906/build.sh` builds `local/strata-gfx906:<UPSTREAM>-p<N>` from
`mixa3607/rocm-gfx906:10.1-complete`: Niko1221/Strata at the commit of
`engines/strata/UPSTREAM` (`53f58154d`, v0.2.31) + the 11 patches of
`engines/strata/patches` applied with `git am`, built exactly like the community
recipe (default-geometry engine, q4_lite engine, `strata-q4-lite`, CPU picture
reader, `package_engine.py` packaging and its acceptance checks), plus `strata-dsv41`
(`efa9d6dbe` + the gfx906 patch).  `/opt/strata/SOURCE.txt` records the commits and
patches; the engine manifests carry build id `53f58154d+p11`.  Compile time: 19.3 min
with `-j8` on CPUs 16-29 (cold ccache); image 9.4 GB (community image 9.4 GB).  All
device code is feature-agnostic `gfx906` (52/54/34/9 bundles for the default engine,
q4_lite engine, `strata-q4-lite`, `strata-dsv41`).

Verification (`docker/strata-gfx906/verify.sh`, Qwen4-35B-A3B UD-IQ4_XS standard arm,
interleaved with the community image, 3 runs each):

| image | decode tok/s, median (runs) | `--deterministic` window hashes | output hash |
|---|---:|---|---|
| `local/strata-gfx906:53f58154d-p11` | **92.0** (81.5 cold, 92.0, 92.5) | `ba3c82ef` (reference) | `46c2b399` |
| `mixa3607/strata-gfx906:v0.2.31-rocm-10.1` | 77.9 (77.9, 72.7, 78.4) | `ba3c82ef` | `46c2b399` |

Same window hashes as the released engine and as the reference runs of the
bench (bit-for-bit parity), and the ~93 tok/s of the own build (README: 92.9).

# Nightly CI: Strata stage

Phase 5 of `ci/nightly.sh` (`ci/README.md`): `STRATA_REPS` standard-arm runs of
`bench/ab_run.sh` with the image built by `docker/strata-gfx906/build.sh` (or
`STRATA_IMG`), then one `--deterministic --spec-follow --window-hashes` run compared
byte for byte with a reference stored under `$CI_ROOT/strata-ref/` (created by the
first run; `bench/whcmp.py` reports argmax agreement when they differ).  Strata runs
take the GPU lock and then the CPU lock.  Two consecutive runs with
`SKIP="smoke build tbo bench"` (about 3 min each):

| run | result |
|---|---|
| 1 | reference created: `qwen4-iq4xs-53f58154d-p11.wh` = `ba3c82ef`; decode 91.6 / 91.7 tok/s |
| 2 | **window hashes IDENTICAL to reference** (`ba3c82ef`); decode 92.2 / 92.2 tok/s; output hash `46c2b399` |

The CI timer (`ci/systemd/`) is documented in `ci/README.md` and was **not** installed
or enabled.

# Newer rocprofiler-sdk

Question: does a rocprofiler-sdk with the upstream fix (rocm-systems#9984, single
completion-monitor thread instead of the busy-waiting pool) trace Strata without the
`DEBUG_HIP_FORCE_GRAPH_QUEUES=1` recipe?

- Public TheRock nightlies cannot answer it: every public channel (`v2/<family>`,
  `whl-multi-arch`, `tarball-multi-arch`, `packages-multi-arch`) stops at
  2026-08-22 (`10.1.0a20260822`), before #9984 (2026-09-15); the image's own SDK
  (rev `7da43026`, 2026-09-25) is on a branch without it.
- So `profiling/newer-sdk/` builds rocprofiler-sdk **and ROCr** from
  `ROCm/rocm-systems` at the #9984 merge commit (`6cdcc6a088`) into a throw-away
  image on top of the ROCm 10.1 image (`/opt/rocprofiler-sdk-new`, ~5 min of compile
  each).  The new SDK alone crashes (`SIGSEGV in rocr::core::hsa_signal_handle::operator->`,
  #9984 was built on ROCr changes); with the matching ROCr it must be
  `LD_PRELOAD`ed, because `libamdhip64` carries an RPATH to the image's ROCr.

| `--kernel-trace` on `doorbell_repro --graph --fork --layers 10` | result |
|---|---|
| image SDK (1.4.1 rev 7da43026) | HANG (layer 1) |
| image SDK + `DEBUG_HIP_FORCE_GRAPH_QUEUES=1` / `ROCPROFILER_ASYNC_SIGNAL_HANDLER_THREADS=64` | OK |
| image SDK + new ROCr (preloaded) | HANG: the fix is in the SDK |
| new SDK without new ROCr | SIGSEGV |
| **new SDK + new ROCr, default scheduling** | **OK**, 604 dispatches, 3.37 ms/iter (no profiler: 3.1) |
| **Strata** (image q4_lite engine, Qwen4 bench arm, 32 tokens), new SDK + new ROCr, default scheduling, normal exit | **OK**: rc 0, 50 809 dispatches written, output hash `0a7e8c84` = untraced run, decode 51.1 tok/s under tracing (57.6 untraced) |

So the upstream fix resolves both problems seen with the image's SDK - the deadlock
*and* the teardown abort - without serialising the graph.  Until a ROCm build with
it is packaged for gfx906, the throw-away image (`test_newer_sdk.sh` shows the exact
invocation) is the better profiling path; `DEBUG_HIP_FORCE_GRAPH_QUEUES=1` remains
the zero-build fallback.  A clean re-run of `test_newer_sdk.sh` (rebuilt image)
reproduced it: reproducer OK with the new SDK in all three variants (3.3-3.4 ms/iter),
image SDK HANG; Strata rc 0, 50 809 dispatches, output `0a7e8c84`, 51.6 tok/s.

# Radeon VII on real hardware

The Radeon VII was installed on 2026-12-20 in place of the Pro VII (host PCI 04:00.0,
VM 01:00.0, `1002:66af` rev c1, subsystem `1002:081e`, VBIOS **113-D3600200-105**);
VFIO passthrough and vendor-reset work unattended (`reset result = 0`).  Measurements
on 2026-12-21 (kernel 7.0, ROCm 10.1 image, llama.cpp master `6a72ead811`).

## Target ID: `sramecc+`, not `sramecc-`

| what | observed |
|---|---|
| amdgpu kernel log | `MEM ECC is not presented.`, `SRAM ECC is not presented.`, `RAS INFO: ras initialized successfully, hardware ability[4] ras_mask[4]`, `Failed to read EEPROM table header, res:-5` |
| `/sys/.../ras/` | `features` = `feature mask: 0x4` (bit 2 = GFX only; the Pro VII had `0x105`: UMC + GFX + MMHUB), `gfx_err_count` = `ue: 0 ce: 0`, `gpu_vram_bad_pages` empty, no `umc_err_count` |
| KFD topology | `capability 0xac63a280`: `HSA_CAP_SRAM_EDCSUPPORTED` (`0x04000000`) set, as on the Pro VII (`0xac73a280`; the two differ only in bit `0x00100000`) |
| rocminfo / HIP | **`amdgcn-amd-amdhsa--gfx906:sramecc+:xnack-`**, `gcnArchName=gfx906:sramecc+:xnack-` |

Why: KFD sets `HSA_CAP_SRAM_EDCSUPPORTED` when `adev->ras_enabled` has the GFX block
(`kfd_topology.c`), and amdgpu force-enables GFX RAS for VBIOS part numbers containing
`D16406` or `D36002` (`amdgpu_ras.c`, `amdgpu_ras_get_quirks`) - ours is
`113-D3600200-105`.  So ROCr presents this Radeon VII exactly like a Pro VII / MI50,
although the hardware reports neither SRAM nor memory ECC.  Whether a given Radeon VII
is `sramecc+` or `sramecc-` therefore **depends on its VBIOS (and on the amdgpu quirk
list of the running kernel)**, not on the board model; the "Radeon VII = sramecc-"
assumption of the earlier sections (taken from public reports) does not hold for this
card.  Consequences:

- For this card the TheRock#9127 failure mode is moot: `sramecc+`-only objects load
  (probe: `gfx906`, `gfx906:sramecc+` and the retargeted object PASS); objects built
  for `gfx906:sramecc-` now **fail** with "device kernel image is invalid" (reported
  as INFO by `host/validate-radeon-vii.sh`).
- The feature-agnostic `gfx906` builds (all our images) remain the right choice: they
  load on both variants.  The retarget tooling stays useful for `sramecc-` boards
  (other VBIOSes, MI50 with ECC off).
- No memory ECC: `ras/` has no UMC counters, so the CI's UMC/bad-page checks are
  empty on this card; the RAS EEPROM read fails as on the Pro VII (nothing to persist).

## Clocks, power, link

| item | Radeon VII | Pro VII (before) |
|---|---|---|
| `pp_dpm_sclk` | 9 levels 700-**1801** MHz | 859-1700 MHz |
| `pp_dpm_mclk` | 350 / 800 / 1000 MHz | same |
| `power1_cap` | **250 W** (= default = max; min 0) | 190 W |
| crit temps edge / junction / mem | 100 / 110 / 94 C | 100 / 105 / 94 C |
| PCIe link | **8.0 GT/s x16** (max 8.0: the slot/riser gives PCIe 3.0) | 16 GT/s x16 |
| pinned H2D / D2H | 12.8 / 13.5 GB/s | 12.6 / 12.9 GB/s |
| `ppfeaturemask` | `0xfff7bfff` (overdrive off) | same |

Under load (prefill benchmark, 1.5 s samples) the card ran at sclk 1749-1801 MHz,
mclk 1000 MHz, 184-243 W, junction 71-73 C: no throttling, and it can use its 250 W.

## Results (validation script + nightly CI)

`host/validate-radeon-vii.sh` on the real card: **0 failures** (13 checks: target ID,
four probes, rocm_smoke, llama.cpp image bench, master test-backend-ops subset 11 299/11 299,
three Strata variants, MIOpen convolution with verification, health).  `ci/nightly.sh`:

| metric | Radeon VII | Pro VII (2026-12-18) |
|---|---:|---:|
| HBM STREAM copy / triad | **811.7-824.0 / 745 GB/s** | 765 / 693 GB/s |
| device-to-device memcpy | 821 GB/s | 795 GB/s |
| SGEMM / HGEMM / GemmEx f16->f32 (4096) | **12.6 / 19.4 / 13.0 TFLOPS** | 11.2 / 17.0 / 11.3 |
| test-backend-ops HIP (master `6a72ead811`) | **19 743 OK / 0 FAIL** | 19 552 / 0 (`3ea58b123c`) |
| test-backend-ops Vulkan (RADV) | 22 622 OK / **1 FAIL** (see below), 1 aborted chunk | 22 461 / 0 |
| llama-bench Llama-3.1-8B Q4_K_M HIP pp512 / tg128 | 712-720 / 90.4-95.2 | 647 / 84.1 |
| same, Vulkan | 855-870 / 101-105 | 729 / 92.4 |
| Qwen4-35B-A3B UD-Q4_K_XL `--n-cpu-moe 16`, HIP / Vulkan tg128 | 33.4 / 26.7 (CPU-bound, host shared with 3 other agents) | 34.6 / 25.5 |
| Strata (own image `53f58154d-p11`) parity | **window hashes identical** to the reference `ba3c82ef` | identical |
| Strata decode (Qwen4 UD-IQ4_XS bench arm) | **95.0 tok/s** | 92.0 |
| health | RAS 0/0, no resets, no VM faults, 0 new amdgpu kernel lines | same |

The single Vulkan failure is `MUL_MAT(type_a=f16, m=131, n=137, k=64, bs=[2,1],
nr=[2,1], m_v=133, pad=4)` (NMSE 1.02): a padded/strided f16 case added upstream after
our Pro VII run, so it is a new llama.cpp master / RADV issue rather than a card issue
(HIP passes it).  Not investigated further.

The Radeon VII is 6-8 % faster than the Pro VII on HBM-bound work (higher sustained
HBM throughput) and 10-14 % on compute (1801 vs 1700 MHz, 250 vs 190 W).

# Task 4 - driver-level observations

| observation | evidence | assessment / recommendation |
|---|---|---|
| `Failed to read EEPROM table header, res:-5`, preceded by `smu_v11_0_i2c_transmit *ERROR* Received I2C_NAK_7B_ADDR_NOACK` and `TX was terminated` at every boot | `journalctl -k -b` | amdgpu treats VEGA20 (MP1 11.0.2) as having a RAS EEPROM on the SMU I2C bus (address from the VBIOS or `EEPROM_I2C_MADDR_0`); on this board nothing ACKs that address.  In `amdgpu_ras_init_badpage_info()` the failure only sets `is_eeprom_valid = false`: RAS recovery still initialises (no "Failed to initialize ras recovery"), UEs still retire pages **in memory** for the current boot, but `amdgpu_ras_save_bad_pages()` refuses to write ("EEPROM data corruption") and nothing is reloaded at the next boot, so the bad-page threshold/RMA logic never sees history.  Not a functional problem today (0 bad pages, 0 CE/UE).  It could not be determined from here whether Pro VII boards simply lack the EEPROM or the I2C path fails under VFIO; no host-side amdgpu boot exists to compare (the card has always been bound to vfio-pci). Recommendation: leave it; monitor `ras/umc_err_count` and `ras/gpu_vram_bad_pages` (done by `ci/gpu_health.sh`); if UEs ever appear, record the pages externally and consider `amdgpu.bad_page_threshold`. The Radeon VII (no ECC -> no RAS blocks enabled) is expected not to attempt the EEPROM read at all (the driver also special-cases "VEGA20 Gaming"); to be confirmed when it is installed (`host/validate-radeon-vii.sh` records the boot log). |
| Pro VII reports `sramecc+` although the kernel logs `SRAM ECC is not presented` | `MEM ECC is active.` / `SRAM ECC is not presented.` / `ras_mask[105]` (UMC+GFX+DF), KFD `capability` bit 26 set | `amdgpu_ras_get_quirks()` force-enables GFX RAS for VBIOS part numbers containing `D16406`/`D36002` ("vega20 workstation sku ... GC EDC can not write"); our VBIOS is `113-D1640600-104`.  KFD sets `HSA_CAP_SRAM_EDCSUPPORTED` from the GFX RAS bit, hence `sramecc+`.  Expected; it is why the two cards report different target IDs. |
| `PCIE atomic ops is not supported` | boot log | Expected under VFIO/this root port; harmless for HIP (no system-scope atomics used by our stacks); host-mapped spin waits in Strata use plain loads/stores. |
| Clocks/power | `pp_dpm_sclk` 9 levels 859-1700 MHz, `pp_dpm_mclk` 350/800/1000 MHz; idle 860/350 MHz, under load 1700/1000 MHz; `power1_cap` 190 W = default = max (min 0); overdrive disabled (`ppfeaturemask 0xfff7bfff`); edge/junction/mem crit 100/105/94 °C | Behaves as specified; during the CI runs sclk stayed at 1700 MHz, junction ≤ ~82 °C at 146 W.  No action. |
| PCIe link | `16.0 GT/s x16` (max 16 GT/s x16); pinned H2D/D2H 12.6/12.9 GB/s | Full PCIe 4.0 x16. |
| Workqueue warnings | `svm_range_restore_work`, `amdgpu_amdkfd_restore_userptr_worker`, `kfd_process_wq_release` "hogged CPU for >10000us ... consider switching to WQ_UNBOUND" (41 times this boot) | Kernel 7.0 workqueue watchdog diagnostics triggered by large pinned/userptr ranges (Strata `hipHostRegister`s large host ranges for its expert arena).  Not errors; they correlate with engine start/stop.  Could add latency jitter on the CPU running the worker; no action unless the CPU pinning of the benchmark collides. |
| No GPU resets, ring timeouts, VM faults or RAS events | `ci/gpu_health.sh` before/after all runs | Healthy. |


# Not verified

- **Real `sramecc-` silicon.**  The Radeon VII we got reports `sramecc+` (VBIOS
  quirk), so the `sramecc-` conclusions still come from the static target-ID analysis
  and the doctored KFD topology; the `d16` high-half behaviour on hardware without
  SRAM ECC was not exercised.
- **Upstream images with sramecc+-only objects**: the official ROCm 7.1 rocBLAS has
  no gfx906 code at all (verified); an upstream build that ships *sramecc+-only*
  gfx906 objects was not found/downloaded, so the retarget recipe was verified on a
  constructed image (own `gfx906:sramecc+` builds, all three packagings) instead.
- The rocBLAS overlay (`local/rocm-gfx906-rocblas:7.1.0`) was checked with
  `rocm_smoke` (SGEMM/HGEMM/GemmEx) only - not with rocBLAS' own test suite, and
  hipBLASLt/hipSOLVER/MIOpen of that image (no gfx906 code either) were not rebuilt.
- `strata-dsv41` in the image was only checked to start and resolve its libraries
  (no DeepSeek-V4.1 run with the image); `strata-q4-lite` (`.strata` tiers) and the
  default-geometry engine (Flash-Next) of the image were not benchmarked, only the
  q4_lite engine (Qwen4).
- The newer rocprofiler-sdk was tested at one commit (the #9984 merge, built with its
  own ROCr preloaded into the 10.1 stack), on the reproducer and one short Strata
  bench run; not at develop head, not with `--serve`, not for counters/PC sampling.
- `rocprof-sys` on Strata, ATT/thread trace, counter collection (`--pmc`) on
  Strata: not tried (counter collection uses the same interception).
- RAS EEPROM: whether Pro VII boards lack the EEPROM or the I2C transaction fails
  under VFIO could not be determined (no bare-metal amdgpu boot of this card in the
  host logs; host is read-only for this work).  RAS bad-page *retirement* was not
  exercised (no errors occurred).
- MIOpen/rccl/rocFFT/rocRAND/rocSOLVER/rocSPARSE were checked statically (all
  `gfx906`/any); at runtime only rocBLAS/hipBLAS (smoke) and MIOpen (one
  convolution) ran.  rccl needs 2 GPUs.
- llama.cpp `test-backend-ops` mode `perf`/`grad` and server/batched workloads,
  long contexts, and multi-GPU (`-sm layer/row`) were not run.


# Recommended next steps

1. When the Radeon VII arrives (after the staged host reboot): `host/validate-radeon-vii.sh`
   (expects `sramecc-` on `66af`, `sramecc+` on `66a1`; the `sramecc+` probe must
   FAIL with "invalid image" on the VII and the retargeted one PASS).  Also check
   that the Radeon VII boot log has no EEPROM line and no `ras/` directory.
2. Keep building own binaries for the feature-agnostic target `gfx906`
   (`CMAKE_HIP_ARCHITECTURES=gfx906`, `AMDGPU_TARGETS=gfx906`), never
   `gfx906:sramecc+`; never relabel `sramecc-` objects to run on ECC cards.
   Before adopting a new ROCm/llama.cpp/Strata image, run `rocm/run_matrix.sh`
   and reject any `gfx906:sramecc+`-only object (or apply `rocm/Dockerfile.retarget`
   / `rocm/Dockerfile.rocblas-gfx906`).
3. Enable the nightly CI only if wanted (steps in `ci/README.md`; user decision; it
   shares the locks politely but takes ~70-90 min when contended).  Keep
   `$CI_ROOT/strata-ref/` when changing the patch series on purpose only after
   re-baselining (delete the reference).
7. Use `docker/strata-gfx906/build.sh` for every change of the patch series: it is the
   reproducible artefact the bench and the CI refer to (`<UPSTREAM>-p<N>` tag).
4. Profiling Strata: prefer the throw-away rocprofiler-sdk + ROCr build of
   `profiling/newer-sdk/` (no hang, no teardown crash, real graph schedule); fall back
   to `profiling/strata_serve_prof.sh` (`DEBUG_HIP_FORCE_GRAPH_QUEUES=1`, SIGINT once
   idle).  Ask the ROCm 10.x/gfx906 image maintainer (ML-gfx906) to pick up #9984 and
   update the drafted upstream report: the deadlock is fixed upstream, the remaining
   ask is a regression test with `doorbell_repro.hip`.
5. For llama.cpp on these cards: Vulkan/RADV for dense models (faster here), HIP
   for MoE with expert offload (`--n-cpu-moe 16` on 16 GB for Qwen4-35B-A3B
   UD-Q4_K_XL); re-check after Mesa/llama.cpp updates via the CI.
6. Driver: nothing urgent.  Monitor `ras/*_err_count` and `gpu_vram_bad_pages`
   (CI does).  Because bad pages are not persisted (EEPROM unreadable), record
   any future UE events externally.  Optionally report the EEPROM NAK on Pro VII
   to amd-gfx with a bare-metal boot log to tell VFIO apart from missing hardware.

