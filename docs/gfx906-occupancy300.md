# Checking the HIP block limits before a timing run

**Radeon VII · 30 December 2026 · Offline results.** Two DeepSeek kernels could keep one extra block per compute unit. The Qwen 4 readers use more vector registers and retain their previous block limits. The [nine estimates and image digests](data/gfx906-occupancy300.csv) cover one kernel in each build. No device has been queried yet.

![Estimated block limits for two DeepSeek and two Qwen 4 projections on 60 compute units](img/gfx906-occupancy300.svg)

| Comparison | Input shape | Static + dynamic LDS, bytes | Estimated blocks per CU |
|---|---|---:|---:|
| [DeepSeek down](maya-grid296.md#down-projection) | Four-slot IQ1_S | 8,272 + 0 | 4 to 5 |
| [DeepSeek gate/up](maya-grid296.md#gate-and-up) | Four-slot IQ1_S | 8,272 + 0 | 3 to 4 |
| [Qwen 4 down](qwen4-batch298.md) | 512 inputs, Q4_K | 0 + 2,304 | 4 in both |
| [Qwen 4 gate/up](qwen4-iq299.md) | 2,048 inputs, IQ4_XS | 1,024 + 9,216 | 3 in all three |

Each block contains four 64-lane waves. The [resource model](maya-grid296.md#how-the-cap-is-estimated) accounts for vector registers, scalar registers and shared memory (LDS). Strata reserves four activation rows of 36 bytes per 32 values even for one position. The Qwen 4 capacity column therefore includes that allocation. Multiplication by 60 gives a whole-device bound. The actual grid can be smaller, and queued blocks can run at different times.

Maya caches a successful HIP occupancy result per device and kernel. For these persistent paths it caps the grid at the smaller of the work count and the reported capacity. On a failed query or a nonpositive limit it can fall back to one block per work item. Check that the intended function actually runs before attributing any change in performance to the grid. The [module and runtime entry points](https://github.com/ROCm/rocm-systems/blob/97f5574fe2fdc7bef44fb01545347912ee9f1779/projects/clr/hipamd/src/hip_platform.cpp#L592-L658) share an occupancy calculation in ROCm 7.2.4. The stand-alone module check cannot detect a failed host stub registration in the engine or measure active waves.

## Prepare without a GPU

The [builder](../tools/gfx906_occupancy.py) uses the [Maya and llama.cpp commits, Linux packages and LLVM tools](maya-linux.md#reproduce) or the [Strata commit and headers](qwen4-fold257.md#reproduce-and-reverse). Use a new directory per comparison. Each invocation verifies the entire device images against the published digests before writing them. The DeepSeek path compiles only `ds4_iq.cu`, checks the code objects against the ones extracted from the linked executables and cross-links the host query against the cached HIP library. The Qwen 4 path repeats the original full translation unit checks, including the disabled build.

```sh
set -e
python3 -B tools/gfx906_occupancy.py
python3 -B tools/gfx906_occupancy_test.py
for family in deepseek-down deepseek-gate
do
  python3 -B tools/gfx906_occupancy.py --prepare "$family" --directory "$out/$family" \
    --maya "$maya" --llama "$llama" --inputs "$inputs" --link-inputs "$link_inputs" --clang "$clangxx"
done
for family in qwen-down qwen-gate
do
  python3 -B tools/gfx906_occupancy.py --prepare "$family" --directory "$out/$family" \
    --strata "$strata" --inputs "$inputs" --clang "$clangxx"
done
```

To verify an existing directory without rebuilding or loading HIP, use `--verify` in place of `--prepare` and supply only the family and `--directory`. Keep the four groups separate. Each directory must contain exactly the expected `.co` files. The [host-only tests](../tools/gfx906_occupancy_test.py) use a synthetic API and exercise wrong versions, device shapes, targets, module errors, damaged inputs, missing results and resource mismatches. They also check cleanup on failed queries.

## Device check after migration

The [DeepSeek synthetic test](gfx906-probe308.md) and [Qwen 4 synthetic test](qwen4-probe309.md) reuse these image directories and add their respective original modules. The occupancy query below only reads the module limits.

Only `--query` contacts HIP. Use an idle Linux x86-64 test machine with a C++17 compiler and ROCm 7.2.4, and set `device` to the visible HIP ordinal of the intended Radeon VII. Keep the architecture that the driver reports. Point `--rocm` at the installation prefix if it differs from `/opt/rocm`.

```sh
set -e
for family in deepseek-down deepseek-gate qwen-down qwen-gate
do
  python3 -B tools/gfx906_occupancy.py --query "$family" --directory "$out/$family" \
    --device "$device" > "$out/$family-hip.csv"
done
```

The [query](../tools/gfx906_occupancy.cpp) checks the header and runtime version, 60 compute units, wave64 and 64 KiB of LDS per compute unit. The DeepSeek images specify `gfx906:sramecc+:xnack-`. The Qwen 4 images allow either setting of each feature on gfx906. The [AMDGPU ELF flags](https://llvm.org/docs/AMDGPUUsage.html#elf-header) describe that distinction. If a target differs, keep the device settings and rebuild for that target separately.

The helper loads each verified module, resolves the expected symbol, reads [HIP function attributes](https://github.com/ROCm/rocm-systems/blob/97f5574fe2fdc7bef44fb01545347912ee9f1779/projects/clr/hipamd/src/hip_module.cpp#L112-L149), queries the block limit and unloads the module. This initializes HIP and can consume GPU memory temporarily. It launches no kernels, reads no weights and changes no persistent settings. The helper exits after the group. The build directory contains only code objects, separate from all engines.

A nonzero exit or a `match` value of zero calls for investigation. Keep any mismatches in the local results. With matching limits, check launches and fixed outputs before [A1 and B1 separately](maya-pilot.md#measure-and-roll-back) or [a separate Qwen 4 trial](qwen4-iq299.md#reproduce-and-reverse). Record the real grid, task checks, TTFT, wall time, single-session decode, GPU Wh and joules per correct task. Report concurrent tests separately. The query requires no changes to the serving binaries or driver.
