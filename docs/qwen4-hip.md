# Strata 0066 full HIP build for gfx906

[Offline build test](../tools/qwen4_hip_build.py) · [172 full kernel records](data/qwen4-hip.csv) · [Cached inputs](../tools/maya_hip_inputs.csv)

**The original `gfx906_narrow.cu` and all three patch combinations passed host and device compilation.** Each build used the complete translation unit, including Strata's hyper-connection (HC) argument checks, both device headers and all dense dispatch branches. A second serial build reproduced all 172 records. The test did not link the Strata application, execute a GPU kernel, compare device results or measure performance.

| Build | Registered kernels | Dense kernels referenced by host launches | HC kernels referenced by host launches |
|---|---:|---:|---:|
| 0066 | 33 | 24 | 3 |
| [Alignment](../tools/qwen4_alignment.patch) | 33 | 24 | 3 |
| [Rows and depth](../tools/qwen4_narrow_rows.patch) | 53 | 36 | 3 |
| Both patches | 53 | 36 | 3 |

## What activates the original path

- **Compilation.** The gfx906 toolchain sets `STRATA_HIP_GFX906=1`. Its forced `cuda_runtime.h` also includes `strata_hip.h`, which defines that macro. Preprocessing with just the forced header confirmed the definition on both host and device. Defining the macro as zero still satisfies the source's `defined(...)` guard. Omitting both the definition and the forced header produced an object with an empty initializer, two functions returning false and no embedded GPU image.
- **Caller.** [0065](../engines/strata/patches/0065-gfx906-narrow-windows-hyper-connection-read-of-1.4-r.patch) adds the source to the GPU engine. In the reconstructed [0066](../engines/strata/patches/0066-gfx906-narrow-windows-dense-products-and-the-output-.patch) caller, `native_mmvq.cu` first considers the tensor-core path. In the pinned `dense_i8_tc.cu`, HIP gives `current_cc() == 0` and that path requires at least 75. Narrow dispatch then precedes wide dispatch and records dense ID 32 on success. This caller check is from source inspection.
- **Selector.** The original dense path defaults to enabled. It accepts Q8_0, Q4_K, Q5_K and IQ4_XS for 1–4 columns, 2048 or 4096 inputs and at least 1024 outputs divisible by eight. Both selectors declined Q6_K in the CPU test. `STRATA_GFX906_NARROW_DENSE=0` disables the path and `STRATA_GFX906_NARROW_TYPES` filters it. The switches are cached on first use.

The rows/depth patch compiles both alternatives. Each switch requires exactly `1` at runtime. The alignment patch changes load expressions at compile time. A separate [CPU launch recorder](../tools/qwen4_narrow_check.cpp) runs the original and patched selector logic with GPU launches replaced by recording calls. It checks default, rows, depth, both, disabled, type-filtered and malformed settings. The rows sweep covers 989,216 shapes. The selected dense specializations match the launch references in the compiled HIP host objects. The recorder is separate from the full HIP translation units.

## Static results

The separate [DPP reduction trial](qwen4-dense267.md) covers the original 24 dense launch layouts. It keeps both the load count and the original spills. The [hyper-connection trial](qwen4-hcf266.md) leaves all dense kernels unchanged.

| Q4_K, 4096 inputs | VGPRs | VGPR spills | Private bytes | Signed dot sites | VM waits |
|---|---:|---:|---:|---:|---:|
| Four columns, original | 128 | 2 | 12 | 160 | 16 |
| Four columns, depth | 114 | 0 | 0 | 160 | 14 |
| Three columns, rows | 117 | 0 | 0 | 120 | 12 |

**Depth.** `STRATA_GFX906_NARROW_DEPTH=1` selects two rows in flight for Q4_K at four columns and 4096 inputs. The original specialization remains available. With only depth enabled, three columns still use its four slots. Every other spilling specialization in the images is a Q5_K template without a host launch reference.

**Rows.** `STRATA_GFX906_NARROW_ROWS=1` selects three slots for three columns. The eight ordinary three-slot layouts contain 25% fewer static signed dots than their four-slot counterparts. For Q5_K with 4096 inputs, 2–4 columns and an output count divisible by 8 but not 16, the patch selects four rows per pass and one in flight to keep the two teams paired at barriers.

**Alignment.** The [isolated probe](qwen4-alignment.md) used substitute vector types and separate instantiations. In the full builds the alignment patch preserved the code bytes of 27/33 kernels, or 45/53 with rows and depth present. All changed bodies were IQ4_XS. The 2048-input, one-column body grew from 3256 to 3260 bytes and gained one wait instruction. Register counts, spill metadata, 16-byte load counts and signed dot counts matched across each pair. The rows/depth patch preserved every pre-existing kernel body under both alignment settings. Code hashes alone cannot establish numerical equivalence for changed bodies.

## Reproduce locally

Run from the repository root with Python 3, Git, `ar`, LLVM and LLD 23.1.8 on the Mac. Set `strata` to the local Niko1221/Strata v0.2.31 Git repository containing commit `53f58154dc32c889d34be7ccd2a0985fc4fa97c7` or to an extracted source root. Set `inputs` to the local directory of nine cached files. The first command verifies the saved CSV. The second prints a fresh CSV for a byte comparison.

```sh
export PATH="/opt/homebrew/opt/lld/bin:/opt/homebrew/opt/llvm/bin:$PATH"
python3 -B tools/qwen4_hip_build.py --strata "$strata" --inputs "$inputs" --clang clang++
python3 -B tools/qwen4_hip_build.py --strata "$strata" --inputs "$inputs" --clang clang++ --csv | cmp - docs/data/qwen4-hip.csv
```

The runner reads pinned Git blobs locally and works in a temporary directory. It verifies all five base headers, including `fused_gr.hpp`, its dependency `window_limits.hpp` and the three HIP compatibility headers. It applies the relevant header changes from 0001, 0024 and 0025, then checks the patched blob IDs. Patches 0065 and 0066 supply the public header and the three narrow source files. The original `.cu` blob is `cf18c29961e74c60592396cef763ab644aabc52a`. The two optional patches are reversed and source restoration is checked.

[The cached-input helper](../tools/maya_hip_build.py) verifies sizes and digests before extracting ROCm 7.2.4 headers, AMDGPU bitcode and a Linux sysroot. Clang compiles serially in C++17 mode at `-O3` with the gfx906 compatibility include path, forced runtime header and patch 0050's `q4_lite` default of `STRATA_VERIFY_MAX_T=64`. The test checks compiler dependencies and bitcode selection. LLD links the gfx906 wave64 image embedded in each Linux x86-64 host object.

All CSV rows have `scope=full`. The runner extracts the embedded image, rejects undefined device symbols, checks host registration against HSA metadata and hashes the bytes of each kernel symbol. `host_ref` counts a kernel as referenced only when host code outside registration refers to it directly or calls a compiler-generated HIP wrapper that launches it. `dense_modes` lists which of the four unfiltered settings selected that layout for at least one tested shape. A blank cell denotes HC or an unreferenced dense template.
