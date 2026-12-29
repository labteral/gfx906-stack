# Experiment 143 · Short expert windows on gfx906

**Test gate and up first.** A two-entry IQ1_S gate/up kernel needs 72 vector registers, down from 74. The corresponding paired down kernel needs 62, up from 47. The two projections have independent switches. Both default off. All results below come from compiling and testing offline.

[Patch](../tools/maya-ne143.patch) · [Compiler results](data/maya-ne143.csv) · [Selector and HIP checks](../tools/maya_ne143.py) · [CPU arithmetic checks](../tools/maya_ne143_math.py)

![Code size, vector registers and waits for three expert paths](img/maya-ne143.svg)

## How often could this apply?

The [logged widths](data/maya-xq134.csv) come from the two passing rank 131 sessions, each running alone. A window of two or three positions can contain several picks of one expert. The engine normally launches a kernel with room for four entries per pass. It checks each entry before computing it. A smaller capacity can remove branches and reduce the live state, while the actual number of useful dot products stays the same.

| Task | Width 2 | Width 3 | Share of logged rounds | Share of rows in those logs |
|---|---:|---:|---:|---:|
| A1 agent | 1,063 | 863 | 1,926 / 3,240 (59.44%) | 4,715 / 11,906 (39.60%) |
| B1 coding | 1,087 | 862 | 1,949 / 3,405 (57.24%) | 4,760 / 14,011 (33.97%) |

The [round audit](maya-rounds142.md) counts a further 191 A1 and 142 B1 rows outside the width log. Width is the number of positions in one verification window. It does not measure concurrent requests, live expert entries, kernel calls or a share of GPU time.

## What was built

The only engine change is in the host selectors in `ds4_iq.cu`. At the pinned revision `win_experts` in `ds4_gguf.cu` passes the window width to the IQ projection functions. The new selector requires grouped input, a hidden size of 5,120, an expert size of 2,304 and a maximum of two or three entries. It chooses the existing template at that capacity. Other widths and the upstream five/six-entry switch keep their behavior. The template still loops over all entries in the group. Routing, weight bytes, quantization and accumulation order are unchanged.

The figure uses one row per gate/up warp and four per paired down warp. It assumes persistent IQ1_S and regular IQ2_XXS, one row pass and no early loads. On a device reporting 60 compute units the pinned HIP auto selector permits persistence for IQ1_S. Environment overrides and device queries can change the choice. Confirm the selected paths on hardware.

Clang 23.1.8 at `-O3` compiled the entire translation unit for Linux x86-64 and `gfx906:sramecc+:xnack-`. The linked device image had no unresolved symbols. All 30 new kernels and their 15 controls have host registrations and launch references. The extra kernels grew the combined object by 207,216 bytes. All 45 entries have zero compiler-reported spills or private scratch. Each smaller entry has fewer static wait instructions and a smaller body than its matched four-entry control. Fewer static instructions cannot predict how many instructions execute, how long the GPU waits or how many blocks can run at once.

The build without the compile switch reproduced the unpatched object byte for byte. Enabling the switch moves code and tables. For each control, the audit checks that the PC-relative load points at the expected IQ codebook, clears just the four displacement bytes for hashing and compares the remaining instructions and resource counts with the separate control. Both patch orders with [experiment 140](maya-q6.md) apply and reverse cleanly. The compiler comparison isolates 143.

## Reproduce without a GPU

Use a local [Project Maya](https://github.com/mw00/project-maya/tree/51748ca0ee993e970e7dd15f06bbac624531e102) Git repository containing that revision. The check extracts a temporary copy and reconstructs the public rank 131 base. The first command only needs the public CSV files.

```sh
python3 -B tools/maya_ne143.py
python3 -B tools/maya_ne143.py --maya "$maya"
python3 -B tools/maya_ne143_math.py --maya "$maya"
CXX="$clang" python3 -B tools/maya_ne143_math.py --maya "$maya" --sanitize
```

The [host recorder](../tools/maya_ne143.cpp) checks 327,680 combinations across shapes, widths, activation modes, compiler settings and exact runtime flags. The [arithmetic test](../tools/maya_ne143_math.cpp) simulates ordinary grids on CPU with three generated inputs. It compares 10,616,832 FP32 lane values before warp reduction, 5,184 independent scalar samples and 1,474,560 paired folds. All matched. It serializes shared setup and cannot test device barriers, shuffle results, persistent scheduling, GPU rounding or final task correctness.

For the three complete object builds use an AMDGPU-enabled LLVM toolchain with LLD, HIP bundler and LLVM utilities on PATH. Set `clang` to clang++ and `inputs` to the [pinned packages](../tools/maya_hip_inputs.csv). Replace `--inputs "$inputs"` with `--fetch` to download those inputs into the temporary build. Add `--csv` to print the new compiler records instead of comparing against the published ones.

```sh
python3 -B tools/maya_ne143.py --maya "$maya" --inputs "$inputs" --clang "$clang"
```

## Reversible hardware test

Apply the patch to an isolated rank 131 tree. Add `-DDS4_TEST_NE143=1` when compiling the HIP translation unit. Leave both environment variables unset for each control. In a fresh process set only `DS4_TEST_NE143=1` for the first candidate. The independent down test uses only `DS4_TEST_NE143_DOWN=1`. The selectors accept the exact string `1` and cache the decision. A single diagnostic per projection, type and capacity confirms selection before dispatch. Confirm execution with a separate trace on a fixed prefix before timing. A diagnostic alone cannot prove that a graph replay ran the kernel.

Hold expert routing, drafting, power settings and prompts constant. Compare checksums and outputs on small windows before trying the [control, candidate, control sequence](maya-rounds142.md) with full A1 and B1 separately. Report verified task outcomes, tok/s, time to first token, task time, GPU Wh and joules per streamed token. Reject any quality regression. Keep concurrent work in a separate series. Unset the flags and restart to disable the selectors. Reverse the patch with `git apply -R` and rebuild without the define for full rollback.
