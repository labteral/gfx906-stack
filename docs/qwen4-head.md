# A read-only Q6_K vocabulary head for gfx906

**Keep the native bytes.** The [row experiment](qwen4-q6.md) finds duplicate high-bit reads in 0012. Its reversible packed row requires a dedicated reader. The [standalone patch](../tools/qwen4_head.patch) lets pairs of lanes exchange the high bytes in registers while retaining eight consecutive GGUF blocks per row. It adds no weight copy, persistent workspace, allocation, packing step or pointer registration. The four additional kernels contribute 18,356 bytes of device instructions plus metadata. Total resident VRAM was not measured.

The target is the [documented UD-IQ4_XS file](report-qwen4-gfx906.md) for Qwen4-35B-A3B, architecture `qwen4exp`, Strata geometry `q4_lite`. Its `output.weight` is Q6_K (type 14), with 248,320 vocabulary rows of 2,048 inputs. The IQ4_XS label describes the gate/up experts. This audit used the public sources and synthetic inputs only.

![Weight requests and wait sites in the Q6_K verifier head](img/qwen4-head.svg)

## Which readers need the original bytes

[Experiment 163](qwen4-pair163.md) tests another change independently. It preserves the original 0012 reads and splits the final reduction across the two halves of each group. Run these trials separately on the same baseline.

The base is [Niko1221/Strata v0.2.31](../engines/strata/UPSTREAM), commit `53f58154dc32c889d34be7ccd2a0985fc4fa97c7`, with the [public series](../engines/strata/patches) through 0067. Paths here are relative to its `engine/src`.

* `core/native_head.cpp` loads a shape-checked `output.weight`. The embedding loader looks up `token_embd.weight` separately. In `core/native_dense.cpp`, `eligible` requires a `blk.` name. These ordinary loads do not imply that a pointer and a shape uniquely identify a call. A tied dense caller can present exactly the same address and dimensions.
* `core/mtp.cpp` and `core/dflash2.cpp` can gather vocabulary rows by byte stride for a draft head. MTP can also pass the full matrix to ordinary MMVQ. A row permutation would silently give these consumers a different representation. Mapped host storage, split handling and the unload/reload cycle in `program/generate.cpp` under `--prefill-head-alias` also complicate pointer lifetimes.
* `kernels/cuda/native_mmvq.cu` already has an S26 packer. Despite an in-place comment in the loader, `native_q6_k_pack` allocates a **second** buffer, copies whole-matrix `ql`, `qh`, scales and half planes at 256-byte boundaries and registers the original address. The [earlier prototype](../tools/qwen4_q6.hpp) instead rearranges bits per lane within each row. Both require another 417,177,600 bytes (397.85 MiB) here if the native image stays available. The `STRATA_Q6_PACKED=1` architecture default in `core/arch_defaults.cpp` belongs to gfx1151. A registered copy can be bypassed during self-test, for a shape mismatch, or for multiple columns with `g_multi_exact` false.

## Opt in and roll back

The patch is outside the numbered series. It applies to a disposable Strata tree **after 0067**. From the stack root, set `tree` to that tree and use the following commands for a source-only round trip. The test runner below does its own round trip in a temporary directory.

```sh
patch_file="$PWD/tools/qwen4_head.patch"
git -C "$tree" apply --check "$patch_file"
git -C "$tree" apply "$patch_file"
git -C "$tree" apply --reverse --check "$patch_file"
git -C "$tree" apply --reverse "$patch_file"
```

In a build with the patch applied, set **`STRATA_GFX906_Q6K_HEAD_SHARE=1`** before process startup and graph capture. Leave `STRATA_GFX906_Q6K_RR` unset. The gate checks the call site, storage, type and dimensions. Another model with the same native verifier head can match. Start a fresh process with the switch unset or zero for the original selection. The code caches the setting. Removing the patch and rebuilding also removes the extra code.

1. Only the final short-window native head call in `core/verify.cpp` can pass the new tag. It requires a loaded, unsplit, device-resident Q6_K head without a bitplane copy. Split, bitplane and interleaved handlers keep priority. HIP reports interleaved MMVQ unsupported and the bitplane capability check fails on HIP. The separate single-pass call above eight columns, logits recovery, MTP, direct Q6_K and ordinary dense calls keep their original entry points.
2. The original MMVQ selector runs first. HIP's tensor core check fails. [0066](../engines/strata/patches/0066-gfx906-narrow-windows-dense-products-and-the-output-.patch) rejects type 14 even with `STRATA_GFX906_NARROW_TYPES=14`. [0046](../engines/strata/patches/0046-gfx906-wide-windows-int8-tile-kernel-for-the-dense-p.patch) normally takes 9–64 columns here and keeps priority if `STRATA_GFX906_WIDE_DENSE_MIN_T` is lowered. With wide dispatch off, requests over 16 columns recurse through ordinary MMVQ, including the tail.
3. Q6_K retains the S26 lookup, shape, pointer and stream checks and RDNA fallback. The new branch requires the exact dimensions above, 1–4 columns and the original [0012](../engines/strata/patches/0012-gfx906-MMVQ-a-Q6_K-kernel-with-four-wave-kernel-lane.patch) route. The switch must be exactly `1`. Any explicit RR setting, even `2`, suppresses sharing. So do S26 packing, an entry for these weights, the self-test bypass, `STRATA_MMVQ_WAVE=0` or `STRATA_GFX906_Q6K_WIDE=0`. Five through eight columns normally stay on 0012.

The switch checks call provenance and dimensions. Another model with the same native verifier head and geometry could qualify if it is enabled. Keep the environment scoped to the test process.

## Lane exchange

Each 256-thread block covers 32 rows, with two rows per 16-lane group and 7,760 blocks for the full head. In a group, lanes `g` and `g ^ 2` have the same row, validity, block index sequence and 16-byte `qh` span. They use different bits of those bytes. Each lane loads eight bytes from the half selected by `g & 2`. Two XOR-2 word exchanges per row reconstruct the original 16 bytes in order, within the same active group. The new reader uses byte copies for potentially unaligned vectors and unsigned intermediates for shifting and wrapping subtraction.

The two readers share the block traversal, signed dots, scales, four accumulators, XOR reductions and final `(s0 + s2) + (s1 + s3)`. Counting repeated addresses, requested weight bytes per lane per block fall from 36 to 28, or 2,304 to 1,792 per row. Storage stays at 1,680 bytes per row. Duplicate addresses may already coalesce.

## What the compiler emitted

The [full HIP table](data/qwen4-head.csv) lists 48 original 0012 kernels once each (1–16 columns, RR 1/2/4) and four new RR 2 kernels. All 2,152 original device text symbols retained their individual SHA-256 digests in the 2,156-symbol build. The host dispatch code changes. The new verifier reference resolves to the same mangled name exported by the HIP host object. The test checks launch references separately from kernel registration, including calls through compiler-generated wrappers.

Static sites below include activation reads. Pairs show 0012 RR 2 → sharing. Both sides used the same VGPR count and had zero reported spills, fixed private bytes and group memory.

| Columns | VGPRs | SGPRs | Global loads | 16-byte loads | VM wait sites | LGKM wait sites |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 64 | 30 → 32 | 14 | 6 → 4 | 6 → 5 | 25 → 29 |
| 2 | 84 | 31 → 33 | 18 | 8 → 6 | 8 → 7 | 57 → 55 |
| 3 | 82 | 24 → 26 | 22 | 10 → 8 | 15 → 14 | 84 → 88 |
| 4 | 92 | 26 → 28 | 26 | 12 → 10 | 19 → 18 | 112 → 116 |

Each candidate substitutes two eight-byte loads for two 16-byte loads and adds four `ds_swizzle_b32` sites with `SWAP,2`. Signed dot, mixed FMA and reduction permute counts match. A wait site may test both counters. LGKM also covers scalar loads. Instruction counts alone cannot determine memory traffic or throughput.

## Two independent verifier diagnostics

The full x86-64 verifier build exposed two issues in Strata after 0067. The invalid-layer warning passed a 64-bit layer count to the 32-bit `%d` format. A separate `reads()` method already overrides the expert source interface but lacked the explicit `override` check. The [two-line fix](../tools/qwen4_diag.patch) prints the count with a matching `long long` argument and marks the method. It leaves the sampling path and HIP kernels unchanged.

| Linux x86-64 verifier, Clang 23.1.8 | Before | With diagnostic patch |
|---|---|---|
| Series through 0067 | Both errors | Clean |
| Series and optional head reader | Both errors | Clean |

The [regression test](../tools/qwen4_diag.py) promotes only the two warning classes under test to errors and checks their exact locations on the unmodified sources. It keeps the head build's existing exclusions for unused values and deprecated declarations. Both application orders produce identical files and both reverse exactly. The fix is optional, outside the numbered series. There is no measured effect on performance, quality or power.

```sh
python3 -B tools/qwen4_diag.py --strata "$strata"
python3 -B tools/qwen4_diag.py --strata "$strata" --inputs "$inputs" --clang "$clang"
```

In a disposable checkout after 0067, use `git apply` with the absolute path to `tools/qwen4_diag.patch`. Reverse it with `git apply -R` and rebuild. The two commands above use temporary exports only.

## Reproduce offline

From the stack root, set `strata` to the local Git repository containing the pinned commit and `inputs` to the directory of nine [cached files](../tools/maya_hip_inputs.csv). Use Python 3, Git, `ar` and LLVM/LLD 23.1.8 on the Mac. With no arguments `python3 -B tools/qwen4_head.py` validates the public 52-row table. The first command runs just the CPU checks. The second runs the sanitized lane test and both complete builds, then compares the generated CSV byte for byte. Omit `--csv` and the pipe to check the table fields internally.

```sh
export PATH="/opt/homebrew/opt/lld/bin:/opt/homebrew/opt/llvm/bin:$PATH"
python3 -B tools/qwen4_head.py --strata "$strata" --clang clang++
set -o pipefail
python3 -B tools/qwen4_head.py --strata "$strata" --inputs "$inputs" --clang clang++ --sanitize --csv | cmp - docs/data/qwen4-head.csv
```

The [runner](../tools/qwen4_head.py) reads pinned Git blobs, applies the relevant public hunks in temporary storage, verifies source IDs and checks byte-exact patch reversal. The separate source-only round trip above changed three files and restored all 455 extracted file hashes.

The [cached-input helper](../tools/maya_hip_build.py) verifies ROCm 7.2.4 headers, AMDGPU bitcode and a Linux sysroot. Builds run serially at `-O3` with the gfx906 compatibility headers, `q4_lite` geometry, `STRATA_KV_FP8=1` and `STRATA_VERIFY_MAX_T=64`. Both versions compile complete `native_mmvq.cu` (HIP C++17, Linux x86-64 host with a linked gfx906 wave64 image) and `verify.cpp` (Linux x86-64 C++20). Neither build uses substitute declarations. The verifier emits the same two upstream warnings about a missing `override` and a format mismatch.

* The [CPU selector recorder](../tools/qwen4_head_check.cpp) runs the extracted verifier choice and dispatch code with recorded launches. It compares 517 cases under 21 settings. Only 44 of 10,857 comparisons changed destination, all within the opt-in rule. Tests cover 1–64 columns, identical pointers across roles, other formats and dimensions, split/host/bitplane fallthrough, S26 registry states, invalid arguments and forced fallback settings. Earlier special handlers and unrelated generic formats are outside the recorder.
* The [lane test](../tools/qwen4_head_lanes.cpp) records both words sent by every lane, replays the exchange and compares all reconstructed high bytes to the native span. It checks unchanged weights and one writer per output. With finite scales, the original 0012 reader, packed prototype and new reader matched an independent 64-accumulator decoder bit for bit on **993,670 FP32 outputs**. Columns 1–3 used 65 rows each for partial groups. Four columns streamed 248,320 synthetic rows in chunks of 512. Optimized and ASan/UBSan runs disable fast math and FP contraction. The CPU control uses safe byte loads and unsigned wraparound for the original expressions.

These are compilation, selection and CPU arithmetic checks. They do not establish device FP32 parity, physical memory traffic, graph replay, concurrency, or behavior with real tied allocations. No complete engine link, GPU execution, model load or timing was performed. Keep the experiment opt-in.
