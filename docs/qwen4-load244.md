# Qwen4 wide projection alignment

**30 December 2026 · Source correctness, offline.** The Qwen4-35B-A3B wide path in Strata v0.2.31 through patch 0067 normally covers 9–64 positions of one session. We reproduced misaligned vector loads from three packed weight formats on the CPU. The [standalone patch](../tools/qwen4-load244.patch) removes those alignment assumptions. The complete HIP object, including all 19 gfx906 kernels, matched the original byte for byte with LLVM 23.1.8 and ROCm 7.2.4 inputs.

This result establishes no change in decode speed, TTFT, energy or task accuracy. The host diagnostics do not establish that the Radeon returned incorrect values or that the HIP runtime or driver has a bug. The [narrow path](qwen4-alignment.md) and [wide quarter exchange](qwen4-lds243.md) are separate experiments.

## Where alignment is lost

The [combined wide projection build](qwen4-wide252.md) includes these packed loads in every explicit mode, including its control. It checks the alignment of the ten quantized specializations after scheduling and exchange changes.

Each original vector load casts a packed address to a pointer to a 16-byte-aligned `int4`. The following counts are per synthetic row of 2,048 inputs starting on a 16-byte boundary. They count source expressions across the four quarters of each super-block, including repeated reads. The same fractions hold at 8,192 inputs.

| Source | Vector starts off a 16-byte boundary | Why | Host alignment sanitizer |
|---|---:|---|---|
| IQ4_XS | 32 / 64 | 136-byte blocks, payload starts at 8 | Fault |
| Q4_K | 0 / 96 | 144-byte blocks, payload starts at 16 | Clean |
| Q5_K | 0 / 160 | 176-byte blocks, payload starts at 48 | Clean |
| Q6_K | 168 / 192 | 210-byte blocks advance by two modulo 16 | Fault |
| Q8_0 | 112 / 128 | 34-byte blocks, payload starts at 2 | Fault |
| Q8_1 activations | 96 / 128 | 36-byte records, payload starts at 4 | Clean with this compiler |

Q6_K also has 16 of 32 scale-word addresses off a four-byte boundary. The last scale is a separate two-byte value at offset 208. The patch reads it into a 16-bit temporary before widening it, so it ends exactly at the 210-byte boundary.

We checked the optimized HIP intermediate representation for all ten quantized kernels. The original 32-bit weight loads carried alignment requirements up to 16 bytes. The fixed-size `__builtin_memcpy` operations use the byte alignment of the source. Clang already kept four-byte alignment for Q8_1 under the original expression and retained it after the change. The number of off-boundary addresses alone cannot establish a compiler error.

## Checks and rollback

[Runner](../tools/qwen4_load244.py) · [CPU reference](../tools/qwen4_load244.cpp) · [Address counts](data/qwen4-load244.csv)

The loader test uses the extracted weight and activation code. It compares all fields with an independent byte layout, including untouched bytes, and places the last record directly against the allocation boundary. The extended cases cover all 16 starting offsets for byte weights and four valid offsets for word-aligned activations. Across both widths and both offset sets, **15,200 calls** covered **976,960 source bytes**. The fixed version passed AddressSanitizer and UndefinedBehaviorSanitizer. These are synthetic inputs without model inference.

Use Clang with C++20. The final command uses the [pinned HIP build inputs](qwen4-hip.md#reproduce-locally). It checks the source reversal, alignment annotations, code objects and complete host object in the original, compiled-out and enabled builds.

```sh
python3 -B tools/qwen4_load244.py
python3 -B tools/qwen4_load244.py --sanitize
python3 -B tools/qwen4_load244.py --strata "$strata" --inputs "$inputs" --clang "$clangxx"
```

The overlay stays outside the numbered series. To test it separately after migration, apply it after 0067 and build the wide translation unit with `-DSTRATA_TEST_LOAD244=1`. Omit the definition to disable the changes, or reverse the patch and rebuild. Repeat the object comparison with the actual deployment toolchain. If its machine code differs, verify the affected kernels on fixed inputs and compare tokens, tool arguments, files and task checks before evaluating performance. Identical deployed objects need no duplicate speed trial.
