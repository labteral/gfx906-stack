# DeepSeek XS · Clear stale sums in zero Q8_K blocks

**31 December 2026 · Offline experiment 310.** The pinned ggml CPU quantizer leaves the previous 16 sums in the buffer when all 256 inputs are zero. The [one-line patch](../tools/ggml-zero310.patch) clears those sums in that branch. It removes 6,208 stale values in the linked test. **All 222,720 output floats already matched bit for bit.** The test gives no evidence that these bytes caused a wrong answer or affected speed.

[CPU cases](data/maya-zero310.csv) · [Linux link comparison](data/maya-zero310-linux.csv) · [Verifier](../tools/maya_zero310.py) · [C++ fixture](../tools/maya_zero310.cpp)

## Reproduction and scope

The [optional SIMD path](maya-quant311.md) uses this same zero-block branch. Its tests compare snapshots with and without this fix.

The [pinned quantizer](https://github.com/ggml-org/llama.cpp/blob/3cf03257f219afbe7334045ff7c6a06ac68c627d/ggml/src/ggml-quants.c#L2768-L2803) writes the scale and 256 activation bytes on the zero path. It skips the 32 bytes that hold sums of 16 adjacent signed values. On nonzero input it fills those sums. They are read by IQ1_S dot products. The zero scale can suppress their contribution.

In a direct call to Maya's `iq_cpu_quant`, quantizing 5,120 ones followed by 5,120 zeros into the same storage retained 320 sums of −2,032. A fresh, zero-initialized buffer gave 320 zeros for the same input. The first 260 bytes of each 292-byte block agreed. The stale fields are a reproducible buffer error. Their presence alone does not demonstrate a difference in the model's logits.

The linked test runs 24 synthetic cases per build using the original Maya CPU APIs on Apple silicon. The same test is included in the repository's extended source checks. It exercises both down formats, one and four positions in one call, whole rows and slices of one to four blocks. Pattern 0 is all signed zeros, pattern 1 mixes zero and nonzero blocks, and pattern 2 contains only nonzero blocks. The positions are within a call, with no users running concurrently.

| Projection | Blocks | Zero blocks | Stale sums before | After | FP32 values compared | Bitwise mismatches |
|---|---:|---:|---:|---:|---:|---:|
| IQ1_S gate and up | 600 | 268 | 4,288 | 0 | 69,120 | 0 |
| IQ1_S and IQ2_XXS down | 270 | 120 | 1,920 | 0 | 153,600 | 0 |
| Total | 870 | 388 | 6,208 | 0 | 222,720 | 0 |

For each case, the verifier compares a clean destination to one that previously held a row of positive and negative constants. It recomputes every group sum from signed bytes, checks guards and compares the output of the full projections on both buffers. It saves fresh Q8_K blocks and FP32 projections in temporary files for a second comparison between builds. All 1,144,920 bytes matched across the original, patched and reverted builds. Reverting restored all 6,208 stale sums.

The [Linux x86-64 build](maya-linux.md#what-the-check-covers) reused 95 original objects and recompiled `ggml-quants.c` for each step. The full 96-object executable matched the published control before the change. All 33 gfx906 images with 4,172 kernel descriptors remained identical. After reversal the C object and the complete 57,162,040-byte executable matched the original byte for byte. The Linux executable was cross-linked only. No driver, runtime, server or active model was changed.

## Reproduce and reverse

Use the [pinned Maya and llama.cpp repositories and Linux inputs](maya-linux.md#reproduce). The tests use temporary trees and apply and reverse the patch there. The first command only checks the published files. The last build compiles all units by default. To reuse a compatible original build add `--reuse-block "$original_build"`. Its linked control must reproduce the published binary digest.

```sh
set -e
python3 -B tools/maya_zero310.py
python3 -B tools/maya_zero310.py --maya "$maya" --llama "$llama" --csv > "$out/zero310.csv"
cmp "$out/zero310.csv" docs/data/maya-zero310.csv
python3 -B tools/maya_zero310.py --linux --maya "$maya" --llama "$llama" \
  --inputs "$inputs" --link-inputs "$link_inputs" --clang "$clangxx" > "$out/zero310-linux.csv"
cmp "$out/zero310-linux.csv" docs/data/maya-zero310-linux.csv
```

For an isolated build, apply the patch at the pinned **llama.cpp** root and rebuild ggml and its caller. Reverse with `git apply -R` using the same patch and rebuild, or select the original executable. This patch is outside all default engine profiles. Check the target CPU and exact A1 and B1 outputs separately before considering a rollout. No Radeon VII timing, first-token latency, task time or energy result is attributed to this change.
