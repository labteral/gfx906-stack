# Specializing the output transform in sparse attention

**Experiment 200 · DeepSeek V4.1 Flash 1214 Maya-XS · Offline, 29 December 2026.** The [optional HIP specialization](../tools/maya-shape200.patch) gives the compiler the size and output format already selected by the caller. The compiled kernel used 53 vector registers per thread, down from 101. This can leave more resources available to other waves. Throughput, quality, first token, elapsed task time and energy on Radeon VII are unmeasured.

## Which calls qualify

The pinned [output transform](https://github.com/mw00/project-maya/blob/51748ca0ee993e970e7dd15f06bbac624531e102/src/ds4/ds4_kernels.cu#L312-L435) supports up to 32 elements per thread, different normalization weights, several rounding formats and multiple destinations. The selected path uses two elements per thread. Both versions use the same dot product, softmax, output accumulation, inverse rotation and FP8 rounding code. There is no change to the precision of the stored result. [Trial 199](maya-attn199.md) changes the key loads separately and is excluded here.

The new launch requires a wave64 build for gfx906 alone, 64 heads of 512 elements, one to seven positions, contiguous rows in the existing scratch buffer, an ordinary window and the in-place fused output transform. The guard checks the absence of weights, alternate outputs, a position pointer and tree remapping. It also checks the rotary dimension, frequency pointer, inverse direction, quantization mode, position stride and vectors per position. Other cases retain the generic path. The contiguous code avoids forming an offset into its unused null selection pointer. That expression was present before the patch. There is no evidence it changed previous answers.

| Clang 23.1.8 on gfx906 | Original fused kernel | Specialized kernel |
|---|---:|---:|
| Vector registers | 101 | 53 |
| Scalar registers | 63 | 47 |
| Static shared bytes | 912 | 784 |
| Machine code bytes | 13,720 | 8,688 |
| Reported vector / scalar spills | 0 / 0 | 0 / 0 |

The specialization adds one entry point. The [linked executable](data/maya-shape200-linux.csv) grows by 9,248 bytes. All three original attention bodies match, including the generic fused fallback. The other 199 device entry points in the same image match after accounting for 12 PC-relative references to the original tables and flag. The other 32 images match byte for byte.

## Checks and limits

The [harness](../tools/maya_shape200.py) extracts the dispatch condition, the original and modified kernel, the output transform and the E4M3 rounding helper from the pinned sources. The [CPU fixture](../tools/maya_shape200.cpp) simulates 256 threads per block with logical 32-lane reductions. It checks 224 blocks per version and 920 tiles, covering every eligible width, partial tiles, zero selected rows, up to 1,024 selected rows and eight rotary dimensions. With host contraction disabled, the specialized and fallback versions both matched all 114,688 reference floats bit for bit, including 103,935 nonzero values. The control receives a valid unused selection table. The other arms use null. AddressSanitizer and UndefinedBehaviorSanitizer passed.

These checks compare control flow and arithmetic using host math. A separate [instruction check](../tools/maya_attn199.py) verifies the 16 ordered products at the start of the dot product on gfx906. The hardware math library, scheduling and actual dispatch frequency require a device check.

```sh
python3 -B tools/maya_shape200.py --maya "$maya"
python3 -B tools/maya_shape200.py --maya "$maya" --sanitize
python3 -B tools/maya_linux.py --shape200 --maya "$maya" --llama "$llama" \
  --inputs "$inputs" --link-inputs "$libs" > shape200.csv
cmp shape200.csv docs/data/maya-shape200-linux.csv
python3 -B tools/maya_prepare.py --trial shape200 --maya "$maya" --llama "$llama" --out "$out"
python3 -B tools/maya_prepare.py --verify "$out"
```

Use the [pinned build inputs](maya-linux.md) and [isolated pilot](maya-pilot.md). Define `DS4_TEST_SHAPE200=1` only in the HIP trial build. Run one task per session in control, trial, control order. Keep the existing output transform setting fixed and verify actual launches of the new entry point before timing. Require byte comparisons of attention outputs, logits and routing at fixed prefixes. Run A1 and B1 separately with every tool and file check. Retain all failures and compare decode, first payload, elapsed task time and energy per completed task. Switch back to the control executable to revert.
