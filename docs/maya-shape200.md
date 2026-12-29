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

## Rotation and rounding in registers

**Experiment 202 · Offline.** Each thread computes two adjacent output values. These form one complete rotary pair because the supported rotary width is even. The [second patch](../tools/maya-hot202.patch) rotates the pair in place using the original multiply and fused multiply-add order. Sixteen neighboring threads supply the maximum absolute value over the same 32 entries used for each E4M3 scale. The two rounded results share a single 8-byte write. The 256 threads in a block no longer need to store the intermediate vector, rendezvous and read it back in a different order.

![Compiled resources and output operations per head](img/maya-hot202.svg)

| Static instruction sites and resources | Shape 200 | Pairs 202 |
|---|---:|---:|
| Output stores | 3 | 1 |
| Block barriers | 6 | 5 |
| `ds_bpermute_b32` | 12 | 4 |
| `s_waitcnt` | 58 | 44 |
| Vector / scalar registers | 53 / 47 | 53 / 48 |
| Static shared bytes | 784 | 784 |
| Machine code bytes | 8,688 | 6,392 |

Across 64 heads the change removes 256 KiB of requested intermediate accesses per eligible position per layer. Cache behavior determines how many bytes reach HBM. The [linked image check](data/maya-hot202-linux.csv) also preserved all 202 existing device entry points after accounting for the same 12 displacements and kept the other 32 images identical. Both executables occupy the same number of bytes and have different digests.

## Checks and limits

The [harness](../tools/maya_shape200.py) extracts the dispatch condition, the original and modified kernel, the output transform and the E4M3 rounding helper from the pinned sources. The [CPU fixture](../tools/maya_shape200.cpp) simulates 256 threads per block with logical 32-lane reductions. It checks 224 blocks per version and 920 tiles, covering every eligible width, partial tiles, zero selected rows, up to 1,024 selected rows and eight rotary dimensions. With host contraction disabled, the specialized and fallback versions both matched all 114,688 reference floats bit for bit, including 103,935 nonzero values. The control receives a valid unused selection table. The other arms use null. AddressSanitizer and UndefinedBehaviorSanitizer passed.

The register variant passed the same checks, including one fewer completed barrier per eligible block. An additional comparison isolated the output transform from the softmax. All 657,920 values matched bit for bit across every even rotary width from 0 to 512. The five input families include signed zeros, E4M3 ties, large scale differences between adjacent groups, subnormal values, infinities, NaNs and random finite inputs. This tests agreement with the pinned code on this host. It does not certify malformed model data as valid.

These checks compare control flow and arithmetic using host math. A separate [instruction check](../tools/maya_attn199.py) verifies the 16 ordered products at the start of the dot product on gfx906. The hardware math library, scheduling and actual dispatch frequency require a device check.

```sh
python3 -B tools/maya_shape200.py --maya "$maya"
python3 -B tools/maya_shape200.py --maya "$maya" --sanitize
python3 -B tools/maya_linux.py --shape200 --maya "$maya" --llama "$llama" \
  --inputs "$inputs" --link-inputs "$libs" > shape200.csv
cmp shape200.csv docs/data/maya-shape200-linux.csv
python3 -B tools/maya_prepare.py --trial shape200 --maya "$maya" --llama "$llama" --out "$out"
python3 -B tools/maya_prepare.py --verify "$out"

python3 -B tools/maya_shape200.py --hot --maya "$maya"
python3 -B tools/maya_shape200.py --hot --maya "$maya" --sanitize
python3 -B tools/maya_linux.py --hot202 --maya "$maya" --llama "$llama" \
  --inputs "$inputs" --link-inputs "$libs" > hot202.csv
cmp hot202.csv docs/data/maya-hot202-linux.csv
python3 -B tools/maya_prepare.py --trial hot202 --maya "$maya" --llama "$llama" --out "$out-hot"
python3 -B tools/maya_prepare.py --verify "$out-hot"
```

Use the [pinned build inputs](maya-linux.md) and [isolated pilot](maya-pilot.md). The shape trial defines `DS4_TEST_SHAPE200=1`. The register trial applies both patches in order and defines only `DS4_TEST_HOT202=1`. Both definitions apply to HIP trial builds only. Run one task per session in control, trial, control order. Keep the existing output transform setting fixed and verify actual launches of the new entry point before timing. Require byte comparisons of attention outputs, logits and routing at fixed prefixes. Run A1 and B1 separately with every tool and file check. Retain all failures and compare decode, first payload, elapsed task time and energy per completed task. Switch back to the control executable to revert.
