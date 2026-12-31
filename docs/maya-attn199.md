# Two BF16 reads per lane in DeepSeek sparse attention

**Experiment 199 · DeepSeek V4.1 Flash 1214 Maya-XS · Offline, 29 December 2026.** The [optional HIP patch](../tools/maya-attn199.patch) replaces three loads with two in the key dot product. The three compiled kernels keep the same register counts and the same sequence of 16 FP32 fused multiply-adds per lane. Radeon VII timing, quality and energy are pending.

![Byte ranges of the original and trial key loads](img/maya-attn199.svg)

Each of 32 logical lanes reads 16 BF16 elements from a 512-element key. In [the original loop](https://github.com/mw00/project-maya/blob/51748ca0ee993e970e7dd15f06bbac624531e102/src/ds4/ds4_kernels.cu#L2891-L2909), Clang 23.1.8 emitted two 16-byte loads starting at byte offsets 0 and 14, then a two-byte load at 30. The overlap stays within the 32-byte input and the arithmetic consumes every value once. The patch copies the bytes into eight local 32-bit words and decodes each low half before the high half. Clang emits two 16-byte loads at offsets 0 and 16. The patch introduces no alignment assumption, new buffer in VRAM or change of cache format.

## Scope of the change

The [earlier diagnostic](report-maya-gfx906.md#sampled-hip-stage-timing) recorded a broader interval that includes KV preparation, compression, indexing and sparse attention. It occupied **14.21%** of sampled decode layer time in [A1](data/maya-stages-114-a1-solo.csv) (852 samples) and **14.12%** in [B1](data/maya-stages-114-b1-solo.csv) (1,368 samples). These were separate single sessions using planner 105. The affected instructions account for only part of that interval. The event data cannot isolate their contribution or establish coverage on rank 131.

The trial applies to the BF16 loop, including the contiguous path after unpacking selected FP4 keys. The packed attention kernel, matrix-core variants, row selection and later value accumulation remain unchanged. Other paths calling the same three specializations may also see the new code. Keep one conversation per run for the initial comparison.

| Linked gfx906 specialization | Original / trial code bytes | VGPR / SGPR in both | Shared bytes in both |
|---|---:|---:|---:|
| Indexed BF16 | 3,832 / 3,828 | 54 / 44 | 784 |
| Contiguous BF16 | 3,824 / 3,820 | 53 / 45 | 784 |
| Contiguous with output transform | 13,720 / 13,716 | 101 / 63 | 912 |

An exploratory compilation of the existing preloading template with two, four or eight rows raised vector register use in the plain contiguous kernel from 53 to 75, 108 or 156. The selected trial keeps the existing loop schedule. Instruction counts and requested bytes do not establish physical memory traffic or a speed gain.

## Checking the rest of the attention kernel

On 31 December we inspected the same [linked binaries](data/maya-attn199-linux.csv) again. The first addition after the dot product still takes the lane sum followed by its shuffled counterpart, even where the compiler assigned different temporary registers. The [checker](../tools/maya_attn199.py) reconstructs the kernel bytes from the disassembly and checks them against the linked image. It compares address inputs, branch destinations and the instruction words outside the modified loop. Relative branches can change their encoded distance when the loop shrinks by four bytes.

| Specialization | Relative branches checked across the kernel | Instructions after the first reduction add |
|---|---:|---:|
| Indexed BF16 | 38 | 365 |
| Contiguous BF16 | 37 | 365 |
| Contiguous with output transform | 160 | 2,382 |

All three pairs matched under these checks. These are static counts. They cannot establish that the same rows are selected or that long answers match on a device.

For the first device comparison, record the actual attended row count `n_win + n_sel`. Check 63, 64 and 65 rows around the [64-row tile boundary](https://github.com/mw00/project-maya/blob/51748ca0ee993e970e7dd15f06bbac624531e102/src/ds4/ds4_kernels.cu#L2788-L2855), the first compressed row, a nonconsecutive selection and both sides of the model's sliding window rollover. A prompt length alone does not determine the row count. Check fixed continuations before free generation and compare accepted drafts as well as output tokens. Invalidate the comparison if the two fresh controls disagree. [Qwen4 uses a different selection rule](qwen4-windows322.md).

## Reproduce the checks

The [CPU fixture](../tools/maya_attn199.cpp) runs the new lane body extracted from the pinned source. It checks all 65,536 BF16 encodings in eight starting positions, preserved payload order for 4,718,592 values overall and 262,144 finite dot products with host contraction disabled. Optimized and ASan/UBSan runs passed. Five inactive preprocessing configurations retained the original loop. This fixture does not execute GPU arithmetic.

The [linked instruction check](../tools/maya_attn199.py) follows the query registers, byte offsets and BF16 halves through all 16 multiply-adds to the first cross-lane shuffle. Both arms pair indices 0 through 15 in order in all three kernels. The [Linux executables](data/maya-attn199-linux.csv) each contain 33 HIP images and 4,172 kernel descriptors. The other 32 images and the other 199 device entry points in this image matched. No changed kernel reports spills or private scratch.

```sh
python3 -B tools/maya_attn199.py
python3 -B tools/maya_attn199.py --maya "$maya"
python3 -B tools/maya_attn199.py --maya "$maya" --sanitize
python3 -B tools/maya_linux.py --attn199 --maya "$maya" --llama "$llama" \
  --inputs "$inputs" --link-inputs "$libs" > attn199.csv
cmp attn199.csv docs/data/maya-attn199-linux.csv
python3 -B tools/maya_prepare.py --trial attn199 --maya "$maya" --llama "$llama" --out "$out"
python3 -B tools/maya_prepare.py --verify "$out"
```

See the [build inputs](maya-linux.md) and [isolated pilot](maya-pilot.md). The trial defines `DS4_TEST_ATTN199=1` at HIP compile time. Restore the control executable to revert. Inspect the target executable's actual load pattern and kernel coverage first. With fixed prefixes check selected rows, attention output bytes, logits and routing in each arm. Measure complete A1 and B1 tasks separately in control, trial, control order. Compare sustained decode, first payload, task duration and joules per completed task only with all tool and file checks accounted for. A changed answer, failed test, spill or absent coverage requires investigation before promotion.
