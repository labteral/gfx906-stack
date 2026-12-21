# Vulkan: MUL_MAT f16 with a misaligned batch stride returns wrong results on devices without cooperative matrix

<!-- DRAFT - not submitted (the user does not want anything sent upstream for now). -->

## Summary

`test-backend-ops` fails one MUL_MAT case on an AMD Radeon VII (gfx906, RADV,
`fp16: dot2`, `int dot: 1`, `matrix cores: none`):

```
[MUL_MAT] ERR = 1.017766663 > 0.000500000   MUL_MAT(type_a=f16,type_b=f32,m=131,n=137,k=64,bs=[2,1],nr=[2,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=133,pad=4,offset_a=0,scale_gran=0,scale_view=0): FAIL
```

Deterministic (3/3 runs, NMSE 0.98-1.02).  The case was added by #34424 ("check
batch offset alignment in the cm2 matmul fast path"), which fixed the same problem in
`mul_mm_cm2.comp` only.  HIP/ROCm passes the case on the same card; master
`6a72ead811` (2026-12-20).

Reproducer (`repro.sh`): `test-backend-ops test -b Vulkan0 -o MUL_MAT -p "type_a=f16,type_b=f32,m=131,n=137"`.

## Cause

The A view has a batch stride of `133*64 + 2 = 8514` f16 elements (`m_v = 133`, 4 bytes
of padding).  `ggml_vk_mul_mat_q_f16` selects the aligned pipeline when
`can_align && ne10 == kpad`, where

```cpp
const bool batch_aligned = !f16_cm1 ||
    ((ne02*ne03 == 1 || stride_batch_x % matmul_fp16_vector_width == 0) &&
     (ne12*ne13 == 1 || stride_batch_y % matmul_fp16_vector_width == 0));
```

checks the batch strides only on the cm1 f16 path.  The aligned scalar shader
(`mul_mm.comp`, `LOAD_VEC_A = 8` on fp16 devices) then computes
`pos_a = batch_idx_a * (p.batch_stride_a / LOAD_VEC_A_EFF) + ...`, which truncates
`8514 / 8` and reads the second batch from the wrong rows.

## Proposed fix

Require the batch-stride alignment for every pipeline except cm2 (which now checks
the batch offsets in the shader):

```diff
-    const bool batch_aligned = !f16_cm1 ||
+    const bool batch_aligned = ctx->device->coopmat2 ||
```

(`0001-vulkan-require-batch-stride-alignment-for-the-aligne.patch`).  With it, on the
Radeon VII: the three m=131/n=137 cases pass, and `test-backend-ops test -b Vulkan0
-o MUL_MAT,MUL_MAT_ID` is 4837/4837 (4836/4837 without).  Performance impact: only
batched views with odd batch strides switch to the unaligned pipeline.
