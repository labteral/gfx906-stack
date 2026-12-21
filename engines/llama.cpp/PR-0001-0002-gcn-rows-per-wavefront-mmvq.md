# HIP: GCN (gfx906) rows-per-wavefront MMVQ for small-K MoE experts

<!-- DRAFT - not submitted (the user does not want anything sent upstream for now).
     Patches: engines/llama.cpp/patches/0001, 0002, 0003 (tests), on top of 8142a9c766. -->

## Summary

On GCN (wave64, tested on gfx906 / Radeon Pro VII) the matrix-vector kernels of the
routed experts of small-expert MoE models run at 5-9 % of the HBM bandwidth.  A row of
such an expert is short (Qwen4-35B-A3B: K = 512 for the down projection = 2 IQ
super-blocks = 16 lanes of work; K = 2048 for gate/up = 64 lanes), but

- `mul_mat_vec_q` (one token) gives each row two 64-lane wavefronts on GCN
  (`nwarps = 2`), and the small-K path that would pack more rows per block is disabled
  on GCN for the IQ types (`iq_slow_other`);
- `mul_mat_vec_q_moe` (2-8 tokens, MTP verify / small batches) gives each token a full
  wavefront for two rows.

So 50-87 % of the lanes idle and each block does very little work.

This PR adds `mul_mat_vec_q_rpw<type, has_fusion, L, multi_token>` (GCN only):

- `warp_size / L` rows per wavefront, `L` = the smallest power of two of lanes that covers
  the K loop of a row (4-64), four independent wavefronts per block;
- per-row sum with an `L`-lane DPP reduction (`warp_reduce_sum<L>`), no shared memory,
  no block barrier;
- reuses the existing `vec_dot_*_q8_1` functions (dot4 on gfx906), so the numerics are
  those of the generic kernel;
- supports MUL_MAT and MUL_MAT_ID (negative ids, fused shared expert), the gate/up + GLU
  fusion (SwiGLU, GeGLU, SwiGLU-OAI, SwiGLU-clamp), biases, F32/BF16 output;
- `multi_token`: one token per block (grid z), each with its own expert id, y column
  and dst column (replaces `mul_mat_vec_q_moe` for these types on GCN).

Dispatch (GCN only, `ncols_dst == 1` or MUL_MAT_ID with 2-8 tokens): a row fits in one
wavefront and the type is one the GCN small-K path does not handle (the IQ types).
Q8_0 and the K-quants keep their existing kernels: a first version also replaced the
small-K path and was 46 % slower than it for Q8_0.

Runtime switches for A/B: `GGML_HIP_MMVQ_RPW=0` (everything off),
`GGML_HIP_MMVQ_RPW_MOE=0` (multi-token path off).

## Correctness

`test-backend-ops test -b ROCm0 -o MUL_MAT,MUL_MAT_ID,MUL_MAT_ID_FUSION,MUL_MAT_FUSION,MUL_MAT_ID_SHARED`
on a Radeon Pro VII: **6787/6787 passed** (series incl. the new test cases; without them 6643/6643); on a Radeon VII with the final series (0001-0003): **6787/6787 passed**.  Patch 0003 adds test cases for exactly these paths:
MUL_MAT_ID with all IQ types at K = 512 and 2048, 1-8 tokens, plain / fused gate+up /
fused shared expert, with and without skipped experts.

## Performance (Radeon Pro VII, Qwen4-35B-A3B, `-ngl 99 -fa 1`)

Interleaved A/B, same binary with the runtime switches, 3 rounds each, median [min-max].
Arms: *master* = `GGML_HIP_MMVQ_RPW=0` (identical kernels to master), *+0001* =
`GGML_HIP_MMVQ_RPW_MOE=0`, *+0002* = both paths on.

Radeon Pro VII, llama-bench (`-p 4 -n 128`; pp4 = a 4-token batch, the MTP verify size):

| model | test | master | +0001 | +0001+0002 |
|---|---|---:|---:|---:|
| GSQ-RCO IQ2_S | tg128 | 56.4 [54.2-56.6] | 63.5 [63.4-63.5] | 63.7 [63.6-64.0] |
| GSQ-RCO IQ2_S | pp4 | 85.4 [83.6-89.5] | 90.2 [87.9-90.7] | **97.9** [96.6-98.3] |
| Unsloth UD-IQ2_XXS | tg128 | 56.9 [54.6-57.0] | 60.9 [60.3-63.1] | 62.9 [60.3-63.4] |
| Unsloth UD-IQ2_XXS | pp4 | 92.0 [80.2-94.9] | 85.9 [83.5-91.6] | **100.8** [96.9-105.1] |

Radeon Pro VII, `llama-server`, 512-token chat completions, MTP
(`--spec-type draft-mtp --spec-draft-n-max 3`), decode tok/s from the server timings:

| model | master | +0001 | +0001+0002 | draft acceptance |
|---|---:|---:|---:|---:|
| GSQ-RCO IQ2_S (own nextn layer) | 61.8 [60.0-61.9] | 61.6 [61.6-61.9] | **70.6** [70.3-70.6] | 0.48 |
| Unsloth UD-IQ2_XXS + Unsloth MTP head Q8_0 | 66.2 [64.6-66.5] | 66.2 [65.7-66.7] | **74.2** [74.0-74.7] | 0.57 |

Without MTP (plain chat) 0001 alone gives +10-16 % (e.g. UD-IQ2_XXS 54.5 -> 63.4 tok/s
tg128); with MTP the verify step goes through the multi-token path, which is what 0002
fixes (+14 % / +12 % over master).

Kernel time (rocprofv3, GSQ-RCO IQ2_S, tg128): IQ routed-expert mat-vec 4.37 -> 2.56 ms
per token; e.g. IQ3_S down projection (K = 512) 78 -> 176 GB/s.

Radeon VII (same series, 3 interleaved rounds):

| model | test | master | +0001 | +0001+0002 |
|---|---|---:|---:|---:|
| GSQ-RCO IQ2_S | tg128 | 58.9 [58.4-58.9] | 66.1 [66.1-66.2] | 66.1 [65.9-66.3] |
| GSQ-RCO IQ2_S | pp4 | 86.4 [83.3-88.5] | 89.0 [84.6-91.3] | **93.4** [91.6-95.5] |
| UD-IQ2_XXS | tg128 | 56.7 [56.3-59.2] | 65.5 [64.9-65.6] | 65.2 [64.7-65.3] |
| GSQ-RCO IQ2_S | chat 512 + MTP | 61.6 [60.7-63.4] | 63.6 [63.3-63.7] | **71.7** [71.2-71.7] |
| UD-IQ2_XXS | chat 512 + MTP | 66.9 [66.4-68.3] | 68.0 [66.6-68.0] | **76.4** [76.0-76.7] |

A variant that also used this kernel for plain MUL_MAT with 2-4 columns (dense
projections in the MTP verify step) was dropped: no gain on UD-IQ2_XXS and -10 % on
GSQ-RCO IQ2_S (63.5 vs 70.6 tok/s chat+MTP).

## Notes

- Only compiled-in effect on non-GCN targets: none (all dispatch is behind
  `GGML_CUDA_CC_IS_GCN(cc)`; the kernel templates are instantiated but unused).
- CDNA (MI100+) is GCN-derived wave64 and might profit too; not tested.
